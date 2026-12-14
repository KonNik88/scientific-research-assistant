"""Tests for authenticated personal history endpoints."""

from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from sra import auth_api, history_api
from sra.db.history import HistoryDetail, HistorySummary
from sra.db.users import UserIdentity
from sra.security import create_access_token

SECRET = "a" * 64
USER = UserIdentity(id=uuid4(), username="researcher")
REQUEST_ID = uuid4()


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.state.db_engine = Mock(spec=Engine)
    application.state.jwt_secret = SECRET
    application.include_router(history_api.router)
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth_headers(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(auth_api, "get_active_user", Mock(return_value=USER))
    return {"Authorization": f"Bearer {create_access_token(USER.id, SECRET)}"}


@pytest.fixture
def summary() -> HistorySummary:
    return HistorySummary(
        id=REQUEST_ID,
        corpus_id="a" * 64,
        question="Attention",
        top_k=5,
        inference_ms=12.5,
        created_at=datetime.now(UTC),
    )


def test_list_history(
    app: FastAPI,
    client: TestClient,
    auth_headers: dict[str, str],
    summary: HistorySummary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = Mock(return_value=[summary])
    monkeypatch.setattr(history_api, "list_search_history", read)

    response = client.get(
        f"/history?limit=2&offset=1&user_id={uuid4()}", headers=auth_headers
    )

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json() == [summary.model_dump(mode="json")]
    read.assert_called_once_with(
        app.state.db_engine, user_id=USER.id, limit=2, offset=1
    )


def test_history_detail(
    app: FastAPI,
    client: TestClient,
    auth_headers: dict[str, str],
    summary: HistorySummary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detail = HistoryDetail(
        **summary.model_dump(), pipeline_metadata={"device": "cuda"}, results=[]
    )
    read = Mock(return_value=detail)
    monkeypatch.setattr(history_api, "get_search_history", read)

    response = client.get(f"/history/{REQUEST_ID}", headers=auth_headers)

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json() == detail.model_dump(mode="json")
    read.assert_called_once_with(
        app.state.db_engine, user_id=USER.id, request_id=REQUEST_ID
    )


@pytest.mark.parametrize("path", ["/history", f"/history/{REQUEST_ID}"])
@pytest.mark.parametrize("authorization", [None, "Bearer invalid"])
def test_history_requires_authentication(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    authorization: str | None,
) -> None:
    read = Mock()
    monkeypatch.setattr(history_api, "list_search_history", read)
    monkeypatch.setattr(history_api, "get_search_history", read)

    headers = {"Authorization": authorization} if authorization else {}
    response = client.get(path, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    read.assert_not_called()


@pytest.mark.parametrize("path", ["/history", f"/history/{REQUEST_ID}"])
def test_history_without_database(app: FastAPI, client: TestClient, path: str) -> None:
    app.state.db_engine = None
    app.state.jwt_secret = None
    assert client.get(path).status_code == 503


def test_history_not_found(
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(history_api, "get_search_history", Mock(return_value=None))
    response = client.get(f"/history/{REQUEST_ID}", headers=auth_headers)

    assert response.status_code == 404
    assert response.json() == {"detail": "Search not found"}
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    "path",
    [
        "/history?limit=0",
        "/history?limit=101",
        "/history?offset=-1",
        "/history?offset=1000001",
        "/history/not-a-uuid",
    ],
)
def test_invalid_history_parameters(
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    read = Mock()
    monkeypatch.setattr(history_api, "list_search_history", read)
    monkeypatch.setattr(history_api, "get_search_history", read)
    assert client.get(path, headers=auth_headers).status_code == 422
    read.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (OperationalError(None, None, Exception("private")), 503),
        (SQLAlchemyError("private"), 500),
    ],
)
@pytest.mark.parametrize(
    ("path", "function"),
    [
        ("/history", "list_search_history"),
        (f"/history/{REQUEST_ID}", "get_search_history"),
    ],
)
def test_history_database_errors(
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    function: str,
    error: SQLAlchemyError,
    status: int,
) -> None:
    monkeypatch.setattr(history_api, function, Mock(side_effect=error))
    response = client.get(path, headers=auth_headers)
    assert response.status_code == status
    assert "private" not in response.text


@pytest.mark.parametrize("count", [3, 0])
def test_delete_history(
    app: FastAPI,
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    remove = Mock(return_value=count)
    monkeypatch.setattr(history_api, "delete_search_history", remove)

    response = client.delete(f"/history?user_id={uuid4()}", headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {"deleted_requests": count}
    assert response.headers["Cache-Control"] == "no-store"
    remove.assert_called_once_with(app.state.db_engine, user_id=USER.id)


@pytest.mark.parametrize("authorization", [None, "Bearer invalid"])
def test_delete_history_requires_authentication(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    authorization: str | None,
) -> None:
    remove = Mock()
    monkeypatch.setattr(history_api, "delete_search_history", remove)
    headers = {"Authorization": authorization} if authorization else {}

    response = client.delete("/history", headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    remove.assert_not_called()


def test_delete_history_requires_active_user(
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_api, "get_active_user", Mock(return_value=None))
    remove = Mock()
    monkeypatch.setattr(history_api, "delete_search_history", remove)

    response = client.delete("/history", headers=auth_headers)

    assert response.status_code == 401
    remove.assert_not_called()


def test_delete_history_without_database(
    app: FastAPI,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.state.db_engine = None
    app.state.jwt_secret = None
    remove = Mock()
    monkeypatch.setattr(history_api, "delete_search_history", remove)

    assert client.delete("/history").status_code == 503
    remove.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (OperationalError(None, None, Exception("private")), 503),
        (SQLAlchemyError("private"), 500),
    ],
)
def test_delete_history_database_errors(
    client: TestClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    error: SQLAlchemyError,
    status: int,
) -> None:
    remove = Mock(side_effect=error)
    monkeypatch.setattr(history_api, "delete_search_history", remove)

    response = client.delete("/history", headers=auth_headers)

    assert response.status_code == status
    assert "private" not in response.text
    remove.assert_called_once()
