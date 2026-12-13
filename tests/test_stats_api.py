"""Tests for administrative statistics endpoints."""

from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from sra import auth_api, stats_api
from sra.db.stats import SystemStats
from sra.db.users import UserIdentity
from sra.security import create_access_token

SECRET = "a" * 64

ADMIN = UserIdentity(
    id=uuid4(),
    username="administrator",
    role="admin",
)


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.state.db_engine = Mock(spec=Engine)
    application.state.jwt_secret = SECRET

    application.include_router(stats_api.router)

    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def active_user_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    mock = Mock(return_value=ADMIN)

    monkeypatch.setattr(
        auth_api,
        "get_active_user",
        mock,
    )

    return mock


@pytest.fixture
def stats_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    mock = Mock()

    monkeypatch.setattr(
        stats_api,
        "get_system_stats",
        mock,
    )

    return mock


def _authorization_header() -> dict[str, str]:
    token = create_access_token(ADMIN.id, SECRET)

    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    "stats",
    [
        SystemStats(
            registered_users=2,
            saved_requests=10,
            saved_results=75,
            mean_inference_ms=123.5,
        ),
        SystemStats(
            registered_users=1,
            saved_requests=0,
            saved_results=0,
            mean_inference_ms=None,
        ),
    ],
    ids=["populated", "empty-history"],
)
def test_system_stats(
    app: FastAPI,
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
    stats: SystemStats,
) -> None:
    stats_mock.return_value = stats

    response = client.get(
        "/stats",
        headers=_authorization_header(),
    )

    assert response.status_code == 200
    assert response.json() == stats.model_dump(mode="json")
    assert response.headers["Cache-Control"] == "no-store"

    active_user_mock.assert_called_once_with(
        app.state.db_engine,
        ADMIN.id,
    )

    stats_mock.assert_called_once_with(
        app.state.db_engine,
    )


@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer invalid"],
)
def test_stats_requires_authentication(
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
    authorization: str | None,
) -> None:
    headers = {"Authorization": authorization} if authorization is not None else {}

    response = client.get(
        "/stats",
        headers=headers,
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"

    active_user_mock.assert_not_called()
    stats_mock.assert_not_called()


def test_stats_requires_admin(
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
) -> None:
    active_user_mock.return_value = replace(
        ADMIN,
        role="user",
    )

    response = client.get(
        "/stats",
        headers=_authorization_header(),
    )

    assert response.status_code == 403
    assert response.json() == {
        "detail": "Administrator privileges required",
    }

    stats_mock.assert_not_called()


def test_stats_requires_active_user(
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
) -> None:
    active_user_mock.return_value = None

    response = client.get(
        "/stats",
        headers=_authorization_header(),
    )

    assert response.status_code == 401

    stats_mock.assert_not_called()


def test_stats_without_database(
    app: FastAPI,
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
) -> None:
    app.state.db_engine = None

    response = client.get(
        "/stats",
        headers=_authorization_header(),
    )

    assert response.status_code == 503

    active_user_mock.assert_not_called()
    stats_mock.assert_not_called()


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_detail"),
    [
        (
            OperationalError(
                "SELECT private",
                {},
                RuntimeError("Sensitive database information"),
            ),
            503,
            "Statistics database is unavailable",
        ),
        (
            SQLAlchemyError("Sensitive database information"),
            500,
            "Statistics operation failed",
        ),
    ],
)
def test_stats_database_errors(
    client: TestClient,
    active_user_mock: Mock,
    stats_mock: Mock,
    error: SQLAlchemyError,
    expected_status: int,
    expected_detail: str,
) -> None:
    stats_mock.side_effect = error

    response = client.get(
        "/stats",
        headers=_authorization_header(),
    )

    assert response.status_code == expected_status
    assert response.json() == {
        "detail": expected_detail,
    }

    assert "Sensitive database information" not in response.text
    assert "SELECT private" not in response.text
