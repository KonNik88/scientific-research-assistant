"""Tests for HTTP authentication and user identity."""

from dataclasses import replace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from sra import auth_api
from sra.db.users import UserIdentity
from sra.security import (
    create_access_token,
    decode_access_token,
)

TEST_SECRET = "a" * 64
TEST_PASSWORD = "test-password-for-user-auth"

USER = UserIdentity(
    id=uuid4(),
    username="researcher",
)


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.state.db_engine = MagicMock(spec=Engine)
    application.state.jwt_secret = TEST_SECRET

    application.include_router(auth_api.router)

    @application.get("/admin-test")
    def admin_endpoint(
        user: auth_api.AdminUser,
    ) -> dict[str, str]:
        return {"role": user.role}

    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth_mock(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock(return_value=USER)

    monkeypatch.setattr(
        auth_api,
        "authenticate_user",
        mock,
    )

    return mock


@pytest.fixture
def active_user_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> MagicMock:
    mock = MagicMock(return_value=USER)

    monkeypatch.setattr(
        auth_api,
        "get_active_user",
        mock,
    )

    return mock


def _authorization_header() -> dict[str, str]:
    token = create_access_token(USER.id, TEST_SECRET)

    return {"Authorization": f"Bearer {token}"}


def test_login_success(
    app: FastAPI,
    client: TestClient,
    auth_mock: MagicMock,
) -> None:
    response = client.post(
        "/auth/login",
        json={
            "username": USER.username,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["token_type"] == "bearer"

    assert (
        decode_access_token(
            body["access_token"],
            TEST_SECRET,
        )
        == USER.id
    )

    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Pragma"] == "no-cache"

    auth_mock.assert_called_once_with(
        app.state.db_engine,
        username=USER.username,
        password=TEST_PASSWORD,
    )

    assert TEST_PASSWORD not in response.text


def test_invalid_login(
    client: TestClient,
    auth_mock: MagicMock,
) -> None:
    auth_mock.return_value = None

    response = client.post(
        "/auth/login",
        json={
            "username": USER.username,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"

    assert response.json() == {
        "detail": "Invalid authentication credentials",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"password": TEST_PASSWORD},
        {
            "username": "researcher",
            "password": 123,
        },
        {
            "username": "researcher",
            "password": TEST_PASSWORD,
            "unexpected": "value",
        },
        {
            "username": "researcher",
            "password": TEST_PASSWORD * 10,
        },
    ],
)
def test_invalid_login_payload(
    client: TestClient,
    auth_mock: MagicMock,
    payload: dict[str, object],
) -> None:
    response = client.post(
        "/auth/login",
        json=payload,
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid authentication payload",
    }

    assert TEST_PASSWORD not in response.text

    auth_mock.assert_not_called()


def test_malformed_login_json(
    client: TestClient,
    auth_mock: MagicMock,
) -> None:
    response = client.post(
        "/auth/login",
        content=f'{{"password": "{TEST_PASSWORD}"',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert TEST_PASSWORD not in response.text

    auth_mock.assert_not_called()


@pytest.mark.parametrize("role", ["user", "admin"])
def test_current_user(
    app: FastAPI,
    client: TestClient,
    active_user_mock: MagicMock,
    role: str,
) -> None:
    active_user_mock.return_value = replace(
        USER,
        role=role,
    )

    response = client.get(
        "/auth/me",
        headers=_authorization_header(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "id": str(USER.id),
        "username": USER.username,
        "role": role,
    }

    assert response.headers["Cache-Control"] == "no-store"
    active_user_mock.assert_called_once_with(
        app.state.db_engine,
        USER.id,
    )


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "Basic invalid",
        "Bearer invalid",
        "Bearer",
    ],
)
def test_current_user_invalid_credentials(
    client: TestClient,
    active_user_mock: MagicMock,
    authorization: str | None,
) -> None:
    headers = {"Authorization": authorization} if authorization is not None else {}

    response = client.get(
        "/auth/me",
        headers=headers,
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"

    active_user_mock.assert_not_called()


def test_current_user_wrong_signing_secret(
    client: TestClient,
    active_user_mock: MagicMock,
) -> None:
    token = create_access_token(USER.id, "b" * 64)

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401

    active_user_mock.assert_not_called()


def test_current_user_inactive_or_missing(
    client: TestClient,
    active_user_mock: MagicMock,
) -> None:
    active_user_mock.return_value = None

    response = client.get(
        "/auth/me",
        headers=_authorization_header(),
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "state_attribute",
    ["db_engine", "jwt_secret"],
)
def test_authentication_unavailable(
    app: FastAPI,
    client: TestClient,
    auth_mock: MagicMock,
    active_user_mock: MagicMock,
    state_attribute: str,
) -> None:
    setattr(app.state, state_attribute, None)

    login_response = client.post(
        "/auth/login",
        json={
            "username": USER.username,
            "password": TEST_PASSWORD,
        },
    )

    me_response = client.get(
        "/auth/me",
        headers=_authorization_header(),
    )

    assert login_response.status_code == 503
    assert me_response.status_code == 503

    auth_mock.assert_not_called()
    active_user_mock.assert_not_called()


def test_login_database_error(
    client: TestClient,
    auth_mock: MagicMock,
) -> None:
    auth_mock.side_effect = SQLAlchemyError(
        "Sensitive database information",
    )

    response = client.post(
        "/auth/login",
        json={
            "username": USER.username,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 500
    assert "Sensitive database information" not in response.text
    assert TEST_PASSWORD not in response.text


def test_current_user_database_error(
    client: TestClient,
    active_user_mock: MagicMock,
) -> None:
    active_user_mock.side_effect = SQLAlchemyError(
        "Sensitive database information",
    )

    response = client.get(
        "/auth/me",
        headers=_authorization_header(),
    )

    assert response.status_code == 500
    assert "Sensitive database information" not in response.text


def test_database_mode_requires_jwt_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sra import api

    monkeypatch.delenv("SRA_JWT_SECRET", raising=False)

    engine_factory = MagicMock()
    loader = MagicMock()

    monkeypatch.setattr(api, "create_db_engine", engine_factory)
    monkeypatch.setattr(api, "load_frozen_dense_corpus", loader)

    application = api.create_app(
        database_url="postgresql+psycopg://localhost/sra",
    )

    with pytest.raises(ValueError, match="SRA_JWT_SECRET"), TestClient(application):
        pass

    engine_factory.assert_not_called()
    loader.assert_not_called()


def test_database_mode_rejects_short_jwt_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sra import api

    engine_factory = MagicMock()
    loader = MagicMock()

    monkeypatch.setattr(api, "create_db_engine", engine_factory)
    monkeypatch.setattr(api, "load_frozen_dense_corpus", loader)

    application = api.create_app(
        database_url="postgresql+psycopg://localhost/sra",
        jwt_secret="short",
    )

    with pytest.raises(ValueError), TestClient(application):
        pass

    engine_factory.assert_not_called()
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("role", "expected_status"),
    [
        ("admin", 200),
        ("user", 403),
        ("unknown", 403),
    ],
)
def test_admin_access(
    client: TestClient,
    active_user_mock: MagicMock,
    role: str,
    expected_status: int,
) -> None:
    active_user_mock.return_value = replace(
        USER,
        role=role,
    )

    response = client.get(
        "/admin-test",
        headers=_authorization_header(),
    )

    assert response.status_code == expected_status

    if expected_status == 200:
        assert response.json() == {"role": "admin"}
    else:
        assert response.json() == {
            "detail": "Administrator privileges required",
        }


@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer invalid"],
)
def test_admin_access_requires_authentication(
    client: TestClient,
    active_user_mock: MagicMock,
    authorization: str | None,
) -> None:
    headers = {"Authorization": authorization} if authorization is not None else {}

    response = client.get(
        "/admin-test",
        headers=headers,
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"

    active_user_mock.assert_not_called()


def test_admin_access_requires_active_user(
    client: TestClient,
    active_user_mock: MagicMock,
) -> None:
    active_user_mock.return_value = None

    response = client.get(
        "/admin-test",
        headers=_authorization_header(),
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_admin_access_uses_current_role(
    client: TestClient,
    active_user_mock: MagicMock,
) -> None:
    headers = _authorization_header()

    active_user_mock.return_value = replace(
        USER,
        role="admin",
    )

    response = client.get(
        "/admin-test",
        headers=headers,
    )

    assert response.status_code == 200

    active_user_mock.return_value = replace(
        USER,
        role="user",
    )

    response = client.get(
        "/admin-test",
        headers=headers,
    )

    assert response.status_code == 403
    assert active_user_mock.call_count == 2
