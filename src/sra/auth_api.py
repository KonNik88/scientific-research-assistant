"""HTTP authentication endpoints and user identity dependencies."""

import logging
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy.engine import Engine
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from sra.db.users import (
    MAX_PASSWORD_LENGTH,
    UserIdentity,
    authenticate_user,
    get_active_user,
)
from sra.security import (
    InvalidAccessTokenError,
    create_access_token,
    decode_access_token,
)

logger = logging.getLogger("uvicorn.error.sra")


class AuthRoute(APIRoute):
    """Prevent authentication payloads from leaking in validation errors."""

    def get_route_handler(
        self,
    ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_handler = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original_handler(request)
            except RequestValidationError:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid authentication payload",
                ) from None

        return handler


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
    route_class=AuthRoute,
)

bearer_scheme = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    """Credentials supplied by a user."""

    model_config = ConfigDict(strict=True, extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(
        min_length=1,
        max_length=MAX_PASSWORD_LENGTH,
    )


class TokenResponse(BaseModel):
    """Issued access token."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"


class UserResponse(BaseModel):
    """Public representation of an authenticated user."""

    id: UUID
    username: str
    role: str


def require_auth_context(
    request: Request,
) -> tuple[Engine, str]:
    """Resolve the database engine and JWT signing secret."""
    engine: Engine | None = getattr(request.app.state, "db_engine", None)
    secret: str | None = getattr(request.app.state, "jwt_secret", None)

    if engine is None or secret is None:
        raise HTTPException(
            status_code=503,
            detail="Authentication service is unavailable",
        )

    return engine, secret


AuthContext = Annotated[
    tuple[Engine, str],
    Depends(require_auth_context),
]

BearerCredentials = Annotated[
    HTTPAuthorizationCredentials | None,
    Depends(bearer_scheme),
]


@contextmanager
def _database_errors() -> Iterator[None]:
    """Translate database failures without exposing internal details."""
    try:
        yield

    except (
        OperationalError,
        InterfaceError,
        SQLAlchemyTimeoutError,
    ) as exc:
        logger.error(
            "Authentication database unavailable error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail="Authentication service is unavailable",
        ) from None

    except SQLAlchemyError as exc:
        logger.error(
            "Authentication database query failed error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Authentication operation failed",
        ) from None


def _unauthorized() -> HTTPException:
    """Return a generic authentication failure."""
    return HTTPException(
        status_code=401,
        detail="Invalid authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_current_user(
    context: AuthContext,
    credentials: BearerCredentials,
) -> UserIdentity:
    """Verify the access token and resolve an active user."""
    engine, secret = context

    if credentials is None:
        raise _unauthorized()

    try:
        user_id = decode_access_token(
            credentials.credentials,
            secret,
        )
    except InvalidAccessTokenError:
        raise _unauthorized() from None

    with _database_errors():
        user = get_active_user(engine, user_id)

    if user is None:
        raise _unauthorized()

    return user


CurrentUser = Annotated[
    UserIdentity,
    Depends(require_current_user),
]


def require_admin(user: CurrentUser) -> UserIdentity:
    """Require an authenticated user with the admin role."""
    if user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator privileges required",
        )

    return user


AdminUser = Annotated[
    UserIdentity,
    Depends(require_admin),
]


@router.post(
    "/login",
    responses={
        401: {"description": "Invalid credentials"},
        422: {"description": "Invalid authentication payload"},
        503: {"description": "Authentication unavailable"},
    },
)
def login(
    payload: LoginRequest,
    response: Response,
    context: AuthContext,
) -> TokenResponse:
    """Authenticate a user and issue an access token."""
    engine, secret = context

    with _database_errors():
        user = authenticate_user(
            engine,
            username=payload.username,
            password=payload.password.get_secret_value(),
        )

    if user is None:
        raise _unauthorized()

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return TokenResponse(
        access_token=create_access_token(user.id, secret),
    )


@router.get(
    "/me",
    responses={
        401: {"description": "Authentication required"},
        503: {"description": "Authentication unavailable"},
    },
)
def me(
    user: CurrentUser,
    response: Response,
) -> UserResponse:
    """Return the authenticated user's public identity."""
    response.headers["Cache-Control"] = "no-store"

    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role,
    )
