"""Password hashing and access token management."""

import os
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "scientific-research-assistant"
JWT_AUDIENCE = "sra-api"
ACCESS_TOKEN_TTL = timedelta(minutes=30)

MIN_JWT_SECRET_BYTES = 32

_password_hasher = PasswordHash.recommended()


class InvalidAccessTokenError(ValueError):
    """Raised when an access token is invalid or expired."""


def get_jwt_secret(secret: str | None = None) -> str:
    """Resolve and validate the JWT signing secret."""
    if secret is None:
        secret = os.environ.get("SRA_JWT_SECRET")

    if secret is None or not secret.strip():
        raise ValueError("SRA_JWT_SECRET is not configured")

    if len(secret.encode("utf-8")) < MIN_JWT_SECRET_BYTES:
        raise ValueError("JWT signing secret must be at least 32 bytes")

    return secret


def hash_password(password: str) -> str:
    """Hash a password using the recommended password hasher."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Check whether a password matches a stored hash."""
    try:
        return _password_hasher.verify(
            password,
            password_hash,
        )
    except (UnknownHashError, HashVerificationError):
        return False


def create_access_token(
    user_id: UUID,
    secret: str,
) -> str:
    """Create a signed access token for a user."""
    signing_secret = get_jwt_secret(secret)
    now = datetime.now(UTC)

    payload = {
        "sub": str(user_id),
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": now,
        "exp": now + ACCESS_TOKEN_TTL,
    }

    return jwt.encode(
        payload,
        signing_secret,
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(
    token: str,
    secret: str,
) -> UUID:
    """Validate an access token and return its user identifier."""
    signing_secret = get_jwt_secret(secret)

    try:
        payload = jwt.decode(
            token,
            signing_secret,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
            options={
                "require": [
                    "sub",
                    "iss",
                    "aud",
                    "iat",
                    "exp",
                ],
            },
        )

        subject = payload["sub"]
        issued_at = payload["iat"]
        expires_at = payload["exp"]

        if not isinstance(subject, str):
            raise ValueError("Invalid token subject")

        if (
            type(issued_at) is not int
            or type(expires_at) is not int
            or expires_at <= issued_at
        ):
            raise ValueError("Invalid token timestamps")

        return UUID(subject)

    except (
        InvalidTokenError,
        ValueError,
        TypeError,
        OverflowError,
    ):
        raise InvalidAccessTokenError("Invalid or expired access token") from None
