"""Tests for password hashing and access tokens."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from sra.security import (
    ACCESS_TOKEN_TTL,
    JWT_ALGORITHM,
    JWT_AUDIENCE,
    JWT_ISSUER,
    InvalidAccessTokenError,
    create_access_token,
    decode_access_token,
    get_jwt_secret,
    hash_password,
    verify_password,
)

TEST_SECRET = "a" * 64
OTHER_SECRET = "b" * 64
TEST_PASSWORD = "test-password-for-security-checks"


def test_password_hash_uses_argon2id() -> None:
    password_hash = hash_password(TEST_PASSWORD)

    assert password_hash != TEST_PASSWORD
    assert password_hash.startswith("$argon2id$")


def test_password_verification() -> None:
    password_hash = hash_password(TEST_PASSWORD)

    assert verify_password(TEST_PASSWORD, password_hash)
    assert not verify_password("wrong-password", password_hash)


def test_password_hash_uses_random_salt() -> None:
    first = hash_password(TEST_PASSWORD)
    second = hash_password(TEST_PASSWORD)

    assert first != second
    assert verify_password(TEST_PASSWORD, first)
    assert verify_password(TEST_PASSWORD, second)


@pytest.mark.parametrize(
    "password_hash",
    ["", "not-a-password-hash", "$argon2id$invalid"],
    ids=["empty", "unknown", "malformed-argon2"],
)
def test_invalid_password_hash(password_hash: str) -> None:
    assert not verify_password(TEST_PASSWORD, password_hash)


def test_jwt_secret_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SRA_JWT_SECRET", TEST_SECRET)

    assert get_jwt_secret() == TEST_SECRET


def test_explicit_jwt_secret_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SRA_JWT_SECRET", OTHER_SECRET)

    assert get_jwt_secret(TEST_SECRET) == TEST_SECRET


def test_missing_jwt_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SRA_JWT_SECRET", raising=False)

    with pytest.raises(ValueError, match="not configured"):
        get_jwt_secret()


@pytest.mark.parametrize(
    "secret",
    ["", "   ", "short-secret"],
    ids=["empty", "whitespace", "too-short"],
)
def test_invalid_jwt_secret(secret: str) -> None:
    with pytest.raises(ValueError):
        get_jwt_secret(secret)


def test_access_token_roundtrip() -> None:
    user_id = uuid4()
    token = create_access_token(user_id, TEST_SECRET)

    assert decode_access_token(token, TEST_SECRET) == user_id


def test_access_token_claims() -> None:
    user_id = uuid4()
    token = create_access_token(user_id, TEST_SECRET)

    payload = jwt.decode(
        token,
        TEST_SECRET,
        algorithms=[JWT_ALGORITHM],
        issuer=JWT_ISSUER,
        audience=JWT_AUDIENCE,
    )

    assert payload["sub"] == str(user_id)
    assert payload["iss"] == JWT_ISSUER
    assert payload["aud"] == JWT_AUDIENCE
    assert payload["exp"] - payload["iat"] == (ACCESS_TOKEN_TTL.total_seconds())


def test_access_token_wrong_secret() -> None:
    token = create_access_token(uuid4(), TEST_SECRET)

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, OTHER_SECRET)


def test_malformed_access_token() -> None:
    with pytest.raises(InvalidAccessTokenError):
        decode_access_token("not-a-token", TEST_SECRET)


def _valid_claims() -> dict[str, object]:
    now = datetime.now(UTC)

    return {
        "sub": str(uuid4()),
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": now,
        "exp": now + ACCESS_TOKEN_TTL,
    }


def test_expired_access_token() -> None:
    claims = _valid_claims()
    now = datetime.now(UTC)

    claims["iat"] = now - timedelta(hours=1)
    claims["exp"] = now - timedelta(minutes=1)

    token = jwt.encode(
        claims,
        TEST_SECRET,
        algorithm=JWT_ALGORITHM,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)


@pytest.mark.parametrize(
    "claim",
    ["sub", "iss", "aud", "iat", "exp"],
)
def test_missing_required_claim(claim: str) -> None:
    claims = _valid_claims()
    del claims[claim]

    token = jwt.encode(
        claims,
        TEST_SECRET,
        algorithm=JWT_ALGORITHM,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)


@pytest.mark.parametrize(
    ("claim", "value"),
    [
        ("sub", "invalid-uuid"),
        ("iss", "another-service"),
        ("aud", "another-api"),
    ],
    ids=["subject", "issuer", "audience"],
)
def test_invalid_token_claim(
    claim: str,
    value: str,
) -> None:
    claims = _valid_claims()
    claims[claim] = value

    token = jwt.encode(
        claims,
        TEST_SECRET,
        algorithm=JWT_ALGORITHM,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)


def test_reject_unexpected_signing_algorithm() -> None:
    token = jwt.encode(
        _valid_claims(),
        TEST_SECRET,
        algorithm="HS512",
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)


def test_reject_unsigned_token() -> None:
    token = jwt.encode(
        _valid_claims(),
        "",
        algorithm="none",
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)


def test_reject_invalid_token_timestamps() -> None:
    claims = _valid_claims()
    claims["iat"] = datetime.now(UTC) + timedelta(minutes=5)

    token = jwt.encode(
        claims,
        TEST_SECRET,
        algorithm=JWT_ALGORITHM,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token(token, TEST_SECRET)
