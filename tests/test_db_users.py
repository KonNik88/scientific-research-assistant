"""Tests for user persistence and authentication."""

import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from sqlalchemy import delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.db.models import User
from sra.db.session import create_db_engine
from sra.db.users import (
    DuplicateUsernameError,
    authenticate_user,
    create_user,
    get_active_user,
    validate_password,
    validate_username,
)
from sra.security import verify_password

TEST_PASSWORD = "test-password-for-user-auth"


@pytest.mark.parametrize(
    "username",
    ["abc", "researcher", "user_123", "a" * 64],
    ids=["minimum", "letters", "alphanumeric", "maximum"],
)
def test_valid_username(username: str) -> None:
    validate_username(username)


@pytest.mark.parametrize(
    "username",
    [
        "",
        "ab",
        "a" * 65,
        "Researcher",
        "123user",
        "user-name",
        "user name",
        "исследователь",
    ],
    ids=[
        "empty",
        "too-short",
        "too-long",
        "uppercase",
        "starts-with-digit",
        "hyphen",
        "whitespace",
        "non-ascii",
    ],
)
def test_invalid_username(username: str) -> None:
    with pytest.raises(ValueError, match="Username"):
        validate_username(username)


@pytest.mark.parametrize(
    "password",
    [
        "a" * 15,
        "a" * 128,
        "A long password with spaces",
    ],
    ids=["minimum", "maximum", "passphrase"],
)
def test_valid_password(password: str) -> None:
    validate_password(password)


@pytest.mark.parametrize(
    "password",
    ["", "a" * 14, "a" * 129],
    ids=["empty", "too-short", "too-long"],
)
def test_invalid_password(password: str) -> None:
    with pytest.raises(ValueError, match="Password"):
        validate_password(password)


@pytest.fixture
def postgres_engine() -> Iterator[Engine]:
    database_url = os.environ.get("SRA_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("SRA_TEST_DATABASE_URL is not configured")

    engine = create_db_engine(database_url)

    try:
        yield engine
    finally:
        engine.dispose()


def test_user_lifecycle_in_postgresql(
    postgres_engine: Engine,
) -> None:
    username = f"test_{uuid4().hex}"

    identity = create_user(
        postgres_engine,
        username=username,
        password=TEST_PASSWORD,
    )

    try:
        assert identity.username == username

        with Session(postgres_engine) as session:
            stored_user = session.get(User, identity.id)

            assert stored_user is not None
            assert stored_user.username == username
            assert stored_user.is_active
            assert stored_user.created_at is not None

            assert stored_user.password_hash != TEST_PASSWORD

            assert stored_user.password_hash.startswith("$argon2id$")

            assert verify_password(
                TEST_PASSWORD,
                stored_user.password_hash,
            )

        assert (
            authenticate_user(
                postgres_engine,
                username=username,
                password=TEST_PASSWORD,
            )
            == identity
        )

        assert (
            authenticate_user(
                postgres_engine,
                username=username,
                password="incorrect-test-password",
            )
            is None
        )

        assert (
            authenticate_user(
                postgres_engine,
                username=f"missing_{uuid4().hex}",
                password=TEST_PASSWORD,
            )
            is None
        )

        assert (
            get_active_user(
                postgres_engine,
                identity.id,
            )
            == identity
        )

        assert (
            get_active_user(
                postgres_engine,
                uuid4(),
            )
            is None
        )

        with pytest.raises(DuplicateUsernameError):
            create_user(
                postgres_engine,
                username=username,
                password="another-test-password",
            )

        # A duplicate registration must not change the password.
        assert (
            authenticate_user(
                postgres_engine,
                username=username,
                password=TEST_PASSWORD,
            )
            == identity
        )

        assert (
            authenticate_user(
                postgres_engine,
                username=username,
                password="another-test-password",
            )
            is None
        )

        # Deactivate the existing account.
        with (
            Session(postgres_engine) as session,
            session.begin(),
        ):
            stored_user = session.get(User, identity.id)

            assert stored_user is not None
            stored_user.is_active = False

        assert (
            authenticate_user(
                postgres_engine,
                username=username,
                password=TEST_PASSWORD,
            )
            is None
        )

        assert (
            get_active_user(
                postgres_engine,
                identity.id,
            )
            is None
        )

    finally:
        with (
            Session(postgres_engine) as session,
            session.begin(),
        ):
            session.execute(delete(User).where(User.id == identity.id))
