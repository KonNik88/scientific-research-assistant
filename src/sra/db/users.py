"""User persistence and credential verification."""

import re
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.db.models import User
from sra.security import hash_password, verify_password

USERNAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{2,63}")
USER_ROLES = ("user", "admin")

MIN_PASSWORD_LENGTH = 15
MAX_PASSWORD_LENGTH = 128

_DUMMY_PASSWORD_HASH = hash_password("dummy-password-for-authentication-checks")


@dataclass(frozen=True, slots=True)
class UserIdentity:
    """Public identity of a registered user."""

    id: UUID
    username: str
    role: str = "user"


class DuplicateUsernameError(ValueError):
    """Raised when a username is already registered."""


def validate_username(username: str) -> None:
    """Validate the canonical username format."""
    if USERNAME_PATTERN.fullmatch(username) is None:
        raise ValueError(
            "Username must contain 3-64 lowercase ASCII letters, "
            "digits or underscores and start with a letter"
        )


def validate_password(password: str) -> None:
    """Validate password length for a new account."""
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must contain {MIN_PASSWORD_LENGTH}-"
            f"{MAX_PASSWORD_LENGTH} characters"
        )


def create_user(
    engine: Engine,
    *,
    username: str,
    password: str,
    role: str = "user",
) -> UserIdentity:
    """Create a user without storing the plaintext password."""
    validate_username(username)
    validate_password(password)

    if role not in USER_ROLES:
        raise ValueError("Role must be user or admin")

    user_id = uuid4()
    password_hash = hash_password(password)

    statement = (
        insert(User)
        .values(
            id=user_id,
            username=username,
            password_hash=password_hash,
            role=role,
        )
        .on_conflict_do_nothing(
            constraint="uq_users_username",
        )
        .returning(User.id)
    )

    with Session(engine) as session, session.begin():
        inserted_id = session.execute(statement).scalar_one_or_none()

        if inserted_id is None:
            raise DuplicateUsernameError("Username is already registered")

    return UserIdentity(
        id=user_id,
        username=username,
        role=role,
    )


def authenticate_user(
    engine: Engine,
    *,
    username: str,
    password: str,
) -> UserIdentity | None:
    """Authenticate a user using a username and password."""
    try:
        validate_username(username)
        validate_password(password)
    except ValueError:
        return None

    with Session(engine) as session:
        user = session.scalar(select(User).where(User.username == username))

        password_hash = _DUMMY_PASSWORD_HASH if user is None else user.password_hash

        identity = (
            None
            if user is None or not user.is_active
            else UserIdentity(
                id=user.id,
                username=user.username,
                role=user.role,
            )
        )

    if not verify_password(password, password_hash):
        return None

    return identity


def get_active_user(
    engine: Engine,
    user_id: UUID,
) -> UserIdentity | None:
    """Retrieve an active user by identifier."""
    with Session(engine) as session:
        user = session.get(User, user_id)

        if user is None or not user.is_active:
            return None

        return UserIdentity(
            id=user.id,
            username=user.username,
            role=user.role,
        )
