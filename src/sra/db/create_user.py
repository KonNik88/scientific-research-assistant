"""Create a local user account from the command line."""

import argparse
import sys
import warnings
from collections.abc import Sequence
from getpass import GetPassWarning, getpass

from sqlalchemy.exc import SQLAlchemyError

from sra.db.session import create_db_engine
from sra.db.users import (
    USER_ROLES,
    DuplicateUsernameError,
    create_user,
    validate_password,
    validate_username,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Create a user using credentials entered interactively."""
    parser = argparse.ArgumentParser(
        description="Create a Scientific Research Assistant user.",
    )
    parser.add_argument("username")
    parser.add_argument(
        "--role",
        choices=USER_ROLES,
        default="user",
        help="Account role (default: user).",
    )

    args = parser.parse_args(argv)
    username: str = args.username
    role: str = args.role

    try:
        validate_username(username)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)

            password = getpass("Password: ")
            confirmation = getpass("Confirm password: ")

    except GetPassWarning:
        print(
            "Secure password input is unavailable in this terminal.",
            file=sys.stderr,
        )
        return 1

    except (EOFError, KeyboardInterrupt):
        print("User creation cancelled.", file=sys.stderr)
        return 1

    if password != confirmation:
        print("Passwords do not match.", file=sys.stderr)
        return 1

    try:
        validate_password(password)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        engine = create_db_engine()

        try:
            user = create_user(
                engine,
                username=username,
                password=password,
                role=role,
            )
        finally:
            engine.dispose()

    except DuplicateUsernameError:
        print("Username is already registered.", file=sys.stderr)
        return 1

    except ValueError:
        print("Invalid database configuration.", file=sys.stderr)
        return 1

    except SQLAlchemyError:
        print("Database operation failed.", file=sys.stderr)
        return 1

    print(f"Created user: {user.username}")
    print(f"User ID: {user.id}")
    print(f"Role: {user.role}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
