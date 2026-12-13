"""Tests for the user creation command."""

from getpass import GetPassWarning
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from sra.db import create_user as cli
from sra.db.users import DuplicateUsernameError, UserIdentity

PASSWORD = "test-password-for-user-auth"


@pytest.fixture
def engine_factory(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace database engine creation."""
    factory = MagicMock()
    monkeypatch.setattr(cli, "create_db_engine", factory)
    return factory


@pytest.fixture
def user_creator(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace user creation."""
    creator = MagicMock(
        return_value=UserIdentity(
            id=uuid4(),
            username="researcher",
        )
    )
    monkeypatch.setattr(cli, "create_user", creator)
    return creator


@pytest.mark.parametrize(
    ("argv", "role"),
    [
        (["researcher"], "user"),
        (["researcher", "--role", "admin"], "admin"),
    ],
    ids=["default-user", "admin"],
)
def test_create_user_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine_factory: MagicMock,
    user_creator: MagicMock,
    argv: list[str],
    role: str,
) -> None:
    user_creator.return_value = UserIdentity(
        id=uuid4(),
        username="researcher",
        role=role,
    )

    monkeypatch.setattr(
        cli,
        "getpass",
        MagicMock(side_effect=[PASSWORD, PASSWORD]),
    )

    assert cli.main(argv) == 0

    engine_factory.assert_called_once_with()

    user_creator.assert_called_once_with(
        engine_factory.return_value,
        username="researcher",
        password=PASSWORD,
        role=role,
    )

    engine_factory.return_value.dispose.assert_called_once_with()

    captured = capsys.readouterr()

    assert "Created user: researcher" in captured.out
    assert f"Role: {role}" in captured.out
    assert PASSWORD not in captured.out
    assert PASSWORD not in captured.err


def test_invalid_username(
    engine_factory: MagicMock,
    user_creator: MagicMock,
) -> None:
    assert cli.main(["INVALID"]) == 1

    engine_factory.assert_not_called()
    user_creator.assert_not_called()


@pytest.mark.parametrize(
    "passwords",
    [
        (PASSWORD, "different-password"),
        ("short", "short"),
    ],
)
def test_invalid_password_input(
    monkeypatch: pytest.MonkeyPatch,
    engine_factory: MagicMock,
    user_creator: MagicMock,
    passwords: tuple[str, str],
) -> None:
    monkeypatch.setattr(
        cli,
        "getpass",
        MagicMock(side_effect=passwords),
    )

    assert cli.main(["researcher"]) == 1

    engine_factory.assert_not_called()
    user_creator.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        GetPassWarning(),
        EOFError(),
        KeyboardInterrupt(),
    ],
)
def test_password_input_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    engine_factory: MagicMock,
    user_creator: MagicMock,
    error: BaseException,
) -> None:
    monkeypatch.setattr(
        cli,
        "getpass",
        MagicMock(side_effect=error),
    )

    assert cli.main(["researcher"]) == 1

    engine_factory.assert_not_called()
    user_creator.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        DuplicateUsernameError("Duplicate username"),
        SQLAlchemyError("Sensitive database details"),
    ],
)
def test_user_creation_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine_factory: MagicMock,
    user_creator: MagicMock,
    error: Exception,
) -> None:
    monkeypatch.setattr(
        cli,
        "getpass",
        MagicMock(side_effect=[PASSWORD, PASSWORD]),
    )

    user_creator.side_effect = error

    assert cli.main(["researcher"]) == 1

    engine_factory.return_value.dispose.assert_called_once_with()

    captured = capsys.readouterr()

    assert PASSWORD not in captured.err
    assert "Sensitive database details" not in captured.err
    assert "Created user" not in captured.out


def test_invalid_database_configuration(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine_factory: MagicMock,
    user_creator: MagicMock,
) -> None:
    monkeypatch.setattr(
        cli,
        "getpass",
        MagicMock(side_effect=[PASSWORD, PASSWORD]),
    )

    engine_factory.side_effect = ValueError(
        "Sensitive configuration details",
    )

    assert cli.main(["researcher"]) == 1

    user_creator.assert_not_called()

    captured = capsys.readouterr()

    assert "Invalid database configuration" in captured.err
    assert "Sensitive configuration details" not in captured.err


def test_invalid_role(
    monkeypatch: pytest.MonkeyPatch,
    engine_factory: MagicMock,
    user_creator: MagicMock,
) -> None:
    password_reader = MagicMock()
    monkeypatch.setattr(cli, "getpass", password_reader)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["researcher", "--role", "owner"])

    assert exc_info.value.code == 2

    password_reader.assert_not_called()
    engine_factory.assert_not_called()
    user_creator.assert_not_called()
