import pytest

from sra.db.session import create_db_engine, get_database_url

TEST_DATABASE_URL = "postgresql+psycopg://sra:test-password@localhost:5432/sra"


def test_database_url_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SRA_DATABASE_URL", TEST_DATABASE_URL)

    url = get_database_url()

    assert url.drivername == "postgresql+psycopg"
    assert url.username == "sra"
    assert url.host == "localhost"
    assert url.port == 5432
    assert url.database == "sra"


def test_explicit_database_url_takes_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "SRA_DATABASE_URL",
        "postgresql+psycopg://other@localhost/other",
    )

    url = get_database_url(TEST_DATABASE_URL)

    assert url.username == "sra"
    assert url.database == "sra"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_database_url(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
) -> None:
    if value is None:
        monkeypatch.delenv("SRA_DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("SRA_DATABASE_URL", value)

    with pytest.raises(ValueError, match="not configured"):
        get_database_url()


@pytest.mark.parametrize(
    "value",
    [
        "invalid-url",
        "sqlite:///test.db",
        "postgresql://localhost/sra",
    ],
)
def test_invalid_database_url(value: str) -> None:
    with pytest.raises(ValueError, match="SRA_DATABASE_URL"):
        get_database_url(value)


def test_create_db_engine() -> None:
    engine = create_db_engine(TEST_DATABASE_URL)

    try:
        assert engine.url == get_database_url(TEST_DATABASE_URL)
        assert engine.dialect.name == "postgresql"
        assert engine.dialect.driver == "psycopg"
    finally:
        engine.dispose()
