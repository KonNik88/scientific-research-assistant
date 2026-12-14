from sqlalchemy.schema import CreateTable

from sra.db.models import Base
from sra.db.session import create_db_engine


def test_metadata_contains_corpus_tables() -> None:
    assert {
        "corpus_snapshots",
        "papers",
        "paragraphs",
        "search_requests",
        "search_results",
        "users",
    }.issubset(Base.metadata.tables)


def test_corpus_primary_keys() -> None:
    snapshots = Base.metadata.tables["corpus_snapshots"]
    papers = Base.metadata.tables["papers"]
    paragraphs = Base.metadata.tables["paragraphs"]

    assert list(snapshots.primary_key.columns.keys()) == ["id"]
    assert list(papers.primary_key.columns.keys()) == [
        "corpus_id",
        "paper_id",
    ]
    assert list(paragraphs.primary_key.columns.keys()) == [
        "corpus_id",
        "source_id",
    ]


def test_paragraph_composite_foreign_key() -> None:
    paragraphs = Base.metadata.tables["paragraphs"]
    constraints = paragraphs.foreign_key_constraints

    assert len(constraints) == 1

    constraint = next(iter(constraints))

    assert constraint.column_keys == ["corpus_id", "paper_id"]

    assert [element.target_fullname for element in constraint.elements] == [
        "papers.corpus_id",
        "papers.paper_id",
    ]


def test_postgresql_ddl_compilation() -> None:
    engine = create_db_engine(
        "postgresql+psycopg://sra:test-password@localhost:5432/sra"
    )

    try:
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=engine.dialect))

            assert "CREATE TABLE" in ddl
            assert table.name in ddl
    finally:
        engine.dispose()


def test_search_primary_keys() -> None:
    requests = Base.metadata.tables["search_requests"]
    results = Base.metadata.tables["search_results"]

    assert tuple(requests.primary_key.columns.keys()) == ("id",)
    assert tuple(results.primary_key.columns.keys()) == (
        "request_id",
        "rank",
    )


def test_search_request_foreign_keys() -> None:
    table = Base.metadata.tables["search_requests"]

    targets = {foreign_key.target_fullname for foreign_key in table.foreign_keys}

    assert targets == {"corpus_snapshots.id", "users.id"}


def test_search_result_composite_foreign_keys() -> None:
    table = Base.metadata.tables["search_results"]

    constraints = {
        constraint.name: constraint for constraint in table.foreign_key_constraints
    }

    request_constraint = constraints["fk_search_results_requests"]
    paragraph_constraint = constraints["fk_search_results_paragraphs"]

    assert tuple(request_constraint.column_keys) == (
        "request_id",
        "corpus_id",
    )

    assert tuple(
        element.target_fullname for element in request_constraint.elements
    ) == (
        "search_requests.id",
        "search_requests.corpus_id",
    )

    assert request_constraint.ondelete == "CASCADE"

    assert tuple(paragraph_constraint.column_keys) == (
        "corpus_id",
        "source_id",
    )

    assert tuple(
        element.target_fullname for element in paragraph_constraint.elements
    ) == (
        "paragraphs.corpus_id",
        "paragraphs.source_id",
    )


def test_user_primary_key() -> None:
    table = Base.metadata.tables["users"]

    assert list(table.primary_key.columns.keys()) == ["id"]


def test_user_required_columns() -> None:
    table = Base.metadata.tables["users"]

    assert set(table.columns.keys()) == {
        "id",
        "username",
        "password_hash",
        "role",
        "is_active",
        "created_at",
    }

    assert not table.c.username.nullable
    assert not table.c.password_hash.nullable
    assert not table.c.role.nullable
    assert table.c.role.server_default is not None
    assert not table.c.is_active.nullable
    assert not table.c.created_at.nullable


def test_user_constraints() -> None:
    table = Base.metadata.tables["users"]

    constraint_names = {constraint.name for constraint in table.constraints}

    assert "uq_users_username" in constraint_names
    assert "ck_users_username_format" in constraint_names
    assert "ck_users_role" in constraint_names


def test_search_request_user_foreign_key() -> None:
    table = Base.metadata.tables["search_requests"]

    column = table.c.user_id

    assert column.nullable

    foreign_keys = list(column.foreign_keys)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key.name == "fk_search_requests_user_id"
    assert foreign_key.target_fullname == "users.id"
    assert foreign_key.ondelete == "RESTRICT"


def test_search_request_user_history_index() -> None:
    table = Base.metadata.tables["search_requests"]

    index = next(
        index
        for index in table.indexes
        if index.name == "ix_search_requests_user_created_at_id"
    )

    assert list(index.columns.keys()) == [
        "user_id",
        "created_at",
        "id",
    ]
