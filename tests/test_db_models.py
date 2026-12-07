from sqlalchemy.schema import CreateTable

from sra.db.models import Base
from sra.db.session import create_db_engine


def test_metadata_contains_corpus_tables() -> None:
    assert {
        "corpus_snapshots",
        "papers",
        "paragraphs",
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
