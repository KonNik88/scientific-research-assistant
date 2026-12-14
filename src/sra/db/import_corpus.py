"""Transactional import of the verified frozen scientific corpus."""

import json
import os
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.corpus import SourceParagraph
from sra.db.models import CorpusSnapshot, Paper, Paragraph
from sra.db.session import create_db_engine
from sra.frozen_corpus import (
    frozen_corpus_id,
    frozen_source_manifest,
    load_frozen_corpus,
)


def _paper_metadata(
    corpus: Sequence[SourceParagraph],
) -> dict[str, tuple[str, str]]:
    """Collect and validate paper-level provenance."""
    papers: dict[str, tuple[str, str]] = {}

    for paragraph in corpus:
        metadata = (
            paragraph.source_sha256,
            paragraph.main_tex,
        )

        previous = papers.setdefault(
            paragraph.paper_id,
            metadata,
        )

        if previous != metadata:
            raise ValueError(f"Conflicting paper metadata: {paragraph.paper_id}")

    return papers


def _paragraph_record(
    corpus_id: str,
    ordinal: int,
    paragraph: SourceParagraph,
) -> dict[str, object]:
    """Convert a validated paragraph to its relational representation."""
    return {
        "corpus_id": corpus_id,
        "ordinal": ordinal,
        **paragraph.model_dump(
            mode="json",
            exclude={"source_sha256", "main_tex"},
        ),
    }


def _verify_import(
    session: Session,
    corpus_id: str,
    corpus: Sequence[SourceParagraph],
) -> None:
    """Verify that stored scientific data match the frozen corpus."""
    snapshot = session.get(CorpusSnapshot, corpus_id)

    if snapshot is None:
        raise ValueError("Corpus snapshot is missing")

    if snapshot.source_files != frozen_source_manifest():
        raise ValueError("Corpus snapshot manifest mismatch")

    stored_papers = session.scalars(
        select(Paper).where(Paper.corpus_id == corpus_id)
    ).all()

    actual_papers = {
        paper.paper_id: (
            paper.source_sha256,
            paper.main_tex,
        )
        for paper in stored_papers
    }

    if actual_papers != _paper_metadata(corpus):
        raise ValueError("Stored paper metadata mismatch")

    stored_paragraphs = session.scalars(
        select(Paragraph)
        .where(Paragraph.corpus_id == corpus_id)
        .order_by(Paragraph.ordinal)
    ).all()

    if len(stored_paragraphs) != len(corpus):
        raise ValueError("Stored paragraph count mismatch")

    for ordinal, (stored, paragraph) in enumerate(
        zip(stored_paragraphs, corpus, strict=True)
    ):
        expected = _paragraph_record(
            corpus_id,
            ordinal,
            paragraph,
        )

        actual = {field: getattr(stored, field) for field in expected}

        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Stored paragraph mismatch: {paragraph.source_id}")


def import_frozen_corpus(
    engine: Engine,
    data_dir: Path,
) -> bool:
    """Import the frozen corpus or verify an existing identical snapshot.

    Return True if a new snapshot was inserted, False if an existing
    snapshot was successfully verified.
    """
    corpus = load_frozen_corpus(data_dir)

    corpus_id = frozen_corpus_id()
    source_manifest = frozen_source_manifest()
    papers = _paper_metadata(corpus)

    with Session(engine) as session, session.begin():
        statement = (
            insert(CorpusSnapshot)
            .values(
                id=corpus_id,
                source_files=source_manifest,
            )
            .on_conflict_do_nothing(index_elements=[CorpusSnapshot.id])
            .returning(CorpusSnapshot.id)
        )

        inserted = session.scalar(statement) is not None

        if inserted:
            session.add_all(
                [
                    Paper(
                        corpus_id=corpus_id,
                        paper_id=paper_id,
                        source_sha256=metadata[0],
                        main_tex=metadata[1],
                    )
                    for paper_id, metadata in papers.items()
                ]
            )

            session.flush()

            session.add_all(
                [
                    Paragraph(
                        **_paragraph_record(
                            corpus_id,
                            ordinal,
                            paragraph,
                        )
                    )
                    for ordinal, paragraph in enumerate(corpus)
                ]
            )

            session.flush()

        _verify_import(
            session,
            corpus_id,
            corpus,
        )

    return inserted


def main() -> None:
    """Import the configured frozen corpus into PostgreSQL."""
    data_dir = Path(os.environ.get("SRA_DATA_DIR", "research/data"))

    engine = create_db_engine()

    try:
        inserted = import_frozen_corpus(engine, data_dir)

        print(f"Corpus ID: {frozen_corpus_id()}")

        if inserted:
            print("Corpus imported and verified")
        else:
            print("Existing corpus verified; no changes")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
