"""HTTP endpoints for navigating the scientific corpus."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.engine import Engine
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from sra.corpus import SourceParagraph
from sra.db.corpus_read import (
    PaperDetail,
    PaperSummary,
    get_paper,
    get_paragraph,
    list_papers,
)

logger = logging.getLogger("uvicorn.error.sra")

router = APIRouter(tags=["Scientific corpus"])


def require_corpus_database(
    request: Request,
) -> tuple[Engine, str]:
    """Resolve the database engine and active corpus snapshot."""

    engine: Engine | None = getattr(
        request.app.state,
        "db_engine",
        None,
    )

    corpus_id: str | None = getattr(
        request.app.state,
        "corpus_id",
        None,
    )

    if engine is None or corpus_id is None:
        raise HTTPException(
            status_code=503,
            detail="Corpus database is unavailable",
        )

    return engine, corpus_id


CorpusDatabase = Annotated[
    tuple[Engine, str],
    Depends(require_corpus_database),
]


@contextmanager
def _database_errors() -> Iterator[None]:
    """Translate database errors without exposing internal details."""

    try:
        yield

    except (
        OperationalError,
        InterfaceError,
        SQLAlchemyTimeoutError,
    ) as exc:
        logger.error(
            "Corpus database unavailable error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail="Corpus database is unavailable",
        ) from None

    except SQLAlchemyError as exc:
        logger.error(
            "Corpus database query failed error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Corpus database query failed",
        ) from None


@router.get("/papers")
def papers(
    database: CorpusDatabase,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> list[PaperSummary]:
    """List papers from the active scientific corpus."""

    engine, corpus_id = database

    with _database_errors():
        return list_papers(
            engine,
            corpus_id,
            limit=limit,
            offset=offset,
        )


@router.get("/papers/{paper_id}")
def paper_detail(
    paper_id: str,
    database: CorpusDatabase,
) -> PaperDetail:
    """Return paper metadata and paragraph references."""

    engine, corpus_id = database

    with _database_errors():
        paper = get_paper(
            engine,
            corpus_id,
            paper_id,
        )

    if paper is None:
        raise HTTPException(
            status_code=404,
            detail="Paper not found",
        )

    return paper


@router.get("/paragraphs/{source_id}")
def paragraph_detail(
    source_id: str,
    database: CorpusDatabase,
) -> SourceParagraph:
    """Return original scientific text with source provenance."""

    engine, corpus_id = database

    with _database_errors():
        paragraph = get_paragraph(
            engine,
            corpus_id,
            source_id,
        )

    if paragraph is None:
        raise HTTPException(
            status_code=404,
            detail="Paragraph not found",
        )

    return paragraph
