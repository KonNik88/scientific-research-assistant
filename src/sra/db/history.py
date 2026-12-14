"""Persistence and owner-scoped reading of scientific retrieval history."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isfinite
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict
from sqlalchemy import and_, delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.db.corpus_read import to_source_paragraph
from sra.db.models import (
    CorpusSnapshot,
    Paper,
    Paragraph,
    SearchRequest,
    SearchResult,
    User,
)
from sra.retrieval import RetrievalResult


def check_history_database(
    engine: Engine,
    corpus_id: str,
) -> None:
    """Check that the history schema and corpus snapshot are available."""

    with Session(engine) as session:
        snapshot = session.get(CorpusSnapshot, corpus_id)

        if snapshot is None:
            raise RuntimeError("Required corpus snapshot is not imported")

        session.execute(
            select(
                SearchRequest.id,
                SearchRequest.user_id,
            ).limit(0)
        )

        session.execute(select(SearchResult.request_id).limit(0))

        session.execute(
            select(
                User.id,
                User.username,
                User.password_hash,
                User.is_active,
                User.role,
            ).limit(0)
        )


def _validate_history(
    question: str,
    top_k: int,
    inference_ms: float,
    results: Sequence[RetrievalResult],
) -> None:
    """Validate retrieval history before opening a transaction."""

    if not question.strip() or len(question) > 4096:
        raise ValueError("Invalid question")

    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")

    if not isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("Invalid inference time")

    if len(results) > top_k:
        raise ValueError("Result count exceeds top_k")

    source_ids: set[str] = set()

    for expected_rank, result in enumerate(results, start=1):
        if result.rank != expected_rank:
            raise ValueError("Result ranks must be consecutive")

        if not isfinite(result.score):
            raise ValueError("Result score must be finite")

        source_id = result.paragraph.source_id

        if source_id in source_ids:
            raise ValueError("Duplicate result source_id")

        source_ids.add(source_id)


def save_search_history(
    engine: Engine,
    *,
    user_id: UUID,
    corpus_id: str,
    question: str,
    top_k: int,
    pipeline_metadata: Mapping[str, object],
    inference_ms: float,
    results: Sequence[RetrievalResult],
) -> UUID:
    """Atomically save an authenticated user's request and ranked results."""

    # Legacy rows allow NULL in the database. All new searches need an owner.
    if not isinstance(user_id, UUID):
        raise ValueError("A user UUID is required")

    _validate_history(
        question,
        top_k,
        inference_ms,
        results,
    )

    request_id = uuid4()

    with Session(engine) as session, session.begin():
        session.add(
            SearchRequest(
                id=request_id,
                user_id=user_id,
                corpus_id=corpus_id,
                question=question,
                top_k=top_k,
                pipeline_metadata=dict(pipeline_metadata),
                inference_ms=inference_ms,
            )
        )

        session.flush()

        session.add_all(
            [
                SearchResult(
                    request_id=request_id,
                    corpus_id=corpus_id,
                    rank=result.rank,
                    source_id=result.paragraph.source_id,
                    score=result.score,
                )
                for result in results
            ]
        )

    return request_id


class HistorySummary(BaseModel):
    """Metadata of a stored scientific search."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    corpus_id: str
    question: str
    top_k: int
    inference_ms: float
    created_at: datetime


class HistoryDetail(HistorySummary):
    """Stored search with its original ranking and pipeline metadata."""

    pipeline_metadata: dict[str, object]
    results: list[RetrievalResult]


def list_search_history(
    engine: Engine,
    *,
    user_id: UUID,
    limit: int = 50,
    offset: int = 0,
) -> list[HistorySummary]:
    """List only the owner's searches, newest first."""
    if not isinstance(user_id, UUID):
        raise ValueError("A user UUID is required")

    statement = (
        select(
            SearchRequest.id,
            SearchRequest.corpus_id,
            SearchRequest.question,
            SearchRequest.top_k,
            SearchRequest.inference_ms,
            SearchRequest.created_at,
        )
        .where(SearchRequest.user_id == user_id)
        .order_by(SearchRequest.created_at.desc(), SearchRequest.id.desc())
        .limit(limit)
        .offset(offset)
    )

    with Session(engine) as session:
        return [
            HistorySummary.model_validate(row) for row in session.execute(statement)
        ]


def get_search_history(
    engine: Engine,
    *,
    user_id: UUID,
    request_id: UUID,
) -> HistoryDetail | None:
    """Read an owned search and its results from the original corpus snapshot."""
    if not isinstance(user_id, UUID):
        raise ValueError("A user UUID is required")

    statement = (
        select(SearchRequest, SearchResult, Paragraph, Paper)
        .select_from(SearchRequest)
        .outerjoin(
            SearchResult,
            and_(
                SearchResult.request_id == SearchRequest.id,
                SearchResult.corpus_id == SearchRequest.corpus_id,
            ),
        )
        .outerjoin(
            Paragraph,
            and_(
                Paragraph.corpus_id == SearchResult.corpus_id,
                Paragraph.source_id == SearchResult.source_id,
            ),
        )
        .outerjoin(
            Paper,
            and_(
                Paper.corpus_id == Paragraph.corpus_id,
                Paper.paper_id == Paragraph.paper_id,
            ),
        )
        .where(SearchRequest.id == request_id, SearchRequest.user_id == user_id)
        .order_by(SearchResult.rank)
    )

    with Session(engine) as session:
        rows = session.execute(statement).all()
        if not rows:
            return None

        request = rows[0][0]
        results = []
        for _, result, paragraph, paper in rows:
            if result is None:
                continue
            if paragraph is None or paper is None:
                raise RuntimeError("Stored search result has no source paragraph")

            results.append(
                RetrievalResult(
                    rank=result.rank,
                    score=result.score,
                    paragraph=to_source_paragraph(paragraph, paper),
                )
            )

        return HistoryDetail(
            **HistorySummary.model_validate(request).model_dump(),
            pipeline_metadata=request.pipeline_metadata,
            results=results,
        )


def delete_search_history(
    engine: Engine,
    *,
    user_id: UUID,
) -> int:
    """Atomically delete only the owner's searches and return their count."""
    if not isinstance(user_id, UUID):
        raise ValueError("A user UUID is required")

    deleted = (
        delete(SearchRequest)
        .where(SearchRequest.user_id == user_id)
        .returning(SearchRequest.id)
        .cte("deleted_requests")
    )
    statement = select(func.count()).select_from(deleted)

    with Session(engine) as session, session.begin():
        deleted_count = session.execute(statement).scalar_one()

    return deleted_count
