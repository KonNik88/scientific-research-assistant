"""Transactional persistence of scientific retrieval history."""

from collections.abc import Mapping, Sequence
from math import isfinite
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.db.models import (
    CorpusSnapshot,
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
