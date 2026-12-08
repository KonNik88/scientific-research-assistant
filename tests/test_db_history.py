import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sra.db.history import _validate_history, save_search_history
from sra.db.models import SearchRequest, SearchResult
from sra.db.session import create_db_engine
from sra.frozen_corpus import frozen_corpus_id, load_frozen_corpus
from sra.retrieval import RetrievalResult


@pytest.fixture(scope="module")
def results() -> tuple[RetrievalResult, ...]:
    corpus = load_frozen_corpus(Path("research/data"))

    return (
        RetrievalResult(
            rank=1,
            score=3.25,
            paragraph=corpus[0],
        ),
        RetrievalResult(
            rank=2,
            score=-0.75,
            paragraph=corpus[1],
        ),
    )


@pytest.mark.parametrize(
    ("question", "top_k", "inference_ms"),
    [
        ("   ", 10, 100.0),
        ("x" * 4097, 10, 100.0),
        ("Attention mechanism", 0, 100.0),
        ("Attention mechanism", 11, 100.0),
        ("Attention mechanism", 10, -1.0),
        ("Attention mechanism", 10, float("nan")),
        ("Attention mechanism", 10, float("inf")),
    ],
    ids=[
        "blank_question",
        "question_too_long",
        "top_k_zero",
        "top_k_above_limit",
        "negative_inference_time",
        "nan_inference_time",
        "infinite_inference_time",
    ],
)
def test_invalid_request_metadata(
    question: str,
    top_k: int,
    inference_ms: float,
    results: tuple[RetrievalResult, ...],
) -> None:
    with pytest.raises(ValueError):
        _validate_history(
            question,
            top_k,
            inference_ms,
            results,
        )


@pytest.mark.parametrize(
    "case",
    [
        "incorrect_rank",
        "duplicate_source",
        "nan_score",
        "infinite_score",
        "too_many_results",
    ],
)
def test_invalid_results(
    case: str,
    results: tuple[RetrievalResult, ...],
) -> None:
    first, second = results
    top_k = 10

    if case == "incorrect_rank":
        results = (replace(first, rank=2), second)
    elif case == "duplicate_source":
        results = (
            first,
            replace(second, paragraph=first.paragraph),
        )
    elif case == "nan_score":
        results = (replace(first, score=float("nan")), second)
    elif case == "infinite_score":
        results = (replace(first, score=float("inf")), second)
    elif case == "too_many_results":
        top_k = 1

    with pytest.raises(ValueError):
        _validate_history(
            "Attention mechanism",
            top_k,
            100.0,
            results,
        )


@pytest.fixture
def history_engine() -> Iterator[Engine]:
    database_url = os.environ.get("SRA_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("SRA_TEST_DATABASE_URL is not configured")

    engine = create_db_engine(database_url)

    try:
        yield engine
    finally:
        engine.dispose()


def test_save_search_history(
    history_engine: Engine,
    results: tuple[RetrievalResult, ...],
) -> None:
    corpus_id = frozen_corpus_id()
    question = f"Integration test {uuid4()}"
    metadata = {
        "service_version": "0.1.0",
        "device": "cpu",
    }

    request_id = save_search_history(
        history_engine,
        corpus_id=corpus_id,
        question=question,
        top_k=10,
        pipeline_metadata=metadata,
        inference_ms=123.5,
        results=results,
    )

    try:
        with Session(history_engine) as session:
            request = session.get(SearchRequest, request_id)

            assert request is not None
            assert request.corpus_id == corpus_id
            assert request.question == question
            assert request.top_k == 10
            assert request.inference_ms == 123.5
            assert request.pipeline_metadata == metadata
            assert request.created_at.tzinfo is not None

            stored = session.scalars(
                select(SearchResult)
                .where(SearchResult.request_id == request_id)
                .order_by(SearchResult.rank)
            ).all()

            assert len(stored) == len(results)

            for actual, expected in zip(
                stored,
                results,
                strict=True,
            ):
                assert actual.corpus_id == corpus_id
                assert actual.rank == expected.rank
                assert actual.source_id == expected.paragraph.source_id
                assert actual.score == expected.score

    finally:
        with Session(history_engine) as session, session.begin():
            request = session.get(SearchRequest, request_id)

            if request is not None:
                session.delete(request)

    with Session(history_engine) as session:
        assert session.get(SearchRequest, request_id) is None

        remaining = session.scalars(
            select(SearchResult).where(SearchResult.request_id == request_id)
        ).all()

        assert not remaining


def test_save_search_history_rolls_back(
    history_engine: Engine,
    results: tuple[RetrievalResult, ...],
) -> None:
    question = f"Rollback test {uuid4()}"

    first, second = results

    invalid_paragraph = second.paragraph.model_copy(
        update={"source_id": f"missing-source-{uuid4()}"}
    )

    invalid_results = (
        first,
        replace(second, paragraph=invalid_paragraph),
    )

    with pytest.raises(IntegrityError):
        save_search_history(
            history_engine,
            corpus_id=frozen_corpus_id(),
            question=question,
            top_k=10,
            pipeline_metadata={"device": "cpu"},
            inference_ms=100.0,
            results=invalid_results,
        )

    with Session(history_engine) as session:
        request = session.scalar(
            select(SearchRequest).where(SearchRequest.question == question)
        )

        assert request is None
