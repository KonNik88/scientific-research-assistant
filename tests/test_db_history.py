import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sra.api import create_app
from sra.db.history import (
    _validate_history,
    delete_search_history,
    get_search_history,
    list_search_history,
    save_search_history,
)
from sra.db.models import (
    CorpusSnapshot,
    Paper,
    Paragraph,
    SearchRequest,
    SearchResult,
    User,
)
from sra.db.session import create_db_engine
from sra.db.stats import get_system_stats
from sra.db.users import UserIdentity, create_user
from sra.frozen_corpus import frozen_corpus_id, load_frozen_corpus
from sra.history_api import router as history_router
from sra.retrieval import RetrievalResult
from sra.security import create_access_token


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


@pytest.fixture
def account(history_engine: Engine) -> Iterator[tuple[UserIdentity, str]]:
    password = uuid4().hex
    user = create_user(
        history_engine, username=f"history_{uuid4().hex}", password=password
    )
    try:
        yield user, password
    finally:
        with Session(history_engine) as session, session.begin():
            session.execute(
                delete(SearchRequest).where(SearchRequest.user_id == user.id)
            )
            session.execute(delete(User).where(User.id == user.id))


def test_save_search_history(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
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
        user_id=account[0].id,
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
            assert request.user_id == account[0].id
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


@pytest.mark.parametrize("missing", ["paragraph", "user"])
def test_save_search_history_rolls_back(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
    missing: str,
) -> None:
    question = f"Rollback test {uuid4()}"

    user_id = account[0].id
    if missing == "paragraph":
        first, second = results
        invalid_paragraph = second.paragraph.model_copy(
            update={"source_id": f"missing-source-{uuid4()}"}
        )
        results = (first, replace(second, paragraph=invalid_paragraph))
    else:
        user_id = uuid4()

    with pytest.raises(IntegrityError):
        save_search_history(
            history_engine,
            user_id=user_id,
            corpus_id=frozen_corpus_id(),
            question=question,
            top_k=10,
            pipeline_metadata={"device": "cpu"},
            inference_ms=100.0,
            results=results,
        )

    with Session(history_engine) as session:
        request = session.scalar(
            select(SearchRequest).where(SearchRequest.question == question)
        )

        assert request is None


def test_save_search_history_rejects_null_owner() -> None:
    with pytest.raises(ValueError, match="user UUID"):
        save_search_history(
            Mock(spec=Engine),
            user_id=cast(UUID, None),
            corpus_id=frozen_corpus_id(),
            question="Attention",
            top_k=1,
            pipeline_metadata={},
            inference_ms=1.0,
            results=(),
        )


def test_authenticated_retrieve_records_owner_and_ranked_results(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, password = account
    pipeline = Mock()
    pipeline.search.return_value = results
    monkeypatch.setattr("sra.api.RetrievalPipeline", Mock(return_value=pipeline))
    app = create_app(
        database_url=os.environ["SRA_TEST_DATABASE_URL"],
        jwt_secret=uuid4().hex,
        device="cpu",
    )
    question = f"Owner test {uuid4()}"
    with TestClient(app) as client:
        login = client.post(
            "/auth/login", json={"username": user.username, "password": password}
        )
        assert login.status_code == 200
        client.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        me = client.get("/auth/me")
        assert me.status_code == 200
        assert me.json()["id"] == str(user.id)

        response = client.post("/retrieve", json={"question": question, "top_k": 2})
        assert response.status_code == 200
        request_id = UUID(response.headers["X-SRA-Request-ID"])
        hits = response.json()["results"]
        assert len(hits) == len(results)

        history = client.get("/history")
        assert history.status_code == 200
        assert history.headers["Cache-Control"] == "no-store"
        assert [row["id"] for row in history.json()] == [str(request_id)]

        detail = client.get(f"/history/{request_id}")
        assert detail.status_code == 200
        assert detail.headers["Cache-Control"] == "no-store"
        assert detail.json()["id"] == str(request_id)
        assert detail.json()["question"] == question
        assert detail.json()["results"] == hits
        assert detail.json()["pipeline_metadata"]["device"] == "cpu"
        pipeline.search.assert_called_once()

    with Session(history_engine) as session:
        request = session.get(SearchRequest, request_id)
        assert request is not None
        assert request.user_id == user.id
        assert request.question == question
        rows = session.execute(
            select(SearchResult.rank, SearchResult.source_id, SearchResult.score)
            .where(SearchResult.request_id == request_id)
            .order_by(SearchResult.rank)
        ).all()
        assert rows == [
            (hit["rank"], hit["paragraph"]["source_id"], hit["score"]) for hit in hits
        ]


def test_read_search_history(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
) -> None:
    owner = account[0]
    other = create_user(
        history_engine, username=f"history_{uuid4().hex}", password=uuid4().hex
    )
    legacy_id = uuid4()
    corpus_id = frozen_corpus_id()

    def save(user_id: UUID, hits: tuple[RetrievalResult, ...]) -> UUID:
        return save_search_history(
            history_engine,
            user_id=user_id,
            corpus_id=corpus_id,
            question="History read test",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=12.5,
            results=hits,
        )

    try:
        first_id = save(owner.id, results)
        second_id = save(owner.id, results)
        empty_id = save(owner.id, ())
        other_id = save(other.id, results)
        created_at = datetime.now(UTC)

        with Session(history_engine) as session, session.begin():
            session.execute(
                update(SearchRequest)
                .where(SearchRequest.id.in_([first_id, second_id]))
                .values(created_at=created_at)
            )
            session.execute(
                update(SearchRequest)
                .where(SearchRequest.id == empty_id)
                .values(created_at=created_at - timedelta(seconds=1))
            )
            session.add(
                SearchRequest(
                    id=legacy_id,
                    user_id=None,
                    corpus_id=corpus_id,
                    question="Legacy test",
                    top_k=1,
                    pipeline_metadata={},
                    inference_ms=1.0,
                )
            )

        expected_ids = sorted([first_id, second_id], reverse=True) + [empty_id]
        rows = list_search_history(history_engine, user_id=owner.id)
        assert [row.id for row in rows] == expected_ids

        page = list_search_history(history_engine, user_id=owner.id, limit=1, offset=1)
        assert [row.id for row in page] == expected_ids[1:2]
        assert list_search_history(history_engine, user_id=owner.id, offset=3) == []

        other_rows = list_search_history(history_engine, user_id=other.id)
        assert [row.id for row in other_rows] == [other_id]

        detail = get_search_history(
            history_engine, user_id=owner.id, request_id=first_id
        )
        assert detail is not None
        assert detail.question == "History read test"
        assert detail.corpus_id == corpus_id
        assert detail.top_k == 2
        assert detail.inference_ms == 12.5
        assert detail.created_at == created_at
        assert detail.pipeline_metadata == {"device": "cpu"}
        assert detail.results == list(results)

        empty = get_search_history(
            history_engine, user_id=owner.id, request_id=empty_id
        )
        assert empty is not None
        assert empty.results == []

        for request_id in (other_id, legacy_id, uuid4()):
            assert (
                get_search_history(
                    history_engine, user_id=owner.id, request_id=request_id
                )
                is None
            )

        app = FastAPI()
        app.state.db_engine = history_engine
        app.state.jwt_secret = uuid4().hex
        app.include_router(history_router)

        with TestClient(app) as client:
            owner_token = create_access_token(owner.id, app.state.jwt_secret)
            client.headers["Authorization"] = f"Bearer {owner_token}"
            response = client.get("/history")
            assert response.status_code == 200
            assert [row["id"] for row in response.json()] == [
                str(request_id) for request_id in expected_ids
            ]
            for request_id in (other_id, legacy_id, uuid4()):
                response = client.get(f"/history/{request_id}")
                assert response.status_code == 404
                assert response.json() == {"detail": "Search not found"}

            other_token = create_access_token(other.id, app.state.jwt_secret)
            client.headers["Authorization"] = f"Bearer {other_token}"
            response = client.get("/history")
            assert response.status_code == 200
            assert [row["id"] for row in response.json()] == [str(other_id)]
            assert client.get(f"/history/{first_id}").status_code == 404
            assert client.get(f"/history/{other_id}").status_code == 200
            client.headers["Authorization"] = f"Bearer {owner_token}"
            response = client.delete("/history")
            assert response.status_code == 200
            assert response.json() == {"deleted_requests": 3}

            response = client.get("/history")
            assert response.status_code == 200
            assert response.json() == []
            assert client.get(f"/history/{first_id}").status_code == 404

            response = client.delete("/history")
            assert response.status_code == 200
            assert response.json() == {"deleted_requests": 0}

            client.headers["Authorization"] = f"Bearer {other_token}"
            response = client.get(f"/history/{other_id}")
            assert response.status_code == 200
            assert response.json()["id"] == str(other_id)

    finally:
        with Session(history_engine) as session, session.begin():
            session.execute(
                delete(SearchRequest).where(
                    (SearchRequest.user_id == other.id)
                    | (SearchRequest.id == legacy_id)
                )
            )
            session.execute(delete(User).where(User.id == other.id))


def test_read_search_history_rejects_null_owner() -> None:
    engine = Mock(spec=Engine)
    with pytest.raises(ValueError, match="user UUID"):
        list_search_history(engine, user_id=cast(UUID, None))
    with pytest.raises(ValueError, match="user UUID"):
        get_search_history(engine, user_id=cast(UUID, None), request_id=uuid4())


def test_delete_search_history(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
) -> None:
    owner = account[0]
    other = create_user(
        history_engine,
        username=f"history_{uuid4().hex}",
        password=uuid4().hex,
    )
    legacy_id = uuid4()
    corpus_id = frozen_corpus_id()

    def save(
        user_id: UUID,
        hits: tuple[RetrievalResult, ...],
    ) -> UUID:
        return save_search_history(
            history_engine,
            user_id=user_id,
            corpus_id=corpus_id,
            question="History deletion test",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=12.5,
            results=hits,
        )

    try:
        owned_ids = [
            save(owner.id, results),
            save(owner.id, ()),
        ]
        other_id = save(other.id, results)

        with Session(history_engine) as session, session.begin():
            session.add(
                SearchRequest(
                    id=legacy_id,
                    user_id=None,
                    corpus_id=corpus_id,
                    question="Legacy deletion test",
                    top_k=1,
                    pipeline_metadata={},
                    inference_ms=1.0,
                )
            )
            session.flush()
            session.add(
                SearchResult(
                    request_id=legacy_id,
                    corpus_id=corpus_id,
                    rank=1,
                    source_id=results[0].paragraph.source_id,
                    score=results[0].score,
                )
            )

        with Session(history_engine) as session:
            corpus_counts = [
                session.execute(select(func.count()).select_from(model)).scalar_one()
                for model in (CorpusSnapshot, Paper, Paragraph)
            ]

        other_before = get_search_history(
            history_engine,
            user_id=other.id,
            request_id=other_id,
        )
        assert other_before is not None

        assert delete_search_history(history_engine, user_id=owner.id) == 2

        assert list_search_history(history_engine, user_id=owner.id) == []

        assert delete_search_history(history_engine, user_id=owner.id) == 0

        assert (
            get_search_history(
                history_engine,
                user_id=other.id,
                request_id=other_id,
            )
            == other_before
        )

        with Session(history_engine) as session:
            for request_id in owned_ids:
                assert session.get(SearchRequest, request_id) is None

            remaining = session.scalars(
                select(SearchResult).where(SearchResult.request_id.in_(owned_ids))
            ).all()

            assert not remaining

            legacy = session.get(SearchRequest, legacy_id)

            assert legacy is not None
            assert legacy.user_id is None
            assert session.get(SearchResult, (legacy_id, 1)) is not None

            assert session.get(User, owner.id) is not None
            assert session.get(User, other.id) is not None

            assert [
                session.execute(select(func.count()).select_from(model)).scalar_one()
                for model in (CorpusSnapshot, Paper, Paragraph)
            ] == corpus_counts

    finally:
        with Session(history_engine) as session, session.begin():
            session.execute(
                delete(SearchRequest).where(
                    (SearchRequest.user_id == other.id)
                    | (SearchRequest.id == legacy_id)
                )
            )
            session.execute(delete(User).where(User.id == other.id))


def test_delete_search_history_rejects_null_owner() -> None:
    with pytest.raises(ValueError, match="user UUID"):
        delete_search_history(
            Mock(spec=Engine),
            user_id=cast(UUID, None),
        )


def test_global_system_stats(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
) -> None:
    owner = account[0]
    before = get_system_stats(history_engine)

    other = create_user(
        history_engine,
        username=f"stats_{uuid4().hex}",
        password=uuid4().hex,
    )

    try:
        save_search_history(
            history_engine,
            user_id=owner.id,
            corpus_id=frozen_corpus_id(),
            question="Statistics test with results",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=100.0,
            results=results,
        )

        save_search_history(
            history_engine,
            user_id=other.id,
            corpus_id=frozen_corpus_id(),
            question="Statistics test without results",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=200.0,
            results=(),
        )

        after = get_system_stats(history_engine)

        assert after.registered_users == before.registered_users + 1
        assert after.saved_requests == before.saved_requests + 2
        assert after.saved_results == before.saved_results + len(results)

        previous_total_ms = (before.mean_inference_ms or 0.0) * before.saved_requests

        expected_mean = (previous_total_ms + 100.0 + 200.0) / (
            before.saved_requests + 2
        )

        assert after.mean_inference_ms == pytest.approx(expected_mean)

        assert (
            delete_search_history(
                history_engine,
                user_id=owner.id,
            )
            == 1
        )

        remaining = get_system_stats(history_engine)

        assert remaining.registered_users == before.registered_users + 1
        assert remaining.saved_requests == before.saved_requests + 1
        assert remaining.saved_results == before.saved_results

        expected_remaining_mean = (previous_total_ms + 200.0) / (
            before.saved_requests + 1
        )

        assert remaining.mean_inference_ms == pytest.approx(expected_remaining_mean)

    finally:
        with Session(history_engine) as session, session.begin():
            session.execute(
                delete(SearchRequest).where(SearchRequest.user_id == other.id)
            )
            session.execute(delete(User).where(User.id == other.id))


def test_admin_stats_and_history_isolation(
    history_engine: Engine,
    account: tuple[UserIdentity, str],
    results: tuple[RetrievalResult, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, owner_password = account
    admin_password = uuid4().hex

    admin = create_user(
        history_engine,
        username=f"admin_{uuid4().hex}",
        password=admin_password,
        role="admin",
    )

    try:
        owner_request_id = save_search_history(
            history_engine,
            user_id=owner.id,
            corpus_id=frozen_corpus_id(),
            question="Private research question",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=100.0,
            results=results,
        )

        admin_request_id = save_search_history(
            history_engine,
            user_id=admin.id,
            corpus_id=frozen_corpus_id(),
            question="Administrator research question",
            top_k=2,
            pipeline_metadata={"device": "cpu"},
            inference_ms=200.0,
            results=results,
        )

        monkeypatch.setattr(
            "sra.api.RetrievalPipeline",
            Mock(return_value=Mock()),
        )

        app = create_app(
            database_url=os.environ["SRA_TEST_DATABASE_URL"],
            jwt_secret=uuid4().hex,
            device="cpu",
        )

        with TestClient(app) as client:
            response = client.get("/stats")
            assert response.status_code == 401

            owner_login = client.post(
                "/auth/login",
                json={
                    "username": owner.username,
                    "password": owner_password,
                },
            )

            assert owner_login.status_code == 200

            owner_headers = {
                "Authorization": (f"Bearer {owner_login.json()['access_token']}"),
            }

            response = client.get(
                "/stats",
                headers=owner_headers,
            )

            assert response.status_code == 403

            admin_login = client.post(
                "/auth/login",
                json={
                    "username": admin.username,
                    "password": admin_password,
                },
            )

            assert admin_login.status_code == 200

            admin_headers = {
                "Authorization": (f"Bearer {admin_login.json()['access_token']}"),
            }

            response = client.get(
                "/auth/me",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert response.json()["role"] == "admin"

            before = get_system_stats(history_engine)

            response = client.get(
                "/stats",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert response.json() == before.model_dump(mode="json")
            assert response.headers["Cache-Control"] == "no-store"

            response = client.get(
                "/history",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert [row["id"] for row in response.json()] == [str(admin_request_id)]

            response = client.get(
                f"/history/{owner_request_id}",
                headers=admin_headers,
            )

            assert response.status_code == 404

            response = client.delete(
                "/history",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert response.json() == {"deleted_requests": 1}

            response = client.get(
                f"/history/{owner_request_id}",
                headers=owner_headers,
            )

            assert response.status_code == 200

            response = client.get(
                "/stats",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert response.json()["saved_requests"] == before.saved_requests - 1
            assert response.json()["saved_results"] == before.saved_results - len(
                results
            )

            with (
                Session(history_engine) as session,
                session.begin(),
            ):
                stored_admin = session.get(User, admin.id)

                assert stored_admin is not None
                stored_admin.role = "user"

            response = client.get(
                "/auth/me",
                headers=admin_headers,
            )

            assert response.status_code == 200
            assert response.json()["role"] == "user"

            response = client.get(
                "/stats",
                headers=admin_headers,
            )

            assert response.status_code == 403

    finally:
        with Session(history_engine) as session, session.begin():
            session.execute(
                delete(SearchRequest).where(SearchRequest.user_id == admin.id)
            )
            session.execute(delete(User).where(User.id == admin.id))
