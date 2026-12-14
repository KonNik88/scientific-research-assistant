import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import (
    IntegrityError,
    OperationalError,
    SQLAlchemyError,
)

from sra import dense, frozen_corpus, reranking
from sra.api import create_app
from sra.corpus import SourceParagraph, SourceSpan
from sra.db.users import UserIdentity
from sra.pipeline import CANDIDATE_DEPTH
from sra.retrieval import InvalidQueryError, RetrievalResult
from sra.security import create_access_token

TEST_SECRET = "test-secret-" + "a" * 64
TEST_USER = UserIdentity(id=uuid4(), username="researcher")


def _bearer(secret: str = TEST_SECRET) -> str:
    return f"Bearer {create_access_token(TEST_USER.id, secret)}"


def _expired_bearer() -> str:
    with patch("sra.security.datetime") as clock:
        clock.now.return_value = datetime.now(UTC) - timedelta(days=1)
        return _bearer()


@pytest.fixture
def factories(
    monkeypatch: pytest.MonkeyPatch, results: tuple[RetrievalResult, ...]
) -> tuple[Mock, Mock]:
    load_data = Mock()
    load_data.return_value.corpus = tuple(hit.paragraph for hit in results)
    build_pipeline = Mock()

    monkeypatch.setattr("sra.api.load_frozen_dense_corpus", load_data)
    monkeypatch.setattr("sra.api.RetrievalPipeline", build_pipeline)

    return load_data, build_pipeline


@pytest.fixture
def app(factories: tuple[Mock, Mock]) -> FastAPI:
    return create_app(data_dir=Path("test-data"), device="cpu")


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def results() -> tuple[RetrievalResult, ...]:
    hits = []

    for rank, source_id, text, score in (
        (1, "source_a", "Attention mechanism", 2.5),
        (2, "source_b", "Position encoding", -0.5),
    ):
        paragraph = SourceParagraph(
            source_id=source_id,
            paper_id="paper",
            source_sha256="a" * 64,
            main_tex="main.tex",
            section_index=0,
            section_title_latex="Introduction",
            assembled_start=0,
            assembled_end=len(text),
            source_spans=(
                SourceSpan(
                    source_file="main.tex",
                    start_offset=0,
                    end_offset=len(text),
                ),
            ),
            raw_latex=text,
        )

        hits.append(
            RetrievalResult(
                rank=rank,
                score=score,
                paragraph=paragraph,
            )
        )

    return tuple(hits)


@pytest.fixture(autouse=True)
def clear_database_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "SRA_DATABASE_URL",
        raising=False,
    )
    monkeypatch.setenv("SRA_JWT_SECRET", TEST_SECRET)


def test_lifespan(
    app: FastAPI,
    factories: tuple[Mock, Mock],
) -> None:
    load_data, build_pipeline = factories

    load_data.assert_not_called()
    build_pipeline.assert_not_called()

    with TestClient(app) as client:
        load_data.assert_called_once_with(Path("test-data"))
        build_pipeline.assert_called_once_with(
            load_data.return_value,
            device="cpu",
        )

        assert app.state.pipeline is build_pipeline.return_value
        assert not app.state.inference_lock.locked()

        for _ in range(3):
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {"status": "ok"}

        assert load_data.call_count == 1
        assert build_pipeline.call_count == 1

    assert not hasattr(app.state, "pipeline")
    assert not hasattr(app.state, "inference_lock")


@pytest.mark.parametrize(
    ("env", "data_dir", "device", "expected_dir", "expected_device"),
    [
        (
            {},
            None,
            None,
            Path("research/data"),
            "cuda",
        ),
        (
            {"SRA_DATA_DIR": "env-data", "SRA_DEVICE": "cpu"},
            None,
            None,
            Path("env-data"),
            "cpu",
        ),
        (
            {"SRA_DATA_DIR": "env-data", "SRA_DEVICE": "cuda"},
            Path("explicit-data"),
            "cpu",
            Path("explicit-data"),
            "cpu",
        ),
    ],
)
def test_configuration(
    monkeypatch: pytest.MonkeyPatch,
    factories: tuple[Mock, Mock],
    env: dict[str, str],
    data_dir: Path | None,
    device: str | None,
    expected_dir: Path,
    expected_device: str,
) -> None:
    load_data, build_pipeline = factories

    monkeypatch.delenv("SRA_DATA_DIR", raising=False)
    monkeypatch.delenv("SRA_DEVICE", raising=False)

    for name, value in env.items():
        monkeypatch.setenv(name, value)

    app = create_app(data_dir=data_dir, device=device)

    with TestClient(app):
        load_data.assert_called_once_with(expected_dir)
        build_pipeline.assert_called_once_with(
            load_data.return_value,
            device=expected_device,
        )


@pytest.mark.parametrize("failure_stage", ["corpus", "pipeline"])
def test_startup_failure(
    app: FastAPI,
    factories: tuple[Mock, Mock],
    failure_stage: str,
) -> None:
    load_data, build_pipeline = factories

    if failure_stage == "corpus":
        load_data.side_effect = RuntimeError("Startup failed")
    else:
        build_pipeline.side_effect = RuntimeError("Startup failed")

    with pytest.raises(RuntimeError, match="Startup failed"), TestClient(app):
        pytest.fail("Application must not start")

    assert not hasattr(app.state, "pipeline")
    assert not hasattr(app.state, "inference_lock")

    if failure_stage == "corpus":
        build_pipeline.assert_not_called()


def test_uninitialized_pipeline(app: FastAPI) -> None:
    client = TestClient(app)

    try:
        health_response = client.get("/health")
        retrieval_response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert client.get("/info").status_code == 503
        assert health_response.status_code == 503
        assert retrieval_response.status_code == 503

        assert health_response.json() == {
            "detail": "Retrieval pipeline is not initialized"
        }
        assert retrieval_response.json() == health_response.json()
    finally:
        client.close()


def test_retrieve(
    client: TestClient,
    factories: tuple[Mock, Mock],
    results: tuple[RetrievalResult, ...],
) -> None:
    load_data, build_pipeline = factories
    pipeline = build_pipeline.return_value
    pipeline.search.return_value = results

    question = "  What is attention?  "

    response = client.post(
        "/retrieve",
        json={"question": question, "top_k": 2},
    )

    assert response.status_code == 200
    assert "X-SRA-Request-ID" not in response.headers
    assert response.json() == {
        "results": [
            {
                "rank": 1,
                "score": 2.5,
                "paragraph": results[0].paragraph.model_dump(mode="json"),
            },
            {
                "rank": 2,
                "score": -0.5,
                "paragraph": results[1].paragraph.model_dump(mode="json"),
            },
        ]
    }

    pipeline.search.assert_called_once_with(question, top_k=2)

    response = client.post(
        "/retrieve",
        json={"question": "What is position encoding?"},
    )

    assert response.status_code == 200
    pipeline.search.assert_called_with(
        "What is position encoding?",
        top_k=10,
    )

    assert pipeline.search.call_count == 2
    assert load_data.call_count == 1
    assert build_pipeline.call_count == 1


def test_empty_results(
    client: TestClient,
    factories: tuple[Mock, Mock],
) -> None:
    _, build_pipeline = factories
    build_pipeline.return_value.search.return_value = ()

    response = client.post(
        "/retrieve",
        json={"question": "Attention"},
    )

    assert response.status_code == 200
    assert response.json() == {"results": []}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": " \t\n"},
        {"question": 123},
        {"question": None},
        {"question": "a" * 4097},
        {"question": "Attention", "top_k": 0},
        {"question": "Attention", "top_k": 11},
        {"question": "Attention", "top_k": "3"},
        {"question": "Attention", "top_k": 3.0},
        {"question": "Attention", "top_k": True},
        {"question": "Attention", "top_k": None},
        {"question": "Attention", "model_name": "other-model"},
    ],
)
def test_invalid_request(
    client: TestClient,
    factories: tuple[Mock, Mock],
    payload: dict[str, object],
) -> None:
    _, build_pipeline = factories

    response = client.post("/retrieve", json=payload)

    assert response.status_code == 422
    build_pipeline.return_value.search.assert_not_called()


def test_question_at_http_length_limit(
    client: TestClient,
    factories: tuple[Mock, Mock],
) -> None:
    _, build_pipeline = factories
    pipeline = build_pipeline.return_value
    pipeline.search.return_value = ()

    question = "a" * 4096

    response = client.post(
        "/retrieve",
        json={"question": question},
    )

    assert response.status_code == 200
    pipeline.search.assert_called_once_with(question, top_k=10)


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (
            InvalidQueryError("Question has no searchable tokens"),
            422,
        ),
        (
            InvalidQueryError("Query would be truncated"),
            422,
        ),
        (
            ValueError("Invalid CrossEncoder scores"),
            500,
        ),
    ],
)
def test_inference_error_and_recovery(
    app: FastAPI,
    factories: tuple[Mock, Mock],
    results: tuple[RetrievalResult, ...],
    error: Exception,
    expected_status: int,
) -> None:
    _, build_pipeline = factories
    pipeline = build_pipeline.return_value
    pipeline.search.side_effect = error
    pipeline.search.return_value = results

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert response.status_code == expected_status

        if expected_status == 422:
            assert response.json() == {"detail": str(error)}
        else:
            assert str(error) not in response.text

        assert not app.state.inference_lock.locked()

        pipeline.search.side_effect = None

        response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert response.status_code == 200
        assert len(response.json()["results"]) == len(results)
        assert not app.state.inference_lock.locked()


def test_concurrent_requests_are_serialized(
    app: FastAPI,
    factories: tuple[Mock, Mock],
    results: tuple[RetrievalResult, ...],
) -> None:
    _, build_pipeline = factories
    pipeline = build_pipeline.return_value

    active = 0
    peak_active = 0

    counter_lock = Lock()
    barrier = Barrier(2)

    def search(
        question: str,
        *,
        top_k: int,
    ) -> tuple[RetrievalResult, ...]:
        nonlocal active, peak_active

        assert question in {"First question", "Second question"}
        assert top_k == 1
        assert app.state.inference_lock.locked()

        with counter_lock:
            active += 1
            peak_active = max(peak_active, active)

        try:
            time.sleep(0.05)
            return results[:top_k]
        finally:
            with counter_lock:
                active -= 1

    pipeline.search.side_effect = search

    with TestClient(app) as client:

        def send_request(question: str) -> int:
            barrier.wait(timeout=5)

            response = client.post(
                "/retrieve",
                json={"question": question, "top_k": 1},
            )

            return response.status_code

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(send_request, "First question")
            second = executor.submit(send_request, "Second question")

            assert first.result(timeout=10) == 200
            assert second.result(timeout=10) == 200

        assert peak_active == 1
        assert active == 0
        assert pipeline.search.call_count == 2
        assert not app.state.inference_lock.locked()


def test_service_info(app: FastAPI, factories: tuple[Mock, Mock]) -> None:
    load_data, build_pipeline = factories
    with TestClient(app) as client:
        for _ in range(2):
            response = client.get("/info")
            assert response.status_code == 200
            assert response.json() == {
                "service_version": app.version,
                "device": "cpu",
                "corpus": {"papers": 1, "paragraphs": 2},
                "retrieval": {
                    "candidate_depth_per_retriever": CANDIDATE_DEPTH,
                    "dense_model": {
                        "name": dense.MODEL_NAME,
                        "revision": dense.MODEL_REVISION,
                    },
                    "reranker": {
                        "name": reranking.MODEL_NAME,
                        "revision": reranking.MODEL_REVISION,
                    },
                },
                "embeddings": {
                    "filename": frozen_corpus.EMBEDDINGS_FILE,
                    "sha256": frozen_corpus.EMBEDDINGS_SHA256,
                },
            }
    assert not hasattr(app.state, "info")
    load_data.assert_called_once()
    build_pipeline.assert_called_once()
    build_pipeline.return_value.search.assert_not_called()


def test_openapi_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()
    paths = schema["paths"]
    schemas = schema["components"]["schemas"]

    assert "get" in paths["/info"]
    assert "get" in paths["/health"]
    assert "post" in paths["/retrieve"]
    assert paths["/retrieve"]["post"]["security"] == [{"HTTPBearer": []}]
    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert "401" in paths["/retrieve"]["post"]["responses"]

    request_schema = paths["/retrieve"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]

    response_schema = paths["/retrieve"]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]

    assert request_schema["$ref"] == ("#/components/schemas/RetrievalRequest")
    assert response_schema["$ref"] == ("#/components/schemas/RetrievalResponse")

    request_properties = schemas["RetrievalRequest"]["properties"]

    assert request_properties["question"]["maxLength"] == 4096
    assert request_properties["top_k"]["minimum"] == 1
    assert request_properties["top_k"]["maximum"] == 10
    assert request_properties["top_k"]["default"] == 10

    assert schemas["RetrievalRequest"]["additionalProperties"] is False
    assert "SourceParagraph" in schemas
    assert "SourceSpan" in schemas

    assert client.get("/docs").status_code == 200


@pytest.fixture
def active_user_mock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    lookup = Mock(return_value=TEST_USER)
    monkeypatch.setattr("sra.auth_api.get_active_user", lookup)
    return lookup


@pytest.fixture
def history_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Mock, Mock, Mock]:
    engine_factory = Mock()
    database_check = Mock()
    save_history = Mock(return_value=uuid4())

    monkeypatch.setattr(
        "sra.api.create_db_engine",
        engine_factory,
    )

    monkeypatch.setattr(
        "sra.api.check_history_database",
        database_check,
    )

    monkeypatch.setattr(
        "sra.api.save_search_history",
        save_history,
    )

    return engine_factory, database_check, save_history


@pytest.fixture
def database_client(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    history_mocks: tuple[Mock, Mock, Mock],
) -> Iterator[TestClient]:
    monkeypatch.setenv("SRA_DATABASE_URL", "postgresql+psycopg://localhost/sra")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    "authorization",
    [None, "Basic invalid", "Bearer invalid", _bearer("b" * 64), _expired_bearer()],
    ids=["missing", "basic", "malformed", "wrong_secret", "expired"],
)
def test_retrieve_rejects_invalid_credentials_before_search(
    database_client: TestClient,
    factories: tuple[Mock, Mock],
    history_mocks: tuple[Mock, Mock, Mock],
    active_user_mock: Mock,
    authorization: str | None,
) -> None:
    headers = {"Authorization": authorization} if authorization else {}
    response = database_client.post(
        "/retrieve", json={"question": "Attention"}, headers=headers
    )
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert "X-SRA-Request-ID" not in response.headers
    active_user_mock.assert_not_called()
    factories[1].return_value.search.assert_not_called()
    history_mocks[2].assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, 401),
        (OperationalError(None, None, RuntimeError("private details")), 503),
        (SQLAlchemyError("private details"), 500),
    ],
    ids=["missing_or_inactive", "database_unavailable", "query_error"],
)
def test_retrieve_requires_active_user_before_search(
    database_client: TestClient,
    factories: tuple[Mock, Mock],
    history_mocks: tuple[Mock, Mock, Mock],
    active_user_mock: Mock,
    error: SQLAlchemyError | None,
    status: int,
) -> None:
    active_user_mock.return_value = None
    active_user_mock.side_effect = error
    response = database_client.post(
        "/retrieve",
        json={"question": "Attention"},
        headers={"Authorization": _bearer()},
    )
    assert response.status_code == status
    assert "private details" not in response.text
    assert "X-SRA-Request-ID" not in response.headers
    active_user_mock.assert_called_once_with(
        history_mocks[0].return_value, TEST_USER.id
    )
    factories[1].return_value.search.assert_not_called()
    history_mocks[2].assert_not_called()


@pytest.mark.parametrize(
    "explicit_url",
    [False, True],
    ids=["environment_url", "explicit_url"],
)
def test_retrieve_persists_history(
    monkeypatch: pytest.MonkeyPatch,
    active_user_mock: Mock,
    factories: tuple[Mock, Mock],
    history_mocks: tuple[Mock, Mock, Mock],
    results: tuple[RetrievalResult, ...],
    explicit_url: bool,
) -> None:
    engine_factory, database_check, save_history = history_mocks
    _, build_pipeline = factories

    database_url = "postgresql+psycopg://sra@localhost/sra"

    monkeypatch.setenv(
        "SRA_DATABASE_URL",
        ("postgresql+psycopg://sra@localhost/other" if explicit_url else database_url),
    )

    build_pipeline.return_value.search.return_value = results

    app = create_app(
        data_dir=Path("test-data"),
        device="cpu",
        database_url=database_url if explicit_url else None,
    )

    engine_factory.assert_not_called()

    def check_lock(*args: object, **kwargs: object) -> object:
        assert not app.state.inference_lock.locked()
        return save_history.return_value

    save_history.side_effect = check_lock

    with TestClient(app) as client:
        engine_factory.assert_called_once_with(database_url)

        database_check.assert_called_once_with(
            engine_factory.return_value,
            frozen_corpus.frozen_corpus_id(),
        )

        response = client.post(
            "/retrieve",
            json={
                "question": "What is attention?",
                "top_k": 2,
            },
            headers={"Authorization": _bearer()},
        )

        assert response.status_code == 200

        assert response.headers["X-SRA-Request-ID"] == str(save_history.return_value)

        assert len(response.json()["results"]) == 2

        save_history.assert_called_once()
        active_user_mock.assert_called_once_with(
            engine_factory.return_value, TEST_USER.id
        )

        args = save_history.call_args.args
        kwargs = save_history.call_args.kwargs

        assert args == (engine_factory.return_value,)
        assert kwargs["user_id"] == TEST_USER.id
        assert kwargs["question"] == "What is attention?"
        assert kwargs["top_k"] == 2
        assert kwargs["results"] == results
        assert kwargs["inference_ms"] >= 0
        assert kwargs["pipeline_metadata"] == app.state.info
        assert kwargs["corpus_id"] == frozen_corpus.frozen_corpus_id()

        engine_factory.return_value.dispose.assert_not_called()

    engine_factory.return_value.dispose.assert_called_once()

    assert not hasattr(app.state, "db_engine")
    assert not hasattr(app.state, "corpus_id")


def test_invalid_queries_are_not_persisted(
    factories: tuple[Mock, Mock],
    active_user_mock: Mock,
    history_mocks: tuple[Mock, Mock, Mock],
) -> None:
    _, _, save_history = history_mocks
    _, build_pipeline = factories

    app = create_app(
        data_dir=Path("test-data"),
        device="cpu",
        database_url="postgresql+psycopg://sra@localhost/sra",
    )

    build_pipeline.return_value.search.side_effect = InvalidQueryError("Invalid query")

    with TestClient(app) as client:
        client.headers["Authorization"] = _bearer()
        injected = client.post(
            "/retrieve", json={"question": "Attention", "user_id": str(uuid4())}
        )
        assert injected.status_code == 422
        response = client.post(
            "/retrieve",
            json={"question": ""},
        )

        assert response.status_code == 422

        build_pipeline.return_value.search.assert_not_called()

        response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert response.status_code == 422

        save_history.assert_not_called()


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (
            OperationalError(
                None,
                None,
                RuntimeError("internal database details"),
            ),
            503,
        ),
        (
            IntegrityError(
                None,
                None,
                RuntimeError("internal database details"),
            ),
            500,
        ),
    ],
    ids=["database_unavailable", "integrity_error"],
)
def test_history_failure_and_recovery(
    factories: tuple[Mock, Mock],
    active_user_mock: Mock,
    history_mocks: tuple[Mock, Mock, Mock],
    results: tuple[RetrievalResult, ...],
    error: SQLAlchemyError,
    expected_status: int,
) -> None:
    _, _, save_history = history_mocks
    _, build_pipeline = factories

    build_pipeline.return_value.search.return_value = results

    app = create_app(
        data_dir=Path("test-data"),
        device="cpu",
        database_url="postgresql+psycopg://sra@localhost/sra",
    )

    save_history.side_effect = error

    with TestClient(app) as client:
        client.headers["Authorization"] = _bearer()
        response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert response.status_code == expected_status

        assert "internal database details" not in response.text
        assert "X-SRA-Request-ID" not in response.headers
        assert not app.state.inference_lock.locked()

        save_history.side_effect = None

        response = client.post(
            "/retrieve",
            json={"question": "Attention"},
        )

        assert response.status_code == 200
        assert len(response.json()["results"]) == len(results)
        assert "X-SRA-Request-ID" in response.headers
        assert save_history.call_count == 2


def test_history_startup_failure(
    factories: tuple[Mock, Mock],
    history_mocks: tuple[Mock, Mock, Mock],
) -> None:
    engine_factory, database_check, _ = history_mocks
    load_data, build_pipeline = factories

    database_check.side_effect = RuntimeError(
        "Required corpus snapshot is not imported"
    )

    app = create_app(
        data_dir=Path("test-data"),
        device="cpu",
        database_url="postgresql+psycopg://sra@localhost/sra",
    )

    with (
        pytest.raises(
            RuntimeError,
            match="Required corpus snapshot",
        ),
        TestClient(app),
    ):
        pytest.fail("Application must not start")

    load_data.assert_not_called()
    build_pipeline.assert_not_called()

    engine_factory.return_value.dispose.assert_called_once()

    assert not hasattr(app.state, "pipeline")
    assert not hasattr(app.state, "db_engine")


@pytest.mark.parametrize(
    "path",
    [
        "/papers",
        "/papers/missing-paper",
        "/paragraphs/missing-paragraph",
    ],
    ids=[
        "papers",
        "paper_detail",
        "paragraph_detail",
    ],
)
def test_corpus_endpoints_without_database(
    client: TestClient,
    path: str,
) -> None:
    response = client.get(path)

    assert response.status_code == 503

    assert response.json() == {"detail": "Corpus database is unavailable"}


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (
            OperationalError(
                None,
                None,
                RuntimeError("internal database details"),
            ),
            503,
        ),
        (
            IntegrityError(
                None,
                None,
                RuntimeError("internal database details"),
            ),
            500,
        ),
    ],
    ids=["unavailable", "internal_error"],
)
def test_corpus_database_errors(
    monkeypatch: pytest.MonkeyPatch,
    factories: tuple[Mock, Mock],
    history_mocks: tuple[Mock, Mock, Mock],
    error: SQLAlchemyError,
    expected_status: int,
) -> None:
    monkeypatch.setattr(
        "sra.corpus_api.list_papers",
        Mock(side_effect=error),
    )

    app = create_app(
        data_dir=Path("test-data"),
        device="cpu",
        database_url="postgresql+psycopg://sra@localhost/sra",
    )

    with TestClient(app) as client:
        response = client.get("/papers")

        assert response.status_code == expected_status

        assert "internal database details" not in response.text


def test_corpus_reads_from_postgresql(
    factories: tuple[Mock, Mock],
) -> None:
    database_url = os.environ.get("SRA_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("SRA_TEST_DATABASE_URL is not configured")

    corpus = frozen_corpus.load_frozen_corpus(Path("research/data"))

    load_data, build_pipeline = factories
    load_data.return_value.corpus = corpus

    corpus_id = frozen_corpus.frozen_corpus_id()

    expected_paper_ids = sorted({paragraph.paper_id for paragraph in corpus})

    app = create_app(
        data_dir=Path("research/data"),
        device="cpu",
        database_url=database_url,
    )

    with TestClient(app) as client:
        response = client.get("/papers")

        assert response.status_code == 200

        papers = response.json()

        assert len(papers) == 22

        assert [paper["paper_id"] for paper in papers] == expected_paper_ids

        assert all(paper["corpus_id"] == corpus_id for paper in papers)

        assert sum(paper["paragraph_count"] for paper in papers) == len(corpus)

        first_page = client.get(
            "/papers",
            params={"limit": 2, "offset": 0},
        )

        second_page = client.get(
            "/papers",
            params={"limit": 2, "offset": 2},
        )

        assert first_page.status_code == 200
        assert second_page.status_code == 200

        assert first_page.json() == papers[:2]
        assert second_page.json() == papers[2:4]

        empty_page = client.get(
            "/papers",
            params={"limit": 2, "offset": 1000},
        )

        assert empty_page.status_code == 200
        assert empty_page.json() == []

        target = corpus[0]

        expected_paragraphs = [
            paragraph for paragraph in corpus if paragraph.paper_id == target.paper_id
        ]

        response = client.get(f"/papers/{target.paper_id}")

        assert response.status_code == 200

        paper = response.json()

        assert paper["corpus_id"] == corpus_id
        assert paper["paper_id"] == target.paper_id

        assert paper["source_sha256"] == target.source_sha256
        assert paper["main_tex"] == target.main_tex

        assert paper["paragraph_count"] == len(expected_paragraphs)

        assert [item["source_id"] for item in paper["paragraphs"]] == [
            paragraph.source_id for paragraph in expected_paragraphs
        ]

        for target in (corpus[0], corpus[-1]):
            response = client.get(f"/paragraphs/{target.source_id}")

            assert response.status_code == 200

            assert response.json() == target.model_dump(mode="json")

        assert client.get("/papers/missing-paper").status_code == 404

        assert client.get("/paragraphs/missing-paragraph").status_code == 404

        assert client.get("/papers?limit=0").status_code == 422

        assert client.get("/papers?limit=101").status_code == 422

        assert client.get("/papers?offset=-1").status_code == 422

    build_pipeline.return_value.search.assert_not_called()
