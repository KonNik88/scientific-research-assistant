import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sra import dense, frozen_corpus, reranking
from sra.api import create_app
from sra.corpus import SourceParagraph, SourceSpan
from sra.pipeline import CANDIDATE_DEPTH
from sra.retrieval import InvalidQueryError, RetrievalResult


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
