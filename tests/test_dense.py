import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from sra.dense import (
    EMBEDDING_DIM,
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    QUERY_PREFIX,
    DenseCorpus,
    DenseRetriever,
    load_dense_corpus,
)
from sra.frozen_corpus import load_frozen_dense_corpus
from sra.retrieval import InvalidQueryError


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source_files(tmp_path: Path) -> tuple[tuple[Path, str], ...]:
    files = []
    for source_id in ("source_b", "source_a"):
        path = tmp_path / f"{source_id}.jsonl"
        record = {
            "source_id": source_id,
            "paper_id": "paper",
            "source_sha256": "a" * 64,
            "main_tex": "main.tex",
            "section_index": 0,
            "section_title_latex": "Introduction",
            "assembled_start": 0,
            "assembled_end": 14,
            "source_spans": [
                {
                    "source_file": "main.tex",
                    "start_offset": 0,
                    "end_offset": 14,
                }
            ],
            "raw_latex": "Neural network",
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8", newline="\n")
        files.append((path, sha256(path)))
    return tuple(files)


@pytest.fixture
def arrays() -> dict[str, Any]:
    return {
        "source_ids": np.asarray(["source_b", "source_a"]),
        "document_embeddings": np.eye(2, EMBEDDING_DIM, dtype=np.float32),
        "model_name": np.asarray(MODEL_NAME),
        "model_revision": np.asarray(MODEL_REVISION),
        "query_prefix": np.asarray(QUERY_PREFIX),
        "max_seq_length": np.asarray(MAX_LENGTH),
    }


def test_load_dense_corpus(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
) -> None:
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)

    data = load_dense_corpus(source_files, path, sha256(path))

    assert [p.source_id for p in data.corpus] == ["source_b", "source_a"]
    assert data.corpus[0].raw_latex == "Neural network"
    np.testing.assert_array_equal(
        data.document_embeddings, arrays["document_embeddings"]
    )
    assert not data.document_embeddings.flags.writeable


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_name", np.asarray("wrong"), "metadata: model_name"),
        ("model_revision", np.asarray("wrong"), "metadata: model_revision"),
        ("query_prefix", np.asarray(QUERY_PREFIX.rstrip()), "metadata: query_prefix"),
        ("max_seq_length", np.asarray(256), "metadata: max_seq_length"),
        ("max_seq_length", np.asarray(512.0), "metadata: max_seq_length"),
        ("model_name", np.asarray([MODEL_NAME]), "metadata: model_name"),
        ("source_ids", np.asarray(["source_a", "source_b"]), "source IDs"),
        ("source_ids", np.asarray(["source_b", "unknown"]), "source IDs"),
        ("source_ids", np.asarray([b"source_b", b"source_a"]), "source IDs"),
        ("document_embeddings", np.eye(1, EMBEDDING_DIM), "shape"),
        ("document_embeddings", np.eye(2, 384), "shape"),
        ("document_embeddings", np.eye(2, EMBEDDING_DIM), "dtype float32"),
        (
            "document_embeddings",
            np.full((2, EMBEDDING_DIM), np.nan, dtype=np.float32),
            "Non-finite",
        ),
        (
            "document_embeddings",
            np.full((2, EMBEDDING_DIM), np.inf, dtype=np.float32),
            "Non-finite",
        ),
        (
            "document_embeddings",
            np.zeros((2, EMBEDDING_DIM), dtype=np.float32),
            "unit L2 norms",
        ),
        (
            "document_embeddings",
            np.eye(2, EMBEDDING_DIM, dtype=np.float32) * 2,
            "unit L2 norms",
        ),
    ],
)
def test_invalid_cache(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
    field: str,
    value: object,
    message: str,
) -> None:
    arrays[field] = value
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match=message):
        load_dense_corpus(source_files, path, sha256(path))


def test_missing_npz_key(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
) -> None:
    del arrays["document_embeddings"]
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="Missing NPZ keys"):
        load_dense_corpus(source_files, path, sha256(path))


def test_changed_source_text_is_rejected(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
) -> None:
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)
    source_path, _ = source_files[0]
    text = source_path.read_text(encoding="utf-8")
    source_path.write_text(
        text.replace("Neural network", "Linear network"),
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dense_corpus(source_files, path, sha256(path))


def test_wrong_cache_hash_is_rejected(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
) -> None:
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dense_corpus(source_files, path, "0" * 64)


def test_frozen_dense_corpus() -> None:
    root = Path(__file__).resolve().parents[1]
    data = load_frozen_dense_corpus(root / "research" / "data")

    assert len(data.corpus) == 1403
    assert data.document_embeddings.shape == (1403, 1024)
    assert data.document_embeddings.dtype == np.float32
    assert not data.document_embeddings.flags.writeable


@pytest.fixture
def dense_data(
    tmp_path: Path,
    source_files: tuple[tuple[Path, str], ...],
    arrays: dict[str, Any],
) -> DenseCorpus:
    path = tmp_path / "embeddings.npz"
    np.savez(path, **arrays)
    return load_dense_corpus(source_files, path, sha256(path))


class FakeSentenceTransformer:
    def __init__(self) -> None:
        self.max_seq_length = 0
        self.dimension = EMBEDDING_DIM
        self.token_count = 10
        self.query_embedding = np.eye(1, EMBEDDING_DIM, dtype=np.float32)
        self.tokenizer_calls: list[list[str]] = []
        self.encode_calls: list[list[str]] = []
        self.init_calls = 0

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def tokenizer(
        self, texts: list[str], **kwargs: object
    ) -> dict[str, list[list[int]]]:
        assert kwargs == {"add_special_tokens": True, "truncation": False}
        self.tokenizer_calls.append(texts)
        return {"input_ids": [[0] * self.token_count]}

    def encode(self, texts: list[str], **kwargs: object) -> NDArray[np.float32]:
        assert kwargs == {
            "batch_size": 4,
            "device": "cpu",
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
            "prompt": "",
        }
        self.encode_calls.append(texts)
        return self.query_embedding


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeSentenceTransformer:
    import sentence_transformers

    model = FakeSentenceTransformer()

    def create_model(*args: object, **kwargs: object) -> FakeSentenceTransformer:
        assert args == ("BAAI/bge-large-en-v1.5",)
        assert kwargs == {
            "revision": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
            "device": "cpu",
        }
        model.init_calls += 1
        return model

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", create_model)
    return model


def test_dense_search(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    retriever = DenseRetriever(dense_data, device="cpu")
    question = "  What is attention?  "
    # The second document is closest to the query.
    fake_model.query_embedding[0, :2] = [0.6, 0.8]
    results = retriever.search(question, top_k=2)

    assert [r.rank for r in results] == [1, 2]
    assert [r.score for r in results] == pytest.approx([0.8, 0.6])
    assert results[0].paragraph is dense_data.corpus[1]
    assert results[1].paragraph is dense_data.corpus[0]
    assert fake_model.max_seq_length == 512
    expected = [
        ["Represent this sentence for searching relevant passages: " + question]
    ]
    assert fake_model.tokenizer_calls == expected
    assert fake_model.encode_calls == expected


def test_dense_ties_and_model_reuse(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    retriever = DenseRetriever(dense_data, device="cpu")
    fake_model.query_embedding[:] = 0
    fake_model.query_embedding[0, 2] = 1

    results = retriever.search("First question", top_k=1)
    assert len(results) == 1
    assert results[0].paragraph is dense_data.corpus[1]
    assert results[0].score == 0.0
    results = retriever.search("Second question", top_k=10)
    assert [r.paragraph.source_id for r in results] == ["source_a", "source_b"]
    assert fake_model.init_calls == 1
    assert len(fake_model.encode_calls) == 2


def test_dense_accepts_maximum_token_length(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    fake_model.token_count = 512
    retriever = DenseRetriever(dense_data, device="cpu")
    assert len(retriever.search("Question")) == 2


def test_dense_rejects_overlong_query(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    fake_model.token_count = 513
    retriever = DenseRetriever(dense_data, device="cpu")
    with pytest.raises(InvalidQueryError, match="Query would be truncated"):
        retriever.search("Question")
    assert not fake_model.encode_calls


@pytest.mark.parametrize("question", ["", "   "])
def test_dense_rejects_blank_query(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer, question: str
) -> None:
    retriever = DenseRetriever(dense_data, device="cpu")
    with pytest.raises(InvalidQueryError, match="Question must not be blank"):
        retriever.search(question)
    assert not fake_model.tokenizer_calls
    assert not fake_model.encode_calls


def test_dense_rejects_invalid_top_k(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    retriever = DenseRetriever(dense_data, device="cpu")
    with pytest.raises(InvalidQueryError, match="top_k must be positive"):
        retriever.search("Question", top_k=0)
    assert not fake_model.encode_calls


@pytest.mark.parametrize(
    ("embedding", "message"),
    [
        (np.ones(EMBEDDING_DIM, dtype=np.float32), "shape"),
        (np.eye(2, EMBEDDING_DIM, dtype=np.float32), "shape"),
        (np.eye(1, EMBEDDING_DIM, dtype=np.float64), "dtype float32"),
        (np.full((1, EMBEDDING_DIM), np.nan, dtype=np.float32), "Non-finite"),
        (np.full((1, EMBEDDING_DIM), np.inf, dtype=np.float32), "Non-finite"),
        (np.zeros((1, EMBEDDING_DIM), dtype=np.float32), "unit L2 norms"),
        (np.eye(1, EMBEDDING_DIM, dtype=np.float32) * 2, "unit L2 norms"),
    ],
)
def test_dense_rejects_invalid_query_embedding(
    dense_data: DenseCorpus,
    fake_model: FakeSentenceTransformer,
    embedding: NDArray[Any],
    message: str,
) -> None:
    fake_model.query_embedding = embedding
    retriever = DenseRetriever(dense_data, device="cpu")
    with pytest.raises(ValueError, match=message) as exc_info:
        retriever.search("Question")

    assert not isinstance(exc_info.value, InvalidQueryError)


def test_dense_rejects_wrong_model_dimension(
    dense_data: DenseCorpus, fake_model: FakeSentenceTransformer
) -> None:
    fake_model.dimension = 384
    with pytest.raises(ValueError, match="Unexpected embedding dimension"):
        DenseRetriever(dense_data, device="cpu")


def test_dense_rejects_unsupported_device(dense_data: DenseCorpus) -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        DenseRetriever(dense_data, device="unknown")


def test_dense_requires_available_cuda(
    dense_data: DenseCorpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sentence_transformers
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected_model(*args: object, **kwargs: object) -> None:
        pytest.fail("Model must not be loaded when CUDA is unavailable")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", unexpected_model)
    with pytest.raises(RuntimeError, match="CUDA requested but is unavailable"):
        DenseRetriever(dense_data, device="cuda")
