import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sra.dense import (
    EMBEDDING_DIM,
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    QUERY_PREFIX,
    load_dense_corpus,
)
from sra.frozen_corpus import load_frozen_dense_corpus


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
