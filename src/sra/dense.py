"""Load validated BGE-large document embeddings."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sra.corpus import SourceParagraph, load_corpus

MODEL_NAME = "BAAI/bge-large-en-v1.5"
MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
EMBEDDING_DIM = 1024
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LENGTH = 512


@dataclass(frozen=True, slots=True, eq=False)
class DenseCorpus:
    corpus: tuple[SourceParagraph, ...]
    document_embeddings: NDArray[np.float32]


def _verify_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()

    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def _load_document_embeddings(
    path: Path,
    corpus: tuple[SourceParagraph, ...],
) -> NDArray[np.float32]:
    metadata = {
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "query_prefix": QUERY_PREFIX,
        "max_seq_length": MAX_LENGTH,
    }
    required = {"source_ids", "document_embeddings", *metadata}

    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ embedding cache")

    with loaded as cache:
        missing = required.difference(cache.files)
        if missing:
            raise ValueError(f"Missing NPZ keys: {sorted(missing)}")

        for key, expected in metadata.items():
            value = cache[key]
            kinds = "U" if isinstance(expected, str) else "iu"
            if (
                value.shape != ()
                or value.dtype.kind not in kinds
                or value.item() != expected
            ):
                raise ValueError(f"Invalid embedding metadata: {key}")

        source_ids = cache["source_ids"]
        expected_ids = [paragraph.source_id for paragraph in corpus]
        if (
            source_ids.shape != (len(corpus),)
            or source_ids.dtype.kind != "U"
            or source_ids.tolist() != expected_ids
        ):
            raise ValueError("Embedding source IDs do not match corpus order")

        embeddings = cache["document_embeddings"]

    if embeddings.shape != (len(corpus), EMBEDDING_DIM):
        raise ValueError("Invalid document embedding shape")
    if embeddings.dtype != np.float32:
        raise ValueError("Document embeddings must have dtype float32")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite document embeddings")

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("Document embeddings must have unit L2 norms")

    embeddings.setflags(write=False)
    return embeddings


def load_dense_corpus(
    source_files: Sequence[tuple[Path, str]],
    embeddings_path: Path,
    embeddings_sha256: str,
) -> DenseCorpus:
    """Load a corpus and cache identified by trusted file hashes."""
    sources = tuple(source_files)
    for path, expected in sources:
        _verify_sha256(path, expected)
    _verify_sha256(embeddings_path, embeddings_sha256)

    corpus = load_corpus([path for path, _ in sources])
    embeddings = _load_document_embeddings(embeddings_path, corpus)
    return DenseCorpus(corpus=corpus, document_embeddings=embeddings)
