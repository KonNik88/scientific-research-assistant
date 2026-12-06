"""Validated BGE-large document embeddings and exact dense retrieval."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sra.corpus import SourceParagraph, load_corpus
from sra.lexical import ranked_indices
from sra.retrieval import InvalidQueryError, RetrievalResult

MODEL_NAME = "BAAI/bge-large-en-v1.5"
MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
EMBEDDING_DIM = 1024
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LENGTH = 512
BATCH_SIZE = 4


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


class DenseRetriever:
    """Search a validated corpus using a pinned BGE-large query encoder."""

    def __init__(self, data: DenseCorpus, device: str = "cuda") -> None:
        if device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported device: {device}")

        # Keep offline cache validation independent of model imports.
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but is unavailable")

        self._data = data
        self._source_ids = tuple(p.source_id for p in data.corpus)
        self._device = device
        self._model = SentenceTransformer(
            MODEL_NAME,
            revision=MODEL_REVISION,
            device=device,
        )
        self._model.max_seq_length = MAX_LENGTH
        if self._model.get_embedding_dimension() != EMBEDDING_DIM:
            raise ValueError("Unexpected embedding dimension")

    def _encode_query(self, question: str) -> NDArray[np.float32]:
        if not question.strip():
            raise InvalidQueryError("Question must not be blank")

        query_text = QUERY_PREFIX + question
        token_ids = self._model.tokenizer(
            [query_text], add_special_tokens=True, truncation=False
        )["input_ids"][0]
        if len(token_ids) > MAX_LENGTH:
            raise InvalidQueryError("Query would be truncated; maximum is 512 tokens")

        embeddings = np.asarray(
            self._model.encode(
                [query_text],
                batch_size=BATCH_SIZE,
                device=self._device,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                prompt="",
            )
        )
        if embeddings.shape != (1, EMBEDDING_DIM):
            raise ValueError("Invalid query embedding shape")
        if embeddings.dtype != np.float32:
            raise ValueError("Query embeddings must have dtype float32")
        if not np.isfinite(embeddings).all():
            raise ValueError("Non-finite query embeddings")
        if not np.allclose(
            np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5, rtol=0.0
        ):
            raise ValueError("Query embeddings must have unit L2 norms")
        return embeddings

    def search(
        self,
        question: str,
        top_k: int = 10,
    ) -> tuple[RetrievalResult, ...]:
        if top_k < 1:
            raise InvalidQueryError("top_k must be positive")

        query_embeddings = self._encode_query(question)
        scores = query_embeddings[0] @ self._data.document_embeddings.T
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite similarity scores")
        ranking = ranked_indices(scores.tolist(), self._source_ids)

        return tuple(
            RetrievalResult(
                rank=rank,
                score=float(scores[index]),
                paragraph=self._data.corpus[index],
            )
            for rank, index in enumerate(ranking[:top_k], start=1)
        )
