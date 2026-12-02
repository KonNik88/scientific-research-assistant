"""Cross-encoder scoring and paragraph reranking."""

from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from sra.corpus import SourceParagraph
from sra.lexical import ranked_indices
from sra.retrieval import InvalidQueryError, RetrievalResult

MODEL_NAME = "BAAI/bge-reranker-base"
MODEL_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
MAX_LENGTH = 512
BATCH_SIZE = 4


def predict_scores(
    model: CrossEncoder,
    pairs: list[tuple[str, str]],
) -> list[float]:
    if not pairs:
        return []

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    ).reshape(-1)

    if len(scores) != len(pairs) or not np.isfinite(scores).all():
        raise ValueError("Invalid CrossEncoder scores")

    return [float(score) for score in scores]


class CrossEncoderReranker:
    def __init__(self, device: str = "cuda") -> None:
        if device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported device: {device}")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but is unavailable")

        self._model = CrossEncoder(
            MODEL_NAME,
            revision=MODEL_REVISION,
            device=device,
            max_length=MAX_LENGTH,
        )

    def rerank(
        self,
        question: str,
        candidates: Sequence[SourceParagraph],
        top_k: int = 10,
    ) -> tuple[RetrievalResult, ...]:
        if not question.strip():
            raise InvalidQueryError("Question must not be blank")

        if top_k < 1:
            raise InvalidQueryError("top_k must be positive")

        if not candidates:
            return ()

        source_ids = [paragraph.source_id for paragraph in candidates]

        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Duplicate candidate source_id")

        pairs = [(question, paragraph.raw_latex) for paragraph in candidates]

        scores = predict_scores(self._model, pairs)
        ranking = ranked_indices(scores, source_ids)

        return tuple(
            RetrievalResult(
                rank=rank,
                score=scores[index],
                paragraph=candidates[index],
            )
            for rank, index in enumerate(ranking[:top_k], start=1)
        )
