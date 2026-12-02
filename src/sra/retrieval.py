"""Paragraph-level BM25 retrieval."""

from collections.abc import Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from sra.corpus import SourceParagraph
from sra.lexical import preprocess, ranked_indices


class InvalidQueryError(ValueError):
    """Raised when retrieval input is invalid."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    rank: int
    score: float
    paragraph: SourceParagraph


class BM25Retriever:
    def __init__(self, corpus: Sequence[SourceParagraph]) -> None:
        if not corpus:
            raise ValueError("Empty corpus")

        self._corpus = tuple(corpus)
        self._source_ids = tuple(paragraph.source_id for paragraph in self._corpus)

        if len(self._source_ids) != len(set(self._source_ids)):
            raise ValueError("Duplicate source_id in the corpus")

        tokenized_corpus = [
            preprocess(paragraph.raw_latex, "stop_stem") for paragraph in self._corpus
        ]

        if not any(tokenized_corpus):
            raise ValueError("Corpus has no searchable tokens")

        self._index = BM25Okapi(
            tokenized_corpus,
            k1=1.5,
            b=0.75,
            epsilon=0.25,
        )

    def search(
        self,
        question: str,
        top_k: int = 10,
    ) -> tuple[RetrievalResult, ...]:
        if top_k < 1:
            raise InvalidQueryError("top_k must be positive")

        query_tokens = list(dict.fromkeys(preprocess(question, "stop_stem")))

        if not query_tokens:
            raise InvalidQueryError("Question has no searchable tokens")

        scores = self._index.get_scores(query_tokens)
        ranking = ranked_indices(scores, self._source_ids)

        return tuple(
            RetrievalResult(
                rank=rank,
                score=float(scores[index]),
                paragraph=self._corpus[index],
            )
            for rank, index in enumerate(ranking[:top_k], start=1)
        )
