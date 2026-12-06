"""Hybrid retrieval with ordered candidate union and cross-encoder reranking."""

from collections.abc import Sequence

from sra.corpus import SourceParagraph
from sra.dense import DenseCorpus, DenseRetriever
from sra.reranking import CrossEncoderReranker
from sra.retrieval import BM25Retriever, InvalidQueryError, RetrievalResult

CANDIDATE_DEPTH = 10


def merge_candidates(
    bm25_results: Sequence[RetrievalResult],
    dense_results: Sequence[RetrievalResult],
) -> tuple[SourceParagraph, ...]:
    """Deduplicate by source ID, preserving BM25-first candidate order."""
    candidates: dict[str, SourceParagraph] = {}
    for results in (bm25_results, dense_results):
        for result in results:
            paragraph = result.paragraph
            previous = candidates.setdefault(paragraph.source_id, paragraph)
            if previous != paragraph:
                raise ValueError(f"Conflicting paragraph for {paragraph.source_id}")
    return tuple(candidates.values())


class RetrievalPipeline:
    """Run the fixed BM25-10 + BGE-large-10 + cross-encoder configuration."""

    def __init__(self, data: DenseCorpus, device: str = "cuda") -> None:
        self._bm25 = BM25Retriever(data.corpus)
        self._dense = DenseRetriever(data, device=device)
        self._reranker = CrossEncoderReranker(device=device)

    def retrieve_candidates(self, question: str) -> tuple[SourceParagraph, ...]:
        """Return the ordered candidate pool before cross-encoder scoring."""
        bm25_results = self._bm25.search(question, top_k=CANDIDATE_DEPTH)
        dense_results = self._dense.search(question, top_k=CANDIDATE_DEPTH)
        return merge_candidates(bm25_results, dense_results)

    def search(
        self,
        question: str,
        top_k: int = 10,
    ) -> tuple[RetrievalResult, ...]:
        if top_k < 1:
            raise InvalidQueryError("top_k must be positive")
        candidates = self.retrieve_candidates(question)
        return self._reranker.rerank(question, candidates, top_k=top_k)
