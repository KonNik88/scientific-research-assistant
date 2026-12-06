import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from sra import pipeline
from sra.corpus import SourceParagraph, SourceSpan
from sra.dense import EMBEDDING_DIM, DenseCorpus
from sra.frozen_corpus import load_frozen_dense_corpus
from sra.pipeline import RetrievalPipeline, merge_candidates
from sra.retrieval import InvalidQueryError, RetrievalResult


def make_paragraph(source_id: str, text: str) -> SourceParagraph:
    return SourceParagraph(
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


def ranked(*paragraphs: SourceParagraph) -> tuple[RetrievalResult, ...]:
    return tuple(
        RetrievalResult(rank=rank, score=1.0 / rank, paragraph=paragraph)
        for rank, paragraph in enumerate(paragraphs, start=1)
    )


@pytest.fixture
def corpus() -> tuple[SourceParagraph, ...]:
    return (
        make_paragraph("source_c", "Attention mechanism"),
        make_paragraph("source_a", "Neural attention"),
        make_paragraph("source_b", "Attention mechanism"),
    )


def test_merge_preserves_order_and_identity(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    c, a, b = corpus
    merged = merge_candidates(ranked(c, a), ranked(a, b, c))
    assert merged == (c, a, b)
    assert all(
        actual is expected for actual, expected in zip(merged, corpus, strict=True)
    )


def test_merge_disjoint_and_empty(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    c, a, b = corpus
    assert merge_candidates(ranked(c), ranked(a, b)) == corpus
    assert merge_candidates((), ranked(*corpus)) == corpus
    assert merge_candidates(ranked(*corpus), ()) == corpus
    assert merge_candidates((), ()) == ()


def test_merge_identical_ids_preserves_first_object(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    first = corpus[0]
    copied = first.model_copy()
    assert copied is not first
    merged = merge_candidates(ranked(first), ranked(copied))
    assert len(merged) == 1
    assert merged[0] is first


def test_merge_rejects_conflicting_source_id(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    conflicting = make_paragraph(corpus[0].source_id, "Different evidence")
    with pytest.raises(ValueError, match="Conflicting paragraph") as exc_info:
        merge_candidates(ranked(corpus[0]), ranked(conflicting))

    assert not isinstance(exc_info.value, InvalidQueryError)


@pytest.fixture
def components(
    monkeypatch: pytest.MonkeyPatch,
    corpus: tuple[SourceParagraph, ...],
) -> tuple[RetrievalPipeline, Mock, Mock, Mock]:
    embeddings = np.zeros((len(corpus), EMBEDDING_DIM), dtype=np.float32)
    embeddings[:, 0] = 1.0
    embeddings.setflags(write=False)
    data = DenseCorpus(corpus=corpus, document_embeddings=embeddings)
    c, a, b = corpus
    bm25 = Mock()
    dense = Mock()
    reranker = Mock()
    bm25.search.return_value = ranked(c, a)
    dense.search.return_value = ranked(a, b)
    reranker.rerank.return_value = ranked(b, c)
    bm25_factory = Mock(return_value=bm25)
    dense_factory = Mock(return_value=dense)
    reranker_factory = Mock(return_value=reranker)
    monkeypatch.setattr(pipeline, "BM25Retriever", bm25_factory)
    monkeypatch.setattr(pipeline, "DenseRetriever", dense_factory)
    monkeypatch.setattr(pipeline, "CrossEncoderReranker", reranker_factory)
    service = RetrievalPipeline(data, device="cpu")
    bm25_factory.assert_called_once_with(data.corpus)
    dense_factory.assert_called_once_with(data, device="cpu")
    reranker_factory.assert_called_once_with(device="cpu")
    return service, bm25, dense, reranker


def test_pipeline_returns_ce_results(
    components: tuple[RetrievalPipeline, Mock, Mock, Mock],
    corpus: tuple[SourceParagraph, ...],
) -> None:
    service, bm25, dense, reranker = components
    question = "How does attention work?"
    results = service.search(question, top_k=2)
    bm25.search.assert_called_once_with(question, top_k=10)
    dense.search.assert_called_once_with(question, top_k=10)
    reranker.rerank.assert_called_once_with(question, corpus, top_k=2)
    assert results is reranker.rerank.return_value
    assert results[0].paragraph is corpus[2]
    service.search(question, top_k=2)
    assert bm25.search.call_count == dense.search.call_count == 2
    assert reranker.rerank.call_count == 2


def test_retrieve_candidates_does_not_rerank(
    components: tuple[RetrievalPipeline, Mock, Mock, Mock],
    corpus: tuple[SourceParagraph, ...],
) -> None:
    service, bm25, dense, reranker = components
    question = "Attention"
    assert service.retrieve_candidates(question) == corpus
    bm25.search.assert_called_once_with(question, top_k=10)
    dense.search.assert_called_once_with(question, top_k=10)
    reranker.rerank.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected_before_inference(
    components: tuple[RetrievalPipeline, Mock, Mock, Mock],
    top_k: int,
) -> None:
    service, bm25, dense, reranker = components
    with pytest.raises(InvalidQueryError, match="top_k must be positive"):
        service.search("Attention", top_k=top_k)
    bm25.search.assert_not_called()
    dense.search.assert_not_called()
    reranker.rerank.assert_not_called()


def test_bm25_error_is_not_silently_ignored(
    components: tuple[RetrievalPipeline, Mock, Mock, Mock],
) -> None:
    service, bm25, dense, reranker = components
    bm25.search.side_effect = InvalidQueryError("Question has no searchable tokens")
    with pytest.raises(InvalidQueryError, match="Question has no searchable tokens"):
        service.search("the and")
    dense.search.assert_not_called()
    reranker.rerank.assert_not_called()


def test_dense_error_is_not_silently_ignored(
    components: tuple[RetrievalPipeline, Mock, Mock, Mock],
) -> None:
    service, _, dense, reranker = components
    dense.search.side_effect = InvalidQueryError("Query would be truncated")
    with pytest.raises(InvalidQueryError, match="Query would be truncated"):
        service.search("Attention")
    reranker.rerank.assert_not_called()


def test_historical_candidate_union() -> None:
    root = Path(__file__).resolve().parents[1] / "research" / "data"
    data = load_frozen_dense_corpus(root)
    paragraphs = {paragraph.source_id: paragraph for paragraph in data.corpus}
    path = root / "retrieval" / "candidate_union_corpus22_v1.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    assert len(rows) == 35
    for row in rows:
        candidates = row["candidate_source_ids_by_k"]
        bm25 = ranked(*(paragraphs[sid] for sid in candidates["bm25"]["10"]))
        dense = ranked(*(paragraphs[sid] for sid in candidates["bge_large"]["10"]))
        merged = merge_candidates(bm25, dense)
        assert [p.source_id for p in merged] == candidates["bm25_large"]["10"]
