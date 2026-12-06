import pytest

from sra.corpus import SourceParagraph, SourceSpan
from sra.retrieval import BM25Retriever, InvalidQueryError


def make_paragraph(
    source_id: str,
    text: str,
) -> SourceParagraph:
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


@pytest.fixture
def corpus() -> tuple[SourceParagraph, ...]:
    return (
        make_paragraph(
            "source_a",
            "Attention improves neural translation",
        ),
        make_paragraph(
            "source_b",
            "Convolution processes image features",
        ),
        make_paragraph(
            "source_c",
            "Regularization prevents overfitting",
        ),
        make_paragraph(
            "source_d",
            "Gradient descent updates parameters",
        ),
    )


def test_search_returns_ranked_evidence(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    retriever = BM25Retriever(corpus)

    results = retriever.search("attention", top_k=2)

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].paragraph is corpus[0]
    assert results[0].score > results[1].score


def test_duplicate_query_tokens_do_not_change_results(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    retriever = BM25Retriever(corpus)

    assert retriever.search("attention") == retriever.search(
        "attention attention attention"
    )


def test_top_k_larger_than_corpus(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    retriever = BM25Retriever(corpus)

    assert len(retriever.search("attention", top_k=100)) == len(corpus)


def test_ties_are_sorted_by_source_id(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    retriever = BM25Retriever(tuple(reversed(corpus)))

    results = retriever.search("unseenword")

    assert all(result.score == 0.0 for result in results)
    assert [result.paragraph.source_id for result in results] == [
        "source_a",
        "source_b",
        "source_c",
        "source_d",
    ]


@pytest.mark.parametrize("question", ["", "   ", "the and", "?!"])
def test_empty_query_is_rejected(
    corpus: tuple[SourceParagraph, ...],
    question: str,
) -> None:
    retriever = BM25Retriever(corpus)

    with pytest.raises(InvalidQueryError, match="Question has no searchable tokens"):
        retriever.search(question)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(
    corpus: tuple[SourceParagraph, ...],
    top_k: int,
) -> None:
    retriever = BM25Retriever(corpus)

    with pytest.raises(InvalidQueryError, match="top_k must be positive"):
        retriever.search("attention", top_k=top_k)


def test_empty_corpus_is_rejected() -> None:
    with pytest.raises(ValueError, match="Empty corpus"):
        BM25Retriever(())


def test_duplicate_source_ids_are_rejected(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    with pytest.raises(ValueError, match="Duplicate source_id"):
        BM25Retriever((corpus[0], corpus[0]))


def test_corpus_without_searchable_tokens_is_rejected() -> None:
    corpus = (
        make_paragraph("source_a", "the and"),
        make_paragraph("source_b", "of the"),
    )

    with pytest.raises(ValueError, match="Corpus has no searchable tokens"):
        BM25Retriever(corpus)


def test_document_without_tokens_is_allowed(
    corpus: tuple[SourceParagraph, ...],
) -> None:
    extended = (*corpus, make_paragraph("source_e", "the and"))

    retriever = BM25Retriever(extended)

    results = retriever.search("attention", top_k=10)

    assert len(results) == len(extended)
    assert results[0].paragraph.source_id == "source_a"
