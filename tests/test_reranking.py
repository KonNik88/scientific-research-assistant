import pytest

from sra import reranking
from sra.corpus import SourceParagraph, SourceSpan
from sra.reranking import CrossEncoderReranker
from sra.retrieval import InvalidQueryError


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


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.scores = [0.2, 0.9, 0.9]
        self.calls: list[list[tuple[str, str]]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        **kwargs: object,
    ) -> list[float]:
        self.calls.append(pairs)

        assert kwargs["batch_size"] == 4
        assert kwargs["show_progress_bar"] is False
        assert kwargs["convert_to_numpy"] is True

        return self.scores


@pytest.fixture
def candidates() -> tuple[SourceParagraph, ...]:
    return (
        make_paragraph("source_c", "Gradient descent"),
        make_paragraph("source_b", "Attention mechanism"),
        make_paragraph("source_a", "Neural attention"),
    )


@pytest.fixture
def fake_model(
    monkeypatch: pytest.MonkeyPatch,
) -> FakeCrossEncoder:
    model = FakeCrossEncoder()

    def create_model(
        *args: object,
        **kwargs: object,
    ) -> FakeCrossEncoder:
        assert args == ("BAAI/bge-reranker-base",)
        assert kwargs["revision"] == ("2cfc18c9415c912f9d8155881c133215df768a70")
        assert kwargs["device"] == "cpu"
        assert kwargs["max_length"] == 512

        return model

    monkeypatch.setattr(reranking, "CrossEncoder", create_model)

    return model


def test_reranking_preserves_provenance(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    results = reranker.rerank(
        "How does attention work?",
        candidates,
        top_k=2,
    )

    assert [result.rank for result in results] == [1, 2]
    assert [result.score for result in results] == [0.9, 0.9]
    assert results[0].paragraph is candidates[2]
    assert results[1].paragraph is candidates[1]

    assert fake_model.calls == [
        [("How does attention work?", paragraph.raw_latex) for paragraph in candidates]
    ]


def test_model_is_reused(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    reranker.rerank("First question", candidates)
    reranker.rerank("Second question", candidates)

    assert len(fake_model.calls) == 2


def test_empty_candidates(
    fake_model: FakeCrossEncoder,
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    assert reranker.rerank("Question", ()) == ()
    assert fake_model.calls == []


def test_duplicate_candidates_are_rejected(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    with pytest.raises(ValueError, match="Duplicate candidate"):
        reranker.rerank(
            "Question",
            (candidates[0], candidates[0]),
        )


@pytest.mark.parametrize(
    "scores",
    [
        [0.5],
        [0.1, float("nan"), 0.3],
        [0.1, float("inf"), 0.3],
    ],
)
def test_invalid_model_scores_are_rejected(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
    scores: list[float],
) -> None:
    fake_model.scores = scores
    reranker = CrossEncoderReranker(device="cpu")

    with pytest.raises(ValueError, match="Invalid CrossEncoder scores") as exc_info:
        reranker.rerank("Question", candidates)

    assert not isinstance(exc_info.value, InvalidQueryError)


def test_blank_question_is_rejected(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    with pytest.raises(InvalidQueryError, match="Question must not be blank"):
        reranker.rerank("   ", candidates)


def test_invalid_top_k_is_rejected(
    fake_model: FakeCrossEncoder,
    candidates: tuple[SourceParagraph, ...],
) -> None:
    reranker = CrossEncoderReranker(device="cpu")

    with pytest.raises(InvalidQueryError, match="top_k must be positive"):
        reranker.rerank("Question", candidates, top_k=0)
