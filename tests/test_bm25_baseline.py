from research.spikes.bm25_baseline import (
    ranked_indices,
    reciprocal_rank_at_k,
    tokenize,
)


def test_tokenize_latex() -> None:
    text = r"\textit{RNN Encoder--Decoder} and $\sigma_i$"

    assert tokenize(text) == [
        "textit",
        "rnn",
        "encoder",
        "decoder",
        "and",
        "sigma_i",
    ]


def test_ranking_breaks_ties_by_source_id() -> None:
    scores = [2.0, 2.0, 0.0]
    source_ids = ["paper_b", "paper_a", "paper_c"]

    assert ranked_indices(scores, source_ids) == [1, 0, 2]


def test_reciprocal_rank_at_10() -> None:
    assert reciprocal_rank_at_k(1, 10) == 1.0
    assert reciprocal_rank_at_k(2, 10) == 0.5
    assert reciprocal_rank_at_k(10, 10) == 0.1
    assert reciprocal_rank_at_k(11, 10) == 0.0
    assert reciprocal_rank_at_k(0, 10) == 0.0
