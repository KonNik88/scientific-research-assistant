import json
import sys
from pathlib import Path

import pytest

from research.spikes import model_comparison_statistics as stats


@pytest.mark.parametrize(
    ("rank", "expected"),
    [
        (1, 1.0),
        (2, 0.5),
        (5, 0.2),
        (10, 0.1),
        (11, 0.0),
        (None, 0.0),
    ],
)
def test_reciprocal_rank(
    rank: int | None,
    expected: float,
) -> None:
    assert stats.reciprocal_rank(rank) == pytest.approx(expected)


def test_reciprocal_rank_rejects_invalid_rank() -> None:
    with pytest.raises(ValueError, match="Rank must be positive"):
        stats.reciprocal_rank(0)


def test_grouped_totals() -> None:
    differences = [1.0, 3.0, -2.0, 4.0]
    groups = ["b", "a", "a", "b"]

    assert stats.grouped_totals(differences, groups) == [
        (1.0, 2),
        (5.0, 2),
    ]


def test_bootstrap_constant_difference() -> None:
    totals = [
        (2.0, 2),
        (3.0, 3),
    ]

    assert stats.bootstrap_ci(totals) == pytest.approx([1.0, 1.0])


def test_bootstrap_is_reproducible() -> None:
    totals = [
        (0.5, 1),
        (-0.25, 1),
        (0.0, 1),
    ]

    assert stats.bootstrap_ci(totals) == stats.bootstrap_ci(totals)


def test_bootstrap_rejects_empty_sample() -> None:
    with pytest.raises(ValueError, match="Empty bootstrap sample"):
        stats.bootstrap_ci([])


def test_sign_flip_exact() -> None:
    result = stats.sign_flip_test([1.0, 1.0])

    assert result["method"] == "exact"
    assert result["evaluations"] == 4
    assert result["p_value"] == pytest.approx(0.5)


def test_sign_flip_all_zero() -> None:
    result = stats.sign_flip_test([0.0, 0.0])

    assert result["method"] == "exact"
    assert result["evaluations"] == 1
    assert result["p_value"] == 1.0


def test_sign_flip_monte_carlo_is_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stats, "EXACT_LIMIT", 0)
    monkeypatch.setattr(stats, "RESAMPLES", 1000)

    first = stats.sign_flip_test([0.5, 0.25, -0.1])
    second = stats.sign_flip_test([0.5, 0.25, -0.1])

    assert first == second
    assert first["method"] == "monte_carlo"
    assert first["evaluations"] == 1000
    assert 0.0 < first["p_value"] <= 1.0


def test_mcnemar_exact() -> None:
    before = [None, None, None, 1]
    after = [1, 1, 1, 1]

    result = stats.hit_comparison(before, after, k=1)

    assert result["before"] == 1
    assert result["after"] == 4
    assert result["gained"] == 3
    assert result["lost"] == 0
    assert result["delta"] == pytest.approx(0.75)
    assert result["mcnemar_p_exact"] == pytest.approx(0.25)


def test_mcnemar_no_discordant_pairs() -> None:
    result = stats.hit_comparison(
        [1, None],
        [1, None],
        k=1,
    )

    assert result["gained"] == 0
    assert result["lost"] == 0
    assert result["mcnemar_p_exact"] == 1.0


def test_saved_report_is_reproducible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = Path(
        "research/data/retrieval/model_comparison_statistics_corpus22_v1.json"
    )

    output = tmp_path / "statistics.json"

    monkeypatch.setattr(
        sys,
        "argv",
        ["model_comparison_statistics", "--output", str(output)],
    )

    stats.main()

    expected = json.loads(saved_path.read_text(encoding="utf-8"))
    actual = json.loads(output.read_text(encoding="utf-8"))

    assert actual["n_questions"] == expected["n_questions"] == 35
    assert actual["n_evidence_papers"] == expected["n_evidence_papers"] == 7
    assert actual["input_sha256"] == expected["input_sha256"]
    assert actual["seed"] == expected["seed"]
    assert actual["resamples"] == expected["resamples"]

    assert actual["comparisons"].keys() == expected["comparisons"].keys()

    for name, result in actual["comparisons"].items():
        reference = expected["comparisons"][name]

        for field in (
            "mrr_before",
            "mrr_after",
            "delta_mrr",
            "question_bootstrap_ci95",
            "paper_cluster_bootstrap_ci95",
        ):
            assert result[field] == pytest.approx(
                reference[field],
                abs=1e-12,
            )

        for field in (
            "improved",
            "worsened",
            "unchanged",
            "question_sign_flip",
            "paper_cluster_sign_flip",
            "hit_metrics",
        ):
            assert result[field] == reference[field]
