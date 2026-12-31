from pathlib import Path
from typing import Any

import pytest

from research.spikes import model_comparison_visualization as visualization
from research.spikes.model_comparison_statistics import COMPARISONS

Inputs = tuple[
    dict[str, list[visualization.Rank]],
    dict[str, Any],
]


@pytest.fixture(scope="module")
def inputs() -> Inputs:
    return visualization.load_inputs()


@pytest.fixture(scope="module")
def figures(inputs: Inputs) -> dict[str, visualization.FigureSpec]:
    ranks, report = inputs
    return visualization.build_figures(ranks, report)


@pytest.mark.parametrize(
    ("rank", "expected"),
    [
        (1, 0),
        (2, 1),
        (5, 1),
        (6, 2),
        (10, 2),
        (11, 3),
        (100, 3),
        (None, 3),
    ],
)
def test_rank_group(rank: int | None, expected: int) -> None:
    assert visualization.rank_group(rank) == expected


@pytest.mark.parametrize("rank", [0, -1])
def test_invalid_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="Rank must be positive"):
        visualization.rank_group(rank)


def test_transition_counts() -> None:
    before = [1, 2, 5, 6, 10, 11, None]
    after = [2, 1, 5, 10, None, 1, 11]

    matrix = visualization.transition_counts(before, after)

    assert matrix == [
        [0, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 1],
    ]
    assert sum(map(sum, matrix)) == 7


def test_transition_counts_reject_length_mismatch() -> None:
    with pytest.raises(ValueError):
        visualization.transition_counts([1, 2], [1])


def test_statistics_hash_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid = tmp_path / "statistics.json"
    invalid.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(visualization, "STATISTICS_FILE", invalid)

    with pytest.raises(ValueError, match="Unexpected statistics SHA-256"):
        visualization.load_inputs()


def test_frozen_inputs(inputs: Inputs) -> None:
    ranks, report = inputs

    assert set(ranks) == {"A", "B", "C", "D"}
    assert all(len(values) == 35 for values in ranks.values())
    assert report["n_questions"] == 35
    assert report["n_evidence_papers"] == 7
    assert report["exploratory"] is True


def test_quality_heatmap(
    figures: dict[str, visualization.FigureSpec],
) -> None:
    trace = figures["quality"]["data"][0]

    assert trace["y"] == ["A", "B", "C", "D"]
    assert trace["x"] == [
        "Hit@1",
        "Hit@3",
        "Hit@5",
        "Hit@10",
        "MRR@10",
    ]

    expected = [
        [27 / 35, 33 / 35, 33 / 35, 35 / 35, 0.8523809523809524],
        [27 / 35, 33 / 35, 33 / 35, 34 / 35, 0.8517006802721089],
        [26 / 35, 33 / 35, 35 / 35, 35 / 35, 0.8476190476190476],
        [26 / 35, 34 / 35, 34 / 35, 34 / 35, 0.8476190476190476],
    ]

    for actual, target in zip(trace["z"], expected, strict=True):
        assert actual == pytest.approx(target)


def test_forest_plot(
    inputs: Inputs,
    figures: dict[str, visualization.FigureSpec],
) -> None:
    _, report = inputs
    traces = figures["forest"]["data"]

    assert len(traces) == 2

    rows = [
        report["comparisons"][f"{before}_to_{after}"] for before, after in COMPARISONS
    ]

    for trace, ci_key in zip(
        traces,
        (
            "question_bootstrap_ci95",
            "paper_cluster_bootstrap_ci95",
        ),
        strict=True,
    ):
        for i, row in enumerate(rows):
            delta = trace["x"][i]
            low = delta - trace["error_x"]["arrayminus"][i]
            high = delta + trace["error_x"]["array"][i]

            assert delta == pytest.approx(row["delta_mrr"])
            assert [low, high] == pytest.approx(row[ci_key])
            assert low <= 0 <= high


def test_sankey_transitions(
    inputs: Inputs,
    figures: dict[str, visualization.FigureSpec],
) -> None:
    ranks, _ = inputs
    traces = figures["sankey"]["data"]
    n = len(visualization.RANK_GROUPS)

    assert len(traces) == 4

    for index, ((before, after), trace) in enumerate(
        zip(COMPARISONS, traces, strict=True)
    ):
        assert trace["visible"] == (index == 0)
        assert trace["name"] == f"{before} → {after}"

        link = trace["link"]
        assert sum(link["value"]) == 35

        matrix = [[0] * n for _ in range(n)]

        for source, target, count in zip(
            link["source"],
            link["target"],
            link["value"],
            strict=True,
        ):
            assert 0 <= source < n
            assert n <= target < 2 * n

            matrix[source][target - n] += count

        assert matrix == visualization.transition_counts(
            ranks[before],
            ranks[after],
        )


def test_rank_changes(
    figures: dict[str, visualization.FigureSpec],
) -> None:
    traces = figures["rank-changes"]["data"]

    counts = {trace["name"]: trace["y"] for trace in traces}

    assert counts == {
        "Improved": [7, 6, 1, 1],
        "Unchanged": [21, 22, 32, 33],
        "Worsened": [7, 7, 2, 1],
    }

    for improved, unchanged, worsened in zip(
        counts["Improved"],
        counts["Unchanged"],
        counts["Worsened"],
        strict=True,
    ):
        assert improved + unchanged + worsened == 35


def test_quality_performance(
    figures: dict[str, visualization.FigureSpec],
) -> None:
    trace = figures["performance"]["data"][0]

    assert trace["x"] == pytest.approx([5.09, 27.80])
    assert trace["y"] == pytest.approx([0.8523809523809524, 0.8476190476190476])


def test_render_html(
    inputs: Inputs,
    figures: dict[str, visualization.FigureSpec],
) -> None:
    pytest.importorskip("plotly.io")

    _, report = inputs
    html = visualization.render_html(figures, report)

    assert html.startswith("<!doctype html>")
    assert html.rstrip().endswith("</html>")
    assert "Plotly.newPlot" in html

    assert set(figures) == {
        "quality",
        "forest",
        "sankey",
        "rank-changes",
        "performance",
    }

    for name in figures:
        assert html.count(f'id="sra-{name}"') == 1
