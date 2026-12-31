"""Visualize frozen retrieval experiments without running ML models."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from html import escape
from importlib import import_module
from pathlib import Path
from statistics import mean
from typing import Any

from research.spikes.cross_encoder_rerank_diagnostic import RETRIEVAL_DIR, sha256
from research.spikes.model_comparison_statistics import (
    BGE_FILE,
    BGE_SHA256,
    COMPARISONS,
    QWEN_FILE,
    QWEN_SHA256,
    load_rankings,
    reciprocal_rank,
)

STATISTICS_FILE = RETRIEVAL_DIR / "model_comparison_statistics_corpus22_v1.json"
STATISTICS_SHA256 = "4ef7bac9f415cae9349633d4bf8d0c2c5546562f8172100c9c1ad44e0fe5416d"

CONFIGURATIONS = ("A", "B", "C", "D")
HIT_KS = (1, 3, 5, 10)

RANK_GROUPS = (
    "Top-1",
    "Top-2–5",
    "Top-6–10",
    "Outside Top-10 / absent",
)

GROUP_COLORS = ("#0f766e", "#60a5fa", "#f59e0b", "#94a3b8")
IMPROVED = "#16a34a"
UNCHANGED = "#94a3b8"
WORSENED = "#dc2626"

# Observed single-run predict times for the same 646 unique pairs.
# Recorded in the BGE and Qwen comparison experiment console outputs.
# These are not end-to-end API latencies.
RERANK_PREDICT_TIMES = (5.09, 27.80)

Rank = int | None
FigureSpec = dict[str, Any]


def rank_group(rank: Rank) -> int:
    if rank is None or rank > 10:
        return 3
    if rank < 1:
        raise ValueError("Rank must be positive")
    if rank == 1:
        return 0
    if rank <= 5:
        return 1
    return 2


def transition_counts(
    before: Sequence[Rank],
    after: Sequence[Rank],
) -> list[list[int]]:
    matrix = [[0 for _ in RANK_GROUPS] for _ in RANK_GROUPS]

    for old, new in zip(before, after, strict=True):
        matrix[rank_group(old)][rank_group(new)] += 1

    return matrix


def load_inputs() -> tuple[dict[str, list[Rank]], dict[str, Any]]:
    if sha256(STATISTICS_FILE) != STATISTICS_SHA256:
        raise ValueError("Unexpected statistics SHA-256")

    report: dict[str, Any] = json.loads(STATISTICS_FILE.read_text(encoding="utf-8"))

    if report["input_sha256"] != {
        BGE_FILE: BGE_SHA256,
        QWEN_FILE: QWEN_SHA256,
    }:
        raise ValueError("Statistics input hashes do not match")

    ranks, paper_ids = load_rankings()

    if (
        report["n_questions"] != len(paper_ids)
        or report["n_evidence_papers"] != len(set(paper_ids))
        or set(ranks) != set(CONFIGURATIONS)
        or any(len(values) != len(paper_ids) for values in ranks.values())
    ):
        raise ValueError("Statistics and ranking data do not match")

    return ranks, report


def figure(
    data: list[dict[str, Any]],
    title: str,
    **layout: Any,
) -> FigureSpec:
    return {
        "data": data,
        "layout": {
            "template": "plotly_white",
            "title": {"text": title, "x": 0.02},
            "height": 420,
            "font": {"family": "Arial, sans-serif", "size": 13},
            "margin": {"l": 90, "r": 40, "t": 80, "b": 65},
            **layout,
        },
    }


def quality_heatmap(
    ranks: dict[str, list[Rank]],
) -> FigureSpec:
    values: list[list[float]] = []
    labels: list[list[str]] = []

    for name in CONFIGURATIONS:
        current = ranks[name]
        n = len(current)

        hits = [sum(rank is not None and rank <= k for rank in current) for k in HIT_KS]
        mrr = mean(reciprocal_rank(rank) for rank in current)

        values.append([hit / n for hit in hits] + [mrr])
        labels.append([f"{hit}/{n}<br>{hit / n:.1%}" for hit in hits] + [f"{mrr:.4f}"])

    return figure(
        [
            {
                "type": "heatmap",
                "z": values,
                "x": [f"Hit@{k}" for k in HIT_KS] + ["MRR@10"],
                "y": list(CONFIGURATIONS),
                "text": labels,
                "texttemplate": "%{text}",
                "textfont": {"size": 15, "color": "white"},
                "hovertemplate": "%{y} · %{x}: %{z:.4f}<extra></extra>",
                "colorscale": "Blues",
                "zmin": 0,
                "zmax": 1,
                "colorbar": {"title": "Score"},
            }
        ],
        "Retrieval quality by configuration",
        yaxis={"autorange": "reversed", "title": "Configuration"},
    )


def forest_plot(report: dict[str, Any]) -> FigureSpec:
    rows = [
        report["comparisons"][f"{before}_to_{after}"] for before, after in COMPARISONS
    ]
    deltas = [row["delta_mrr"] for row in rows]
    traces: list[dict[str, Any]] = []

    for key, name, color, offset in (
        ("question_bootstrap_ci95", "Question bootstrap", "#2563eb", -0.12),
        ("paper_cluster_bootstrap_ci95", "Paper-cluster bootstrap", "#0f766e", 0.12),
    ):
        bounds = [row[key] for row in rows]

        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": name,
                "x": deltas,
                "y": [i + offset for i in range(len(rows))],
                "marker": {"color": color, "size": 9},
                "error_x": {
                    "type": "data",
                    "symmetric": False,
                    "array": [
                        high - delta
                        for delta, (_, high) in zip(deltas, bounds, strict=True)
                    ],
                    "arrayminus": [
                        delta - low
                        for delta, (low, _) in zip(deltas, bounds, strict=True)
                    ],
                    "color": color,
                    "thickness": 2,
                    "width": 5,
                },
                "customdata": bounds,
                "hovertemplate": (
                    "Δ MRR: %{x:.4f}<br>"
                    "95% CI: [%{customdata[0]:.4f}, "
                    "%{customdata[1]:.4f}]"
                    "<extra>%{fullData.name}</extra>"
                ),
            }
        )

    return figure(
        traces,
        "Paired difference in MRR@10 with 95% confidence intervals",
        height=460,
        xaxis={
            "title": "Δ MRR@10 (after − before)",
            "zeroline": True,
            "zerolinecolor": "#475569",
            "zerolinewidth": 2,
        },
        yaxis={
            "tickvals": list(range(len(COMPARISONS))),
            "ticktext": [f"{before} → {after}" for before, after in COMPARISONS],
            "range": [len(COMPARISONS) - 0.5, -0.5],
        },
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 90, "r": 40, "t": 80, "b": 110},
    )


def sankey_plot(ranks: dict[str, list[Rank]]) -> FigureSpec:
    traces: list[dict[str, Any]] = []
    buttons: list[dict[str, Any]] = []

    for index, (before, after) in enumerate(COMPARISONS):
        matrix = transition_counts(ranks[before], ranks[after])
        label = f"{before} → {after}"

        sources: list[int] = []
        targets: list[int] = []
        values: list[int] = []
        colors: list[str] = []

        for old, row in enumerate(matrix):
            for new, count in enumerate(row):
                if count == 0:
                    continue

                sources.append(old)
                targets.append(new + len(RANK_GROUPS))
                values.append(count)

                colors.append(
                    "rgba(22,163,74,0.55)"
                    if new < old
                    else "rgba(220,38,38,0.55)"
                    if new > old
                    else "rgba(148,163,184,0.40)"
                )

        traces.append(
            {
                "type": "sankey",
                "name": label,
                "visible": index == 0,
                "arrangement": "snap",
                "node": {
                    "label": [
                        f"{side}: {group}"
                        for side in (before, after)
                        for group in RANK_GROUPS
                    ],
                    "color": list(GROUP_COLORS) * 2,
                    "pad": 20,
                    "thickness": 22,
                },
                "link": {
                    "source": sources,
                    "target": targets,
                    "value": values,
                    "color": colors,
                    "hovertemplate": (
                        "%{source.label} → %{target.label}"
                        "<br>%{value} questions<extra></extra>"
                    ),
                },
            }
        )

        buttons.append(
            {
                "label": label,
                "method": "update",
                "args": [
                    {"visible": [i == index for i in range(len(COMPARISONS))]},
                    {"title": {"text": f"Rank-group transitions: {label}"}},
                ],
            }
        )

    first_before, first_after = COMPARISONS[0]

    return figure(
        traces,
        f"Rank-group transitions: {first_before} → {first_after}",
        height=480,
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "active": 0,
                "x": 1.0,
                "xanchor": "right",
                "y": 1.12,
                "yanchor": "top",
            }
        ],
        margin={"l": 40, "r": 40, "t": 100, "b": 40},
    )


def rank_changes_plot(report: dict[str, Any]) -> FigureSpec:
    names = [f"{before} → {after}" for before, after in COMPARISONS]
    rows = [
        report["comparisons"][f"{before}_to_{after}"] for before, after in COMPARISONS
    ]

    traces: list[dict[str, Any]] = []

    for key, label, color in (
        ("improved", "Improved", IMPROVED),
        ("unchanged", "Unchanged", UNCHANGED),
        ("worsened", "Worsened", WORSENED),
    ):
        counts = [row[key] for row in rows]

        traces.append(
            {
                "type": "bar",
                "name": label,
                "x": names,
                "y": counts,
                "marker": {"color": color},
                "text": counts,
                "textposition": "inside",
                "hovertemplate": (
                    "%{x}<br>%{fullData.name}: %{y} questions<extra></extra>"
                ),
            }
        )

    return figure(
        traces,
        "Individual evidence-rank changes",
        barmode="stack",
        yaxis={"title": "Questions", "range": [0, report["n_questions"]]},
        legend={"orientation": "h", "y": -0.18},
    )


def quality_performance_plot(
    ranks: dict[str, list[Rank]],
) -> FigureSpec:
    mrr = [mean(reciprocal_rank(rank) for rank in ranks[name]) for name in ("A", "C")]

    return figure(
        [
            {
                "type": "scatter",
                "mode": "markers+text",
                "x": list(RERANK_PREDICT_TIMES),
                "y": mrr,
                "text": [
                    f"BGE: {mrr[0]:.4f}",
                    f"Qwen: {mrr[1]:.4f}",
                ],
                "textposition": ["top right", "top left"],
                "marker": {
                    "size": 16,
                    "color": ["#2563eb", "#0f766e"],
                },
                "hovertemplate": (
                    "%{text}<br>"
                    "Scoring time: %{x:.2f} s<br>"
                    "MRR@10: %{y:.4f}<extra></extra>"
                ),
            }
        ],
        "Reranker quality vs experimental scoring time",
        xaxis={
            "title": "Total predict time for 646 unique pairs (s)",
            "range": [0, 35],
        },
        yaxis={"title": "MRR@10 (BGE encoder fixed)", "range": [0, 1]},
    )


def build_figures(
    ranks: dict[str, list[Rank]],
    report: dict[str, Any],
) -> dict[str, FigureSpec]:
    return {
        "quality": quality_heatmap(ranks),
        "forest": forest_plot(report),
        "sankey": sankey_plot(ranks),
        "rank-changes": rank_changes_plot(report),
        "performance": quality_performance_plot(ranks),
    }


def render_html(
    figures: dict[str, FigureSpec],
    report: dict[str, Any],
) -> str:
    # Plotly belongs to the optional research dependency group.
    pio = import_module("plotly.io")

    sections: list[str] = []

    for index, (name, spec) in enumerate(figures.items()):
        chart = pio.to_html(
            spec,
            full_html=False,
            include_plotlyjs=index == 0,
            div_id=f"sra-{name}",
            config={"responsive": True, "displaylogo": False},
        )
        sections.append(f"<section>{chart}</section>")

    configurations = "".join(
        f"<li><strong>{name}</strong> — {escape(report['configurations'][name])}</li>"
        for name in CONFIGURATIONS
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SRA — Retrieval model comparison</title>
<style>
body {{
    font: 15px Arial, sans-serif;
    color: #172033;
    background: #f1f5f9;
    margin: 0;
}}
main {{
    max-width: 1100px;
    margin: auto;
    padding: 24px;
}}
header, section, footer {{
    background: white;
    border: 1px solid #dbe2ea;
    border-radius: 10px;
    margin-bottom: 20px;
    padding: 24px;
}}
h1 {{ margin-top: 0; }}
p, li {{ line-height: 1.6; }}
</style>
</head>
<body>
<main>
<header>
<h1>Scientific Research Assistant</h1>
<h2>Retrieval model comparison — corpus22 v1</h2>
<p>22 articles · 1,403 paragraphs · {report["n_questions"]} questions ·
{report["n_evidence_papers"]} evidence articles</p>
<ul>{configurations}</ul>
<p>All configurations include BM25 candidate retrieval.</p>
<p>Exploratory pilot evaluation with one known evidence paragraph
per question, not exhaustive relevance annotations.</p>
</header>
{"".join(sections)}
<footer>
<h2>Interpretation and limitations</h2>
<p>All reported MRR difference confidence intervals include zero.
This does not establish statistical equivalence or general superiority.</p>
<p>Confidence intervals use {report["resamples"]:,} bootstrap resamples,
seed {report["seed"]}. Only {report["n_evidence_papers"]} evidence articles
are available for paper-cluster resampling.</p>
<p>Sankey colors represent changes between rank groups. Movement within one
group may still correspond to a change in the exact evidence rank.</p>
<p>Performance measurements are single-run total predict times on the RTX 2070
SUPER for 646 unique question–paragraph pairs across comparison candidate pools.
MRR refers to configurations A and C, with a fixed BGE encoder.
Times are not per-query or end-to-end API latency measurements.</p>
</footer>
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output exists: {args.output}")

    ranks, report = load_inputs()
    figures = build_figures(ranks, report)
    output = render_html(figures, report)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(output)

    print(f"Questions: {report['n_questions']}")
    print(f"Figures: {len(figures)}")
    print(f"Saved: {args.output}")
    print(f"SHA-256: {sha256(args.output)}")


if __name__ == "__main__":
    main()
