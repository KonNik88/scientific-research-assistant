"""Paired exploratory statistics for frozen retrieval experiments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from research.spikes.bm25_baseline import load_jsonl
from research.spikes.cross_encoder_rerank_diagnostic import (
    CANDIDATE_HASHES,
    MODEL_COMPARISON_CANDIDATE_FILE,
    QWEN_MODEL_NAME,
    QWEN_MODEL_REVISION,
    RETRIEVAL_DIR,
    sha256,
)
from sra.reranking import MODEL_NAME, MODEL_REVISION

BGE_FILE = "cross_encoder_corpus22_bge_comparison_v1.jsonl"
QWEN_FILE = "cross_encoder_corpus22_qwen_comparison_v1.jsonl"

BGE_SHA256 = "9473e09e1927832daa356580964cb950de68f2b4f92adb7f707f689123562b4c"
QWEN_SHA256 = "68a2b8b4a9b50649f68a37b64189d9644f5ab44708c63d4bba28945ca43ae39c"

SEED = 42
RESAMPLES = 20_000
EXACT_LIMIT = 18

COMPARISONS = (
    ("A", "C"),
    ("B", "D"),
    ("A", "B"),
    ("C", "D"),
)


def reciprocal_rank(rank: int | None, k: int = 10) -> float:
    if rank is not None and rank < 1:
        raise ValueError("Rank must be positive")

    return 1.0 / rank if rank is not None and rank <= k else 0.0


def grouped_totals(
    differences: list[float],
    groups: list[str],
) -> list[tuple[float, int]]:
    grouped: dict[str, list[float]] = defaultdict(list)

    for difference, group in zip(differences, groups, strict=True):
        grouped[group].append(difference)

    return [(sum(values), len(values)) for _, values in sorted(grouped.items())]


def bootstrap_ci(
    totals: list[tuple[float, int]],
) -> list[float]:
    if not totals:
        raise ValueError("Empty bootstrap sample")

    rng = np.random.default_rng(SEED)

    values = np.asarray(totals, dtype=np.float64)

    indices = rng.integers(
        0,
        len(totals),
        size=(RESAMPLES, len(totals)),
    )

    samples = values[indices].sum(axis=1)

    differences = samples[:, 0] / samples[:, 1]

    bounds = np.quantile(differences, [0.025, 0.975])

    return [float(value) for value in bounds]


def sign_flip_test(
    differences: list[float],
) -> dict[str, Any]:
    nonzero = [difference for difference in differences if difference != 0.0]

    observed = abs(sum(nonzero))
    threshold = observed - 1e-12

    if len(nonzero) <= EXACT_LIMIT:
        total = 2 ** len(nonzero)
        extreme = 0

        for signs in product((-1, 1), repeat=len(nonzero)):
            permuted = sum(
                sign * value for sign, value in zip(signs, nonzero, strict=True)
            )

            if abs(permuted) >= threshold:
                extreme += 1

        return {
            "p_value": extreme / total,
            "method": "exact",
            "evaluations": total,
        }

    rng = np.random.default_rng(SEED)

    signs_array = rng.choice(
        [-1, 1],
        size=(RESAMPLES, len(nonzero)),
    )

    null_distribution = signs_array @ np.asarray(nonzero)

    extreme = int(np.count_nonzero(np.abs(null_distribution) >= threshold))

    return {
        "p_value": (extreme + 1) / (RESAMPLES + 1),
        "method": "monte_carlo",
        "evaluations": RESAMPLES,
    }


def hit_comparison(
    before: Sequence[int | None],
    after: Sequence[int | None],
    k: int,
) -> dict[str, Any]:
    before_hits = [rank is not None and rank <= k for rank in before]

    after_hits = [rank is not None and rank <= k for rank in after]

    gained = sum(
        not old and new for old, new in zip(before_hits, after_hits, strict=True)
    )

    lost = sum(
        old and not new for old, new in zip(before_hits, after_hits, strict=True)
    )

    discordant = gained + lost

    p_value = min(
        1.0,
        2
        * sum(comb(discordant, i) for i in range(min(gained, lost) + 1))
        / 2**discordant,
    )

    return {
        "before": sum(before_hits),
        "after": sum(after_hits),
        "gained": gained,
        "lost": lost,
        "delta": (gained - lost) / len(before),
        "mcnemar_p_exact": p_value,
    }


def compare(
    before: list[int | None],
    after: list[int | None],
    paper_ids: list[str],
) -> dict[str, Any]:
    before_rr = [reciprocal_rank(rank) for rank in before]
    after_rr = [reciprocal_rank(rank) for rank in after]

    differences = [new - old for old, new in zip(before_rr, after_rr, strict=True)]

    question_totals = [(difference, 1) for difference in differences]

    paper_totals = grouped_totals(differences, paper_ids)

    before_order = [rank if rank is not None else float("inf") for rank in before]
    after_order = [rank if rank is not None else float("inf") for rank in after]

    improved = sum(
        new < old for old, new in zip(before_order, after_order, strict=True)
    )

    worsened = sum(
        new > old for old, new in zip(before_order, after_order, strict=True)
    )

    return {
        "mrr_before": mean(before_rr),
        "mrr_after": mean(after_rr),
        "delta_mrr": mean(differences),
        "question_bootstrap_ci95": bootstrap_ci(question_totals),
        "paper_cluster_bootstrap_ci95": bootstrap_ci(paper_totals),
        "question_sign_flip": sign_flip_test(differences),
        "paper_cluster_sign_flip": sign_flip_test([total for total, _ in paper_totals]),
        "improved": improved,
        "worsened": worsened,
        "unchanged": len(before) - improved - worsened,
        "hit_metrics": {
            str(k): hit_comparison(before, after, k) for k in (1, 3, 5, 10)
        },
    }


def load_results(
    filename: str,
    expected_sha: str,
    model_name: str,
    revision: str,
) -> dict[str, dict[str, Any]]:
    path = RETRIEVAL_DIR / filename

    if sha256(path) != expected_sha:
        raise ValueError(f"Unexpected result SHA-256: {filename}")

    rows = load_jsonl(path)
    by_id = {row["qa_id"]: row for row in rows}

    if len(rows) != 35 or len(by_id) != 35:
        raise ValueError(f"Unexpected QA count: {filename}")

    for row in rows:
        if (
            row["model_name"] != model_name
            or row["model_revision"] != revision
            or row["candidate_file"] != MODEL_COMPARISON_CANDIDATE_FILE
            or row["candidate_sha256"]
            != CANDIDATE_HASHES[MODEL_COMPARISON_CANDIDATE_FILE]
        ):
            raise ValueError(f"Unexpected experiment metadata: {filename}")

    return by_id


def load_rankings() -> tuple[dict[str, list[int | None]], list[str]]:
    bge = load_results(BGE_FILE, BGE_SHA256, MODEL_NAME, MODEL_REVISION)

    qwen = load_results(QWEN_FILE, QWEN_SHA256, QWEN_MODEL_NAME, QWEN_MODEL_REVISION)

    if bge.keys() != qwen.keys():
        raise ValueError("QA identifiers do not match")

    ranks: dict[str, list[int | None]] = {name: [] for name in ("A", "B", "C", "D")}

    paper_ids: list[str] = []

    for qa_id in sorted(bge):
        old = bge[qa_id]
        new = qwen[qa_id]

        evidence = old["known_evidence_source_id"]

        if evidence != new["known_evidence_source_id"]:
            raise ValueError(f"Evidence mismatch: {qa_id}")

        paper_id, separator, _ = evidence.partition(":paragraph:")

        if not separator or not paper_id:
            raise ValueError(f"Unexpected source identifier: {evidence}")

        paper_ids.append(paper_id)

        if old["arms"]["bm25_10_original"] != new["arms"]["bm25_10_original"]:
            raise ValueError(f"BM25 control mismatch: {qa_id}")

        for arm in (
            "bm25_10_reranked",
            "bm25_large_10_reranked",
            "bm25_qwen_10_reranked",
        ):
            if set(old["arms"][arm]["ranked_source_ids"]) != set(
                new["arms"][arm]["ranked_source_ids"]
            ):
                raise ValueError(f"Candidate pool mismatch: {qa_id}, {arm}")

        ranks["A"].append(old["arms"]["bm25_large_10_reranked"]["known_evidence_rank"])
        ranks["B"].append(old["arms"]["bm25_qwen_10_reranked"]["known_evidence_rank"])
        ranks["C"].append(new["arms"]["bm25_large_10_reranked"]["known_evidence_rank"])
        ranks["D"].append(new["arms"]["bm25_qwen_10_reranked"]["known_evidence_rank"])

    return ranks, paper_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.output is not None and args.output.exists():
        parser.error(f"Output exists: {args.output}")

    ranks, paper_ids = load_rankings()
    report = {
        "n_questions": len(paper_ids),
        "n_evidence_papers": len(set(paper_ids)),
        "seed": SEED,
        "resamples": RESAMPLES,
        "exploratory": True,
        "input_sha256": {
            BGE_FILE: BGE_SHA256,
            QWEN_FILE: QWEN_SHA256,
        },
        "configurations": {
            "A": "BGE encoder + BGE reranker",
            "B": "Qwen encoder + BGE reranker",
            "C": "BGE encoder + Qwen reranker",
            "D": "Qwen encoder + Qwen reranker",
        },
        "comparisons": {
            f"{before}_to_{after}": compare(ranks[before], ranks[after], paper_ids)
            for before, after in COMPARISONS
        },
    }

    output = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )

    print(output)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(output + "\n")

        print(f"\nSaved: {args.output}")
        print(f"SHA-256: {sha256(args.output)}")


if __name__ == "__main__":
    main()
