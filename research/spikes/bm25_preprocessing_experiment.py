"""Compare lexical preprocessing variants for known-evidence BM25 retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import snowballstemmer  # type: ignore[import-untyped]
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
    ranked_indices,
    reciprocal_rank_at_k,
    tokenize,
)

STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "with",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "that",
        "this",
        "these",
        "those",
    }
)

STEMMER = snowballstemmer.stemmer("english")
MODES = ("baseline", "stop", "stem", "stop_stem")


def preprocess(text: str, mode: str) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    tokens = tokenize(text)

    if mode in ("stop", "stop_stem"):
        tokens = [token for token in tokens if token not in STOP_WORDS]

    if mode in ("stem", "stop_stem"):
        tokens = [
            STEMMER.stemWord(token) if token.isalpha() else token for token in tokens
        ]

    return tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        metavar="FILENAME",
        help="Source JSONL filename; repeat to select multiple files.",
    )
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=DATA_DIR.parent / "retrieval" / "bm25_baseline_v1.jsonl",
        help="Saved raw BM25 results for the selected corpus.",
    )
    args = parser.parse_args()

    source_files = args.source_files if args.source_files is not None else SOURCE_FILES

    sources = [
        record
        for filename in source_files
        for record in load_jsonl(DATA_DIR / filename)
    ]
    queries = load_jsonl(DATA_DIR / QA_FILE)

    source_ids = [source["source_id"] for source in sources]
    assert len(source_ids) == len(set(source_ids))

    source_positions = {source_id: index for index, source_id in enumerate(source_ids)}
    assert all(qa["source_id"] in source_positions for qa in queries)

    results: dict[str, dict[str, tuple[int, float]]] = {}

    for mode in MODES:
        corpus = [preprocess(source["raw_latex"], mode) for source in sources]

        model = BM25Okapi(
            corpus,
            k1=1.5,
            b=0.75,
            epsilon=0.25,
        )

        mode_results: dict[str, tuple[int, float]] = {}

        for qa in queries:
            query_tokens = list(dict.fromkeys(preprocess(qa["question"], mode)))
            if not query_tokens:
                raise ValueError(f"Empty query: {qa['qa_id']}")

            scores = model.get_scores(query_tokens)
            ranking = ranked_indices(scores, source_ids)

            known_index = source_positions[qa["source_id"]]
            rank = ranking.index(known_index) + 1
            score = float(scores[known_index])

            mode_results[qa["qa_id"]] = (rank, score)

        results[mode] = mode_results

        ranks = [rank for rank, _ in mode_results.values()]
        n = len(ranks)

        print(f"\n=== {mode.upper()} ===")
        print("Empty documents:", sum(not tokens for tokens in corpus))
        print(
            "Nonpositive known-evidence scores:",
            sum(score <= 0 for _, score in mode_results.values()),
        )

        for k in (1, 3, 5, 10):
            hits = sum(rank <= k for rank in ranks)
            print(f"Hit@{k}: {hits}/{n} ({hits / n:.2%})")

        mrr = sum(reciprocal_rank_at_k(rank, 10) for rank in ranks) / n
        print(f"MRR@10: {mrr:.4f}")

    saved_baseline = {
        record["qa_id"]: record for record in load_jsonl(args.baseline_file)
    }

    if set(saved_baseline) != set(results["baseline"]):
        raise ValueError("Baseline QA identifiers do not match")

    for qa_id, (rank, _) in results["baseline"].items():
        if rank != saved_baseline[qa_id]["known_evidence_rank"]:
            raise ValueError(f"Baseline rank mismatch: {qa_id}")

    print("\n=== RANK CHANGES ===")
    for qa in queries:
        qa_id = qa["qa_id"]
        ranks = [results[mode][qa_id][0] for mode in MODES]
        if len(set(ranks)) > 1:
            print(f"{qa_id}: {ranks}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            for qa in queries:
                qa_id = qa["qa_id"]
                record = {
                    "qa_id": qa_id,
                    "known_evidence_source_id": qa["source_id"],
                    "results": {
                        mode: {
                            "rank": results[mode][qa_id][0],
                            "score": results[mode][qa_id][1],
                        }
                        for mode in MODES
                    },
                }
                stream.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )

        print(f"\nSaved: {args.output} ({len(queries)} queries)")


if __name__ == "__main__":
    main()
