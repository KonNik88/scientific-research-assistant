"""Minimal paragraph-level BM25 diagnostic."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

DATA_DIR = Path("research/data/qa_pilot")

SOURCE_FILES = (
    "source_paragraphs.jsonl",
    "source_paragraphs_research08_5b.jsonl",
)
QA_FILE = "qa_combined_candidates_v2.jsonl"

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def ranked_indices(
    scores: Sequence[float],
    source_ids: Sequence[str],
) -> list[int]:
    return sorted(
        range(len(source_ids)),
        key=lambda index: (-float(scores[index]), source_ids[index]),
    )


def reciprocal_rank_at_k(rank: int, k: int) -> float:
    return 1.0 / rank if 1 <= rank <= k else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate paragraph-level BM25 retrieval."
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        metavar="FILENAME",
        help="Source JSONL filename; repeat to select multiple files.",
    )
    args = parser.parse_args()

    source_files = args.source_files if args.source_files is not None else SOURCE_FILES

    sources = [
        record
        for filename in source_files
        for record in load_jsonl(DATA_DIR / filename)
    ]

    source_ids = [record["source_id"] for record in sources]

    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Duplicate source_id in the corpus")

    queries = load_jsonl(DATA_DIR / QA_FILE)

    qa_ids = [record["qa_id"] for record in queries]

    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError("Duplicate qa_id")

    missing = {record["source_id"] for record in queries} - set(source_ids)

    if missing:
        raise ValueError(f"QA evidence missing from corpus: {sorted(missing)}")

    # Build the lexical index.
    tokenized_corpus = [tokenize(record["raw_latex"]) for record in sources]

    if any(not tokens for tokens in tokenized_corpus):
        raise ValueError("At least one source paragraph has no tokens")

    bm25 = BM25Okapi(
        tokenized_corpus,
        k1=1.5,
        b=0.75,
        epsilon=0.25,
    )

    # Evaluate known-evidence retrieval for all QA questions.
    source_positions = {source_id: index for index, source_id in enumerate(source_ids)}

    results = []
    per_query: list[dict[str, Any]] = []

    for qa in queries:
        query_tokens = list(dict.fromkeys(tokenize(qa["question"])))

        if not query_tokens:
            raise ValueError(f"Empty query: {qa['qa_id']}")

        scores = bm25.get_scores(query_tokens)

        ranking = ranked_indices(scores, source_ids)

        known_index = source_positions[qa["source_id"]]
        known_rank = ranking.index(known_index) + 1
        known_score = float(scores[known_index])

        results.append((qa["qa_id"], known_rank, known_score))
        per_query.append(
            {
                "qa_id": qa["qa_id"],
                "question": qa["question"],
                "known_evidence_source_id": qa["source_id"],
                "known_evidence_rank": known_rank,
                "known_evidence_score": known_score,
                "verification_status": qa["verification_status"],
                "top_10": [
                    {
                        "rank": rank,
                        "score": float(scores[index]),
                        "source_id": source_ids[index],
                        "paper_id": sources[index]["paper_id"],
                        "source_sha256": sources[index]["source_sha256"],
                    }
                    for rank, index in enumerate(ranking[:10], start=1)
                ],
            }
        )

    n_queries = len(results)

    print(f"Corpus: {len(sources)} | Queries: {n_queries}")

    for k in (1, 3, 5, 10):
        hits = sum(rank <= k for _, rank, _ in results)
        print(f"Known-evidence Hit@{k}: {hits}/{n_queries} ({hits / n_queries:.2%})")

    mrr_at_10 = (
        sum(reciprocal_rank_at_k(rank, 10) for _, rank, _ in results) / n_queries
    )

    print(f"Known-evidence MRR@10: {mrr_at_10:.4f}")

    zero_scores = sum(score == 0 for _, _, score in results)
    print(f"Known evidence with zero BM25 score: {zero_scores}")

    print("\nFive worst known-evidence ranks:")

    for qa_id, rank, score in sorted(
        results, key=lambda result: result[1], reverse=True
    )[:5]:
        print(f"{qa_id}: rank={rank}, score={score:.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            for record in per_query:
                stream.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )

        print(f"Saved: {args.output} ({len(per_query)} queries)")


if __name__ == "__main__":
    main()
