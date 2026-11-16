"""Diagnostic evidence reranking of BM25 and BM25+BGE-large candidates.

Run from repository root:
    uv run --locked python -m research.spikes.cross_encoder_rerank_diagnostic \
        --output research/data/retrieval/cross_encoder_rerank_v1.jsonl

The known evidence is used ONLY for evaluation, never for candidate selection
or score computation. Candidate lists are frozen from candidate_union_v1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import numpy as np
import torch
from huggingface_hub import model_info
from sentence_transformers import CrossEncoder

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
)

RETRIEVAL_DIR = Path("research/data/retrieval")
CANDIDATE_FILE = RETRIEVAL_DIR / "candidate_union_v1.jsonl"
CANDIDATE_SHA256 = "594163aca2fb69db690f4265de784b22d4dc73d4b2151c166711c37209646a4f"
MODEL_NAME = "BAAI/bge-reranker-base"
MAX_LENGTH = 512
BATCH_SIZE = 4
CANDIDATE_K = 10  # Depth for EACH first-stage retriever
ARMS = {
    "bm25": "bm25",
    "bm25_large": "bm25_large",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_or_none(ordered: list[str], evidence_id: str) -> int | None:
    return ordered.index(evidence_id) + 1 if evidence_id in ordered else None


def describe(ranks: list[int | None], name: str) -> None:
    n = len(ranks)
    print(f"\n=== {name.upper()} ===")
    for k in (1, 3, 5, 10):
        count = sum(rank is not None and rank <= k for rank in ranks)
        print(f"Hit@{k}: {count}/{n} ({count / n:.2%})")
    mrr = mean(1.0 / rank if rank is not None and rank <= 10 else 0.0 for rank in ranks)
    print(f"MRR@10: {mrr:.4f}")


def rank_by_score(
    source_ids: list[str],
    scores_by_id: dict[str, float],
) -> list[str]:
    return sorted(
        source_ids,
        key=lambda source_id: (
            -scores_by_id[source_id],
            source_id,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional, must not exist")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--revision", help="Optional fixed Hugging Face commit SHA for repeat runs"
    )
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output exists; refusing overwrite: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable")
    actual = sha256(CANDIDATE_FILE)
    if actual != CANDIDATE_SHA256:
        raise ValueError(f"Candidate Union SHA-256 mismatch: {actual}")

    sources = [
        source
        for filename in SOURCE_FILES
        for source in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    candidates = load_jsonl(CANDIDATE_FILE)
    sources_by_id = {row["source_id"]: row for row in sources}
    questions_by_id = {row["qa_id"]: row for row in questions}
    candidates_by_id = {row["qa_id"]: row for row in candidates}
    if (
        len(sources) != 482
        or len(sources_by_id) != 482
        or len(questions) != 35
        or len(questions_by_id) != 35
        or len(candidates) != 35
        or len(candidates_by_id) != 35
        or set(questions_by_id) != set(candidates_by_id)
    ):
        raise ValueError("Unexpected source/QA counts or duplicated identifiers")

    revision = args.revision or model_info(MODEL_NAME).sha
    if revision is None or len(revision) != 40:
        raise ValueError("Could not resolve a Hugging Face model commit")
    model = CrossEncoder(
        MODEL_NAME, revision=revision, device=args.device, max_length=MAX_LENGTH
    )
    print(f"Model: {MODEL_NAME}@{revision}")
    print(f"Device: {args.device}, max pair length: {MAX_LENGTH}")
    print(f"Candidates: BM25 top-{CANDIDATE_K} vs BM25 + BGE-large top-{CANDIDATE_K}")

    # One score for every unique union candidate. BM25-only reranking reuses
    # exactly the same scores for its subset, avoiding separate model calls.
    rows: list[dict[str, Any]] = []
    ranks: dict[str, list[int | None]] = {
        "bm25_original": [],
        "bm25_reranked": [],
        "union_reranked": [],
    }
    truncated_count = 0
    truncated_qa_ids: set[str] = set()
    elapsed = 0.0

    for question in questions:
        qa_id = question["qa_id"]
        evidence = question["source_id"]
        item = candidates_by_id[qa_id]
        if evidence != item["known_evidence_source_id"]:
            raise ValueError(f"Known evidence mismatch: {qa_id}")
        by_k = item["candidate_source_ids_by_k"]
        bm25_ids = by_k["bm25"][str(CANDIDATE_K)]
        union_ids = by_k["bm25_large"][str(CANDIDATE_K)]
        if (
            len(bm25_ids) != CANDIDATE_K
            or len(set(union_ids)) != len(union_ids)
            or union_ids[:CANDIDATE_K] != bm25_ids
            or not set(union_ids) <= set(sources_by_id)
        ):
            raise ValueError(f"Invalid candidate lists: {qa_id}")
        pairs = [
            (question["question"], sources_by_id[source_id]["raw_latex"])
            for source_id in union_ids
        ]
        # Count model-tokenizer truncation at the *pair* level, not per passage.
        for query, passage in pairs:
            length = len(
                model.tokenizer(
                    query, passage, add_special_tokens=True, truncation=False
                )["input_ids"]
            )
            if length > MAX_LENGTH:
                truncated_count += 1
                truncated_qa_ids.add(qa_id)
        start = perf_counter()
        scores = np.asarray(
            model.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        ).reshape(-1)
        elapsed += perf_counter() - start
        if len(scores) != len(union_ids) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid CrossEncoder scores: {qa_id}")
        score_by_id = dict(zip(union_ids, map(float, scores), strict=True))

        bm25_new = rank_by_score(bm25_ids, score_by_id)
        union_new = rank_by_score(union_ids, score_by_id)
        bm25_rank = rank_or_none(bm25_ids, evidence)
        bm25_new_rank = rank_or_none(bm25_new, evidence)
        union_rank = rank_or_none(union_new, evidence)
        ranks["bm25_original"].append(bm25_rank)
        ranks["bm25_reranked"].append(bm25_new_rank)
        ranks["union_reranked"].append(union_rank)
        rows.append(
            {
                "qa_id": qa_id,
                "known_evidence_source_id": evidence,
                "model_name": MODEL_NAME,
                "model_revision": revision,
                "candidate_depth_per_retriever": CANDIDATE_K,
                "arms": {
                    "bm25_original": {
                        "known_evidence_rank": bm25_rank,
                        "ranked_source_ids": bm25_ids,
                    },
                    "bm25_reranked": {
                        "known_evidence_rank": bm25_new_rank,
                        "ranked_source_ids": bm25_new,
                    },
                    "union_reranked": {
                        "known_evidence_rank": union_rank,
                        "ranked_source_ids": union_new,
                    },
                },
                "candidate_scores": [
                    {"source_id": sid, "score": score_by_id[sid]} for sid in union_new
                ],
            }
        )

    print(f"Verified: {len(sources)} sources, {len(questions)} QA")
    print("Candidate Union input SHA-256: MATCH")
    print(f"Total inference time (excluding tokenization): {elapsed:.2f}s")
    print(f"Pairs longer than {MAX_LENGTH} tokens: {truncated_count}")
    print(f"QA with truncated pairs: {sorted(truncated_qa_ids)}")
    print("One known evidence per QA; not exhaustive relevance annotations")
    for label, values in ranks.items():
        describe(values, label)

    print("\n=== PER-QUESTION EVIDENCE RANKS ===")
    for row in rows:
        arm_ranks = row["arms"]
        print(
            row["qa_id"],
            arm_ranks["bm25_original"]["known_evidence_rank"],
            arm_ranks["bm25_reranked"]["known_evidence_rank"],
            arm_ranks["union_reranked"]["known_evidence_rank"],
            sep=" | ",
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        readback = load_jsonl(args.output)
        if len(readback) != len(rows) or [row["qa_id"] for row in readback] != [
            row["qa_id"] for row in rows
        ]:
            raise ValueError("Output readback failed")
        print(f"\nSaved: {args.output}")
        print(f"SHA-256: {sha256(args.output)}")
        print("Readback: PASSED")
    else:
        print("\nDiagnostic finished: no files written")


if __name__ == "__main__":
    main()
