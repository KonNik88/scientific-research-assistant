"""Evaluate equal-weight RRF of BM25 Stop/Stem and BGE Dense retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
    ranked_indices,
    reciprocal_rank_at_k,
)
from research.spikes.bm25_preprocessing_experiment import preprocess

RETRIEVAL_DIR = Path("research/data/retrieval")
RRF_K = 60
INPUT_HASHES = {
    "bm25_preprocessing_v1.jsonl": (
        "d36ac713bfdf6dbd3f25d6529a7888a71c8cfa9e06d1874e4a30bbe7d8adf833"
    ),
    "dense_baseline_v1.jsonl": (
        "67641c867ed00f6692465c73445d0460a990c07f25a5dff220bcedbfe3d85114"
    ),
    "bm25_preprocessing_corpus22_v1.jsonl": (
        "59029d0e17ca5af0603b04e5e49e04282ecd71afa3936d7b37e7b69c2c1cdbd3"
    ),
    "dense_corpus22_small_v1.jsonl": (
        "c9b3528476191b606bd2e94692ac27c90836d43717ff44b8f43b1fa9b4c678d6"
    ),
    "dense_corpus22_large_v1.jsonl": (
        "26a59096edb070c6fcffa233f753c4799ac4d61e2e51dca3942746b77a41f13d"
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rrf_ranked_ids(
    bm25_ids: list[str], dense_ids: list[str], k: int = RRF_K
) -> tuple[list[str], dict[str, float]]:
    """Fuse two complete permutations; tie-break on source_id."""
    if k <= 0 or len(bm25_ids) != len(dense_ids):
        raise ValueError("Invalid RRF k or incompatible ranking lengths")
    if len(set(bm25_ids)) != len(bm25_ids) or set(bm25_ids) != set(dense_ids):
        raise ValueError("RRF rankings must be permutations of the same source IDs")
    if len(set(dense_ids)) != len(dense_ids):
        raise ValueError("Duplicate source IDs in dense ranking")

    bm25_ranks = {source_id: i for i, source_id in enumerate(bm25_ids, 1)}
    dense_ranks = {source_id: i for i, source_id in enumerate(dense_ids, 1)}
    scores = {
        source_id: 1.0 / (k + bm25_ranks[source_id])
        + 1.0 / (k + dense_ranks[source_id])
        for source_id in bm25_ids
    }
    ranked = sorted(scores, key=lambda source_id: (-scores[source_id], source_id))
    return ranked, scores


def metrics(ranks: list[int]) -> tuple[dict[int, int], float]:
    hits = {k: sum(rank <= k for rank in ranks) for k in (1, 3, 5, 10)}
    mrr = sum(reciprocal_rank_at_k(rank, 10) for rank in ranks) / len(ranks)
    return hits, mrr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        metavar="FILENAME",
        help="Source JSONL filename; repeat to select multiple files.",
    )
    parser.add_argument(
        "--bm25-file",
        default="bm25_preprocessing_v1.jsonl",
        help="Saved BM25 preprocessing results.",
    )
    parser.add_argument(
        "--dense-file",
        default="dense_baseline_v1.jsonl",
        help="Saved dense retrieval results.",
    )
    args = parser.parse_args()
    output: Path = args.output
    if output.exists():
        parser.error(f"Output already exists (refusing overwrite): {output}")

    for filename in (args.bm25_file, args.dense_file):
        expected_hash = INPUT_HASHES.get(filename)
        if expected_hash is None:
            raise ValueError(f"No pinned SHA-256 for input: {filename}")

        actual_hash = sha256_file(RETRIEVAL_DIR / filename)
        if actual_hash != expected_hash:
            raise ValueError(f"Input SHA-256 mismatch for {filename}: {actual_hash}")

    source_files = args.source_files if args.source_files is not None else SOURCE_FILES

    sources = [
        row for filename in source_files for row in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    source_ids = [row["source_id"] for row in sources]
    qa_ids = [row["qa_id"] for row in questions]
    if not sources or len(questions) != 35:
        raise ValueError("Unexpected corpus or question count")

    if tuple(source_files) == SOURCE_FILES and len(sources) != 482:
        raise ValueError("Unexpected default corpus count")

    if len(set(source_ids)) != len(source_ids) or len(set(qa_ids)) != len(qa_ids):
        raise ValueError("Duplicate source or QA IDs")
    source_positions = {source_id: i for i, source_id in enumerate(source_ids)}
    if any(row["source_id"] not in source_positions for row in questions):
        raise ValueError("QA refers to a source missing from the corpus")

    bm25_rows = load_jsonl(RETRIEVAL_DIR / args.bm25_file)
    dense_rows = load_jsonl(RETRIEVAL_DIR / args.dense_file)
    bm25_saved = {row["qa_id"]: row for row in bm25_rows}
    dense_saved = {row["qa_id"]: row for row in dense_rows}
    if (
        len(bm25_saved) != 35
        or len(dense_saved) != 35
        or set(bm25_saved) != set(qa_ids)
        or set(dense_saved) != set(qa_ids)
    ):
        raise ValueError("Stored experiment QA IDs do not match")

    corpus = [preprocess(row["raw_latex"], "stop_stem") for row in sources]
    bm25 = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)
    rows = []
    per_method: dict[str, list[int]] = {"bm25": [], "dense": [], "rrf": []}
    improved = worsened = 0

    for qa in questions:
        qa_id = qa["qa_id"]
        evidence_id = qa["source_id"]
        evidence_index = source_positions[evidence_id]
        query = list(dict.fromkeys(preprocess(qa["question"], "stop_stem")))
        if not query:
            raise ValueError(f"Empty query: {qa_id}")

        bm25_scores = bm25.get_scores(query)
        bm25_indices = ranked_indices(bm25_scores, source_ids)
        bm25_order = [source_ids[i] for i in bm25_indices]
        bm25_rank = bm25_order.index(evidence_id) + 1
        saved_bm25 = bm25_saved[qa_id]
        saved_bm25_result = saved_bm25["results"]["stop_stem"]
        if (
            saved_bm25["known_evidence_source_id"] != evidence_id
            or (bm25_rank != saved_bm25_result["rank"])
            or not math.isclose(
                float(bm25_scores[evidence_index]),
                saved_bm25_result["score"],
                rel_tol=1e-9,
                abs_tol=1e-8,
            )
        ):
            raise ValueError(f"BM25 baseline mismatch for {qa_id}")

        dense_row = dense_saved[qa_id]
        if dense_row["question"] != qa["question"]:
            raise ValueError(f"Dense question mismatch for {qa_id}")
        dense_order = dense_row["ranked_source_ids"]
        if dense_row["known_evidence_source_id"] != evidence_id:
            raise ValueError(f"Dense evidence mismatch for {qa_id}")
        fused_order, fused_scores = rrf_ranked_ids(bm25_order, dense_order, k=RRF_K)
        dense_rank = dense_order.index(evidence_id) + 1
        if dense_rank != dense_row["known_evidence_rank"]:
            raise ValueError(f"Dense rank mismatch for {qa_id}")
        fused_rank = fused_order.index(evidence_id) + 1

        per_method["bm25"].append(bm25_rank)
        per_method["dense"].append(dense_rank)
        per_method["rrf"].append(fused_rank)
        improved += fused_rank < bm25_rank
        worsened += fused_rank > bm25_rank
        rows.append(
            {
                "qa_id": qa_id,
                "question": qa["question"],
                "known_evidence_source_id": evidence_id,
                "known_evidence_rank": fused_rank,
                "known_evidence_score": fused_scores[evidence_id],
                "bm25_known_evidence_rank": bm25_rank,
                "dense_known_evidence_rank": dense_rank,
                "verification_status": qa["verification_status"],
                "rrf_k": RRF_K,
                "dense_model_name": dense_row["model_name"],
                "dense_model_revision": dense_row["model_revision"],
                "top_10": [
                    {
                        "rank": rank,
                        "source_id": source_id,
                        "paper_id": sources[source_positions[source_id]]["paper_id"],
                        "source_sha256": sources[source_positions[source_id]][
                            "source_sha256"
                        ],
                        "rrf_score": fused_scores[source_id],
                    }
                    for rank, source_id in enumerate(fused_order[:10], 1)
                ],
                "ranked_source_ids": fused_order,
            }
        )

    print(
        f"Verified: {len(sources)} sources, {len(questions)} QA, both saved baselines"
    )
    print(f"RRF k={RRF_K}, equal weights, complete rankings")
    for name, ranks in per_method.items():
        hits, mrr = metrics(ranks)
        print(f"\n=== {name.upper()} ===")
        for k, count in hits.items():
            print(f"Hit@{k}: {count}/35 ({count / 35:.2%})")
        print(f"MRR@10: {mrr:.4f}")
    print(
        f"\nRRF vs BM25: improved={improved}, worsened={worsened}, "
        f"unchanged={35 - improved - worsened}"
    )

    if (
        tuple(source_files) == SOURCE_FILES
        and args.bm25_file == "bm25_preprocessing_v1.jsonl"
        and args.dense_file == "dense_baseline_v1.jsonl"
    ):
        rrf_hits, rrf_mrr = metrics(per_method["rrf"])
        if rrf_hits != {1: 22, 3: 30, 5: 32, 10: 34} or not math.isclose(
            rrf_mrr, 0.7425, abs_tol=0.00005
        ):
            raise ValueError("RRF v1 does not reproduce the diagnostic run")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    reloaded = load_jsonl(output)
    if len(reloaded) != 35 or [r["qa_id"] for r in reloaded] != qa_ids:
        raise ValueError("Output JSONL readback failed")
    print(f"\nSaved: {output}")
    print(f"SHA-256: {sha256_file(output)}")
    print("Readback: PASSED")


if __name__ == "__main__":
    main()
