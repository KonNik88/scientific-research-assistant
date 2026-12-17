"""Diagnose known-evidence coverage from unions of saved retrieval rankings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
    ranked_indices,
)
from research.spikes.bm25_preprocessing_experiment import preprocess

RETRIEVAL_DIR = Path("research/data/retrieval")
EXPECTED_HASHES = {
    "bm25_preprocessing_v1.jsonl": (
        "d36ac713bfdf6dbd3f25d6529a7888a71c8cfa9e06d1874e4a30bbe7d8adf833"
    ),
    "dense_baseline_v1.jsonl": (
        "67641c867ed00f6692465c73445d0460a990c07f25a5dff220bcedbfe3d85114"
    ),
    "dense_large_v1.jsonl": (
        "c852713ef00c8d7646911f9d052960a185e12ac82edee803d36050bd687ea0f1"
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
    "dense_corpus22_qwen_v1.jsonl": (
        "9d55ea0e6234e0cb713d9374ef6f907dfb01c0baf81ecdffbcc6525f2bd5c7f2"
    ),
}
METHODS = {
    "bm25": ("bm25",),
    "bge_small": ("small",),
    "bge_large": ("large",),
    "bm25_small": ("bm25", "small"),
    "bm25_large": ("bm25", "large"),
    "bm25_small_large": ("bm25", "small", "large"),
}
K_VALUES = (3, 5, 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_by_qa(
    path: Path,
    expected_qa_ids: set[str],
) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(path)
    result = {row["qa_id"]: row for row in rows}
    if len(result) != len(rows) or set(result) != expected_qa_ids:
        raise ValueError(f"Invalid QA set or duplicates in {path}")
    return result


def ordered_union(
    orders: dict[str, list[str]], names: tuple[str, ...], k: int
) -> list[str]:
    return list(
        dict.fromkeys(source_id for name in names for source_id in orders[name][:k])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Optional non-overwriting JSONL export"
    )
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        metavar="FILENAME",
    )
    parser.add_argument(
        "--bm25-file",
        default="bm25_preprocessing_v1.jsonl",
    )
    parser.add_argument(
        "--small-file",
        default="dense_baseline_v1.jsonl",
    )
    parser.add_argument(
        "--large-file",
        default="dense_large_v1.jsonl",
    )
    parser.add_argument(
        "--qwen-file",
        choices=("dense_corpus22_qwen_v1.jsonl",),
        help="Optional pinned Qwen dense rankings",
    )
    parser.add_argument(
        "--include-top20",
        action="store_true",
        help="Additionally evaluate candidate pools at depth 20.",
    )
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    source_files = args.source_files if args.source_files is not None else SOURCE_FILES
    k_values = (*K_VALUES, 20) if args.include_top20 else K_VALUES

    dense_files = {
        "small": args.small_file,
        "large": args.large_file,
    }

    methods = METHODS.copy()

    if args.qwen_file is not None:
        dense_files["qwen"] = args.qwen_file
        methods.update(
            {
                "qwen": ("qwen",),
                "bm25_qwen": ("bm25", "qwen"),
            }
        )

    for filename in (args.bm25_file, *dense_files.values()):
        expected = EXPECTED_HASHES.get(filename)
        if expected is None:
            raise ValueError(f"No pinned SHA-256 for input: {filename}")
        actual = sha256(RETRIEVAL_DIR / filename)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {filename}: {actual}")

    sources = [
        row for filename in source_files for row in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    source_ids = [row["source_id"] for row in sources]
    qa_ids = [qa["qa_id"] for qa in questions]
    if len(source_ids) < max(k_values):
        raise ValueError("Corpus is smaller than candidate depth")

    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate source_id")

    if tuple(source_files) == SOURCE_FILES and len(source_ids) != 482:
        raise ValueError("Unexpected default corpus count")
    if len(qa_ids) != 35 or len(set(qa_ids)) != 35:
        raise ValueError("Unexpected QA count or duplicate qa_id")
    source_id_set = set(source_ids)
    qa_id_set = set(qa_ids)
    source_positions = {source_id: pos for pos, source_id in enumerate(source_ids)}

    bm25_saved = rows_by_qa(RETRIEVAL_DIR / args.bm25_file, qa_id_set)

    dense_saved = {
        name: rows_by_qa(RETRIEVAL_DIR / filename, qa_id_set)
        for name, filename in dense_files.items()
    }

    corpus = [preprocess(row["raw_latex"], "stop_stem") for row in sources]
    bm25 = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)

    coverage: dict[tuple[str, int], int] = {
        (method, k): 0 for method in methods for k in k_values
    }
    sizes: dict[tuple[str, int], list[int]] = {
        (method, k): [] for method in methods for k in k_values
    }
    rescued: dict[tuple[str, int], list[str]] = {
        (method, k): [] for method in methods for k in k_values
    }
    export_rows = []

    for qa in questions:
        qa_id = qa["qa_id"]
        evidence_id = qa["source_id"]
        if evidence_id not in source_positions:
            raise ValueError(f"Unknown evidence for {qa_id}: {evidence_id}")

        tokens = list(dict.fromkeys(preprocess(qa["question"], "stop_stem")))
        if not tokens:
            raise ValueError(f"Empty preprocessed question: {qa_id}")
        scores = bm25.get_scores(tokens)
        bm25_order = [source_ids[i] for i in ranked_indices(scores, source_ids)]
        bm25_row = bm25_saved[qa_id]
        bm25_rank = bm25_order.index(evidence_id) + 1
        if (
            bm25_row["known_evidence_source_id"] != evidence_id
            or (bm25_row["results"]["stop_stem"]["rank"] != bm25_rank)
            or not math.isclose(
                float(scores[source_positions[evidence_id]]),
                bm25_row["results"]["stop_stem"]["score"],
                rel_tol=1e-9,
                abs_tol=1e-8,
            )
        ):
            raise ValueError(f"BM25 baseline mismatch: {qa_id}")

        orders = {"bm25": bm25_order}
        for name, saved in dense_saved.items():
            row = saved[qa_id]
            order = row["ranked_source_ids"]
            if (
                row["known_evidence_source_id"] != evidence_id
                or row["question"] != qa["question"]
                or len(order) != len(source_ids)
                or len(set(order)) != len(source_ids)
                or set(order) != source_id_set
                or order.index(evidence_id) + 1 != row["known_evidence_rank"]
            ):
                raise ValueError(f"Invalid {name} ranking for {qa_id}")
            orders[name] = order

        candidates_by_k: dict[str, dict[str, list[str]]] = {}
        for method, members in methods.items():
            candidates_by_k[method] = {}
            for k in k_values:
                candidate_ids = ordered_union(orders, members, k)
                candidates_by_k[method][str(k)] = candidate_ids
                hit = evidence_id in candidate_ids
                coverage[(method, k)] += hit
                sizes[(method, k)].append(len(candidate_ids))
                if hit and evidence_id not in bm25_order[:k]:
                    rescued[(method, k)].append(qa_id)

        export_rows.append(
            {
                "qa_id": qa_id,
                "known_evidence_source_id": evidence_id,
                "source_sha256": sources[source_positions[evidence_id]][
                    "source_sha256"
                ],
                "known_evidence_rank": {
                    name: order.index(evidence_id) + 1 for name, order in orders.items()
                },
                "candidate_source_ids_by_k": candidates_by_k,
            }
        )

    print(
        f"Verified: {len(sources)} paragraphs, "
        f"{len(questions)} QA, "
        f"{len(dense_saved) + 1} frozen retrieval baselines"
    )
    print("Candidate identity: exact source_id; BM25-first union order")
    print("Coverage: one known evidence per QA, not exhaustive relevance gold.\n")
    for k in k_values:
        print(f"=== TOP-{k} CANDIDATE UNION ===")
        print("method                hits/35   avg candidates   min-max   rescues")
        for method in methods:
            c = coverage[(method, k)]
            n = sizes[(method, k)]
            gain = rescued[(method, k)]
            print(
                f"{method:21s} {c:2d}/35       {mean(n):5.2f}        "
                f"{min(n):2d}-{max(n):2d}       {len(gain)}"
            )
        for method, members in methods.items():
            if len(members) > 1 and members[0] == "bm25":
                print(f"Rescued by {method}: {sorted(rescued[(method, k)])}")
        print()

    if (
        tuple(source_files) == SOURCE_FILES
        and args.bm25_file == "bm25_preprocessing_v1.jsonl"
        and args.small_file == "dense_baseline_v1.jsonl"
        and args.large_file == "dense_large_v1.jsonl"
        and (
            coverage[("bm25", 10)] != 34
            or coverage[("bge_small", 10)] != 32
            or coverage[("bge_large", 10)] != 31
            or coverage[("bm25_large", 10)] != 35
        )
    ):
        raise ValueError("Pilot coverage does not match verified evidence ranks")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            for row in export_rows:
                file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        loaded = load_jsonl(args.output)
        if len(loaded) != len(export_rows) or ([r["qa_id"] for r in loaded] != qa_ids):
            raise ValueError("Output readback failed")
        print(f"Saved: {args.output}\nSHA-256: {sha256(args.output)}\nReadback: PASSED")
    else:
        print("Diagnostic completed: no files written")


if __name__ == "__main__":
    main()
