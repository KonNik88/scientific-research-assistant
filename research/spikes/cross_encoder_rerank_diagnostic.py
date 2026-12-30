"""Rerank frozen lexical and hybrid candidate pools with a cross-encoder.

Known evidence is used only for evaluation and input validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import torch
from huggingface_hub import model_info
from sentence_transformers import CrossEncoder

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
)
from sra.reranking import BATCH_SIZE, MAX_LENGTH, MODEL_NAME, predict_scores

QWEN_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
QWEN_MODEL_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
QWEN_QUERY_PROMPT = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

RETRIEVAL_DIR = Path("research/data/retrieval")
CANDIDATE_FILE = RETRIEVAL_DIR / "candidate_union_v1.jsonl"
MODEL_COMPARISON_CANDIDATE_FILE = "candidate_union_corpus22_qwen_v1.jsonl"
CANDIDATE_SHA256 = "594163aca2fb69db690f4265de784b22d4dc73d4b2151c166711c37209646a4f"
CANDIDATE_HASHES = {
    CANDIDATE_FILE.name: CANDIDATE_SHA256,
    "candidate_union_corpus22_v1.jsonl": (
        "ba83aa54d9a38c329c09075b44f86ac8dcc0fe4388e7fe70b8756e83972f2297"
    ),
    MODEL_COMPARISON_CANDIDATE_FILE: (
        "7bad2524c34350995c7ede87ca9de976eb8e277f2377468dad1cff4d1c6f52a6"
    ),
}
CANDIDATE_K = 10  # Depth for EACH first-stage retriever
# Each arm specifies a candidate method, per-retriever depth and reranking flag.
ARMS = {
    "bm25_original": ("bm25", CANDIDATE_K, False),
    "bm25_reranked": ("bm25", CANDIDATE_K, True),
    "union_reranked": ("bm25_large", CANDIDATE_K, True),
}
EXPANDED_ARMS = {
    f"{method}_{k}_{suffix}": (method, k, rerank)
    for k in (10, 20)
    for method, suffix, rerank in (
        ("bm25", "original", False),
        ("bm25", "reranked", True),
        ("bm25_small", "reranked", True),
        ("bm25_large", "reranked", True),
    )
}
MODEL_COMPARISON_ARMS = {
    "bm25_10_original": ("bm25", 10, False),
    "bm25_10_reranked": ("bm25", 10, True),
    "bm25_large_10_reranked": ("bm25_large", 10, True),
    "bm25_qwen_10_reranked": ("bm25_qwen", 10, True),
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


def qwen_pair_lengths(
    model: CrossEncoder,
    pairs: list[tuple[str, str]],
) -> list[int]:
    """Measure full formatted Qwen inputs and verify the inference length limit."""
    full = model.preprocess(
        pairs,
        prompt=QWEN_QUERY_PROMPT,
        processing_kwargs={"text": {"truncation": False}},
    )
    limited = model.preprocess(
        pairs,
        prompt=QWEN_QUERY_PROMPT,
    )

    lengths = [int(value) for value in full["attention_mask"].sum(dim=1).tolist()]
    limited_lengths = [
        int(value) for value in limited["attention_mask"].sum(dim=1).tolist()
    ]

    if len(lengths) != len(pairs) or limited_lengths != [
        min(length, MAX_LENGTH) for length in lengths
    ]:
        raise ValueError("Unexpected Qwen preprocessing lengths")

    return lengths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional, must not exist")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", choices=("bge", "qwen"), default="bge")
    parser.add_argument(
        "--revision", help="Optional fixed Hugging Face commit SHA for repeat runs"
    )
    parser.add_argument(
        "--source-file", action="append", dest="source_files", metavar="FILENAME"
    )
    parser.add_argument(
        "--candidate-file", choices=tuple(CANDIDATE_HASHES), default=CANDIDATE_FILE.name
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Evaluate BM25 and both hybrid pools at depths 10 and 20.",
    )
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output exists; refusing overwrite: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable")
    candidate_file = RETRIEVAL_DIR / args.candidate_file
    actual = sha256(candidate_file)
    if actual != CANDIDATE_HASHES[args.candidate_file]:
        raise ValueError(f"Candidate Union SHA-256 mismatch: {actual}")

    source_files = args.source_files if args.source_files is not None else SOURCE_FILES

    is_model_comparison = args.candidate_file == MODEL_COMPARISON_CANDIDATE_FILE
    is_qwen = args.model == "qwen"

    if is_qwen and not is_model_comparison:
        parser.error("Qwen reranking requires the model comparison candidate file")

    if is_model_comparison:
        if args.expanded:
            parser.error("Model comparison uses candidate depth 10 only")

        arms = MODEL_COMPARISON_ARMS
    else:
        arms = EXPANDED_ARMS if args.expanded else ARMS

        if args.expanded and args.candidate_file == CANDIDATE_FILE.name:
            parser.error("Expanded experiment requires a candidate file with depth 20")

    expected_count = 482 if args.candidate_file == CANDIDATE_FILE.name else 1403

    sources = [
        source
        for filename in source_files
        for source in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    candidates = load_jsonl(candidate_file)
    sources_by_id = {row["source_id"]: row for row in sources}
    questions_by_id = {row["qa_id"]: row for row in questions}
    candidates_by_id = {row["qa_id"]: row for row in candidates}
    if (
        len(sources) != expected_count
        or len(sources_by_id) != len(sources)
        or len(questions) != 35
        or len(questions_by_id) != 35
        or len(candidates) != 35
        or len(candidates_by_id) != 35
        or set(questions_by_id) != set(candidates_by_id)
    ):
        raise ValueError("Unexpected source/QA counts or duplicated identifiers")

    model_name = QWEN_MODEL_NAME if is_qwen else MODEL_NAME
    revision = args.revision or (
        QWEN_MODEL_REVISION if is_qwen else model_info(model_name).sha
    )

    if revision is None or len(revision) != 40:
        raise ValueError("Could not resolve a Hugging Face model commit")

    if is_qwen:
        model = CrossEncoder(
            model_name,
            revision=revision,
            device=args.device,
            max_length=MAX_LENGTH,
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float32},
        )

        if (
            model.prompts.get("query") != QWEN_QUERY_PROMPT
            or model.default_prompt_name != "query"
            or model.max_seq_length != MAX_LENGTH
            or next(model.parameters()).dtype != torch.float32
        ):
            raise ValueError("Unexpected Qwen model configuration")

        # Guard against accidentally measuring already-truncated inputs.
        probe = [
            (
                "What is normalization?",
                "Neural network normalization. " * 300,
            )
        ]

        if qwen_pair_lengths(model, probe)[0] <= MAX_LENGTH:
            raise ValueError("Qwen full-length diagnostic did not disable truncation")
    else:
        model = CrossEncoder(
            model_name,
            revision=revision,
            device=args.device,
            max_length=MAX_LENGTH,
        )

    print(f"Model: {model_name}@{revision}")
    print(f"Parameter dtype: {next(model.parameters()).dtype}")
    print(f"Batch size: {BATCH_SIZE}")

    if is_qwen:
        print(f"Query instruction: {QWEN_QUERY_PROMPT}")

    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    print(f"Device: {args.device}, max pair length: {MAX_LENGTH}")
    print(f"Candidate arms: {', '.join(arms)}")

    rows: list[dict[str, Any]] = []
    ranks: dict[str, list[int | None]] = {name: [] for name in arms}
    source_id_set = set(sources_by_id)
    pair_count = 0
    truncated_count = 0
    truncated_qa_ids: set[str] = set()
    truncated_evidence_qa_ids: set[str] = set()
    elapsed = 0.0

    for question in questions:
        qa_id = question["qa_id"]
        evidence = question["source_id"]
        item = candidates_by_id[qa_id]
        if evidence != item["known_evidence_source_id"]:
            raise ValueError(f"Known evidence mismatch: {qa_id}")
        if (
            evidence not in sources_by_id
            or item["source_sha256"] != sources_by_id[evidence]["source_sha256"]
        ):
            raise ValueError(f"Evidence provenance mismatch: {qa_id}")
        by_k = item["candidate_source_ids_by_k"]
        arm_candidates: dict[str, list[str]] = {}
        for name, (method, k, _) in arms.items():
            ids: list[str] = by_k[method][str(k)]
            bm25_ids: list[str] = by_k["bm25"][str(k)]
            if (
                len(bm25_ids) != k
                or len(set(bm25_ids)) != k
                or len(set(ids)) != len(ids)
                or ids[:k] != bm25_ids
                or len(ids) > (k if method == "bm25" else 2 * k)
                or not set(ids) <= source_id_set
            ):
                raise ValueError(f"Invalid candidate lists: {qa_id}, {name}")
            arm_candidates[name] = ids

        # Score each unique question/source pair once across all selected arms.
        pool_ids = list(
            dict.fromkeys(
                sid
                for name, ids in arm_candidates.items()
                if arms[name][2]
                for sid in ids
            )
        )
        pair_count += len(pool_ids)
        pairs = [
            (question["question"], sources_by_id[source_id]["raw_latex"])
            for source_id in pool_ids
        ]

        if is_qwen:
            lengths = qwen_pair_lengths(model, pairs)
        else:
            lengths = [
                len(
                    model.tokenizer(
                        query,
                        passage,
                        add_special_tokens=True,
                        truncation=False,
                    )["input_ids"]
                )
                for query, passage in pairs
            ]

        truncated_ids: list[str] = []

        for source_id, length in zip(pool_ids, lengths, strict=True):
            if length > MAX_LENGTH:
                truncated_count += 1
                truncated_qa_ids.add(qa_id)
                truncated_ids.append(source_id)

        if evidence in truncated_ids:
            truncated_evidence_qa_ids.add(qa_id)
        if args.device == "cuda":
            torch.cuda.synchronize()

        start = perf_counter()
        scores = predict_scores(model, pairs)

        if args.device == "cuda":
            torch.cuda.synchronize()

        elapsed += perf_counter() - start

        score_by_id = dict(zip(pool_ids, scores, strict=True))

        arm_results: dict[str, dict[str, Any]] = {}
        for name, (_, _, rerank) in arms.items():
            ids = arm_candidates[name]
            ordered = rank_by_score(ids, score_by_id) if rerank else ids
            rank = rank_or_none(ordered, evidence)
            ranks[name].append(rank)
            arm_results[name] = {
                "known_evidence_rank": rank,
                "ranked_source_ids": ordered,
            }
        row: dict[str, Any] = {
            "qa_id": qa_id,
            "known_evidence_source_id": evidence,
            "model_name": model_name,
            "model_revision": revision,
            "arms": arm_results,
            "candidate_scores": [
                {"source_id": sid, "score": score_by_id[sid]}
                for sid in rank_by_score(pool_ids, score_by_id)
            ],
        }
        if args.expanded:
            row["candidate_depths_per_retriever"] = [10, 20]
            row["truncated_source_ids"] = truncated_ids
        else:
            row["candidate_depth_per_retriever"] = CANDIDATE_K

        if is_model_comparison:
            row["truncated_source_ids"] = truncated_ids
            row["candidate_file"] = candidate_file.name
            row["candidate_sha256"] = actual
        if is_qwen:
            row["query_instruction"] = QWEN_QUERY_PROMPT
            row["max_pair_length"] = MAX_LENGTH
            row["batch_size"] = BATCH_SIZE
            row["parameter_dtype"] = "float32"
            row["score_type"] = "yes_minus_no_logit"

        rows.append(row)

    print(f"Verified: {len(sources)} sources, {len(questions)} QA")
    print("Candidate Union input SHA-256: MATCH")
    print(f"Unique question/source pairs scored: {pair_count}")
    print(f"Total predict time (including internal tokenization): {elapsed:.2f}s")
    print(f"Pairs longer than {MAX_LENGTH} tokens: {truncated_count}")
    print(f"QA with truncated pairs: {sorted(truncated_qa_ids)}")
    print(f"QA with truncated known evidence: {sorted(truncated_evidence_qa_ids)}")

    if args.device == "cuda":
        print(
            f"Peak allocated (GiB): {torch.cuda.max_memory_allocated() / 1024**3:.3f}"
        )
        print(f"Peak reserved (GiB): {torch.cuda.max_memory_reserved() / 1024**3:.3f}")
    print("One known evidence per QA; not exhaustive relevance annotations")
    for label, values in ranks.items():
        describe(values, label)

    print("\n=== PER-QUESTION EVIDENCE RANKS ===")
    print("qa_id", *arms, sep=" | ")
    for row in rows:
        arm_ranks = row["arms"]
        print(
            row["qa_id"],
            *(arm_ranks[name]["known_evidence_rank"] for name in arms),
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
