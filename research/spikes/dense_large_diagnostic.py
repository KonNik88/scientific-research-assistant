"""Read-only comparison of BGE-large against frozen BGE-small and BM25.

Run from the Scientific Research Assistant repository root:
    uv run --locked python dense_large_diagnostic.py

Requires CUDA and network access to download the larger model on first run.
Does not write to the repository or alter earlier experiments.
"""

from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
    ranked_indices,
    reciprocal_rank_at_k,
)
from research.spikes.dense_baseline import EXPECTED_SHA256, sha256_file

MODEL_NAME = "BAAI/bge-large-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
BATCH_SIZE = 4  # Conservative default for RTX 2070 SUPER (8 GB VRAM).
RETRIEVAL_DIR = DATA_DIR.parent / "retrieval"


def evaluate(ranks: dict[str, int]) -> None:
    n = len(ranks)
    for cutoff in (1, 3, 5, 10):
        hits = sum(rank <= cutoff for rank in ranks.values())
        print(f"Hit@{cutoff}: {hits}/{n} ({hits / n:.2%})")
    mean_reciprocal_rank = (
        sum(reciprocal_rank_at_k(rank, 10) for rank in ranks.values()) / n
    )
    print(f"MRR@10: {mean_reciprocal_rank:.4f}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current uv environment")

    for name, expected in EXPECTED_SHA256.items():
        actual = sha256_file(DATA_DIR / name)
        if actual != expected:
            raise ValueError(f"Input hash mismatch: {name}: {actual}")

    sources = [
        record
        for filename in SOURCE_FILES
        for record in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    source_ids = [row["source_id"] for row in sources]
    qa_ids = [row["qa_id"] for row in questions]

    if (len(sources), len(questions)) != (482, 35):
        raise ValueError("Unexpected input corpus/QA size")
    if len(set(source_ids)) != 482 or len(set(qa_ids)) != 35:
        raise ValueError("Duplicate identifiers")
    source_positions = {source_id: index for index, source_id in enumerate(source_ids)}
    if any(qa["source_id"] not in source_positions for qa in questions):
        raise ValueError("Question references unknown source_id")

    bm25_saved = {
        row["qa_id"]: row
        for row in load_jsonl(RETRIEVAL_DIR / "bm25_preprocessing_v1.jsonl")
    }
    small_saved = {
        row["qa_id"]: row
        for row in load_jsonl(RETRIEVAL_DIR / "dense_baseline_v1.jsonl")
    }
    if set(qa_ids) != set(bm25_saved) or set(qa_ids) != set(small_saved):
        raise ValueError("Saved experiment QA IDs do not match")

    # Resolve revision BEFORE loading and pass the immutable commit to the loader.
    revision = HfApi().model_info(MODEL_NAME).sha
    if not revision or len(revision) != 40:
        raise RuntimeError(f"Cannot establish a model revision: {revision}")
    print(f"Model: {MODEL_NAME}@{revision}")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Batch size:", BATCH_SIZE)

    model = SentenceTransformer(MODEL_NAME, revision=revision, device="cuda")
    model.max_seq_length = MAX_TOKENS
    dimension = model.get_embedding_dimension()
    if dimension != 1024:
        raise ValueError(f"Unexpected embedding dimension: {dimension}")

    texts = [source["raw_latex"] for source in sources]
    query_texts = [QUERY_PREFIX + qa["question"] for qa in questions]
    doc_lens = [
        len(tokens)
        for tokens in model.tokenizer(texts, add_special_tokens=True, truncation=False)[
            "input_ids"
        ]
    ]
    query_lens = [
        len(tokens)
        for tokens in model.tokenizer(
            query_texts, add_special_tokens=True, truncation=False
        )["input_ids"]
    ]
    if max(query_lens) > MAX_TOKENS:
        raise RuntimeError("Some questions exceed model token limit")
    truncated_ids = [
        sid
        for sid, count in zip(source_ids, doc_lens, strict=True)
        if count > MAX_TOKENS
    ]
    print("Embedding dimension:", dimension)
    print("Max sequence length:", MAX_TOKENS)
    print("Truncated paragraphs:", truncated_ids)

    print("\n=== ENCODING DOCUMENTS ===")
    doc_embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        device="cuda",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt="",
    )
    print("\n=== ENCODING QUERIES ===")
    query_embeddings = model.encode(
        query_texts,
        batch_size=BATCH_SIZE,
        device="cuda",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt="",
    )
    if doc_embeddings.shape != (482, 1024):
        raise ValueError(f"Unexpected document shape: {doc_embeddings.shape}")
    if query_embeddings.shape != (35, 1024):
        raise ValueError(f"Unexpected query shape: {query_embeddings.shape}")
    if not (np.isfinite(doc_embeddings).all() and np.isfinite(query_embeddings).all()):
        raise ValueError("Non-finite embedding values")

    large_ranks: dict[str, int] = {}
    similarities = query_embeddings @ doc_embeddings.T
    for qa, scores in zip(questions, similarities, strict=True):
        ranking = ranked_indices(scores, source_ids)
        large_ranks[qa["qa_id"]] = ranking.index(source_positions[qa["source_id"]]) + 1

    small_ranks = {
        qa_id: int(row["known_evidence_rank"]) for qa_id, row in small_saved.items()
    }
    bm25_ranks = {
        qa_id: int(row["results"]["stop_stem"]["rank"])
        for qa_id, row in bm25_saved.items()
    }

    for title, ranks in (
        ("BM25 + STOP_STEM (SAVED)", bm25_ranks),
        ("BGE-SMALL (SAVED)", small_ranks),
        ("BGE-LARGE (NEW)", large_ranks),
    ):
        print(f"\n=== {title} ===")
        evaluate(ranks)

    print("\n=== BGE-LARGE VS BGE-SMALL ===")
    better = sum(large_ranks[q] < small_ranks[q] for q in qa_ids)
    worse = sum(large_ranks[q] > small_ranks[q] for q in qa_ids)
    print(f"Improved: {better} | Worsened: {worse} | Same: {35 - better - worse}")

    print("\n=== BGE-LARGE VS BM25 + STOP_STEM ===")
    better = sum(large_ranks[q] < bm25_ranks[q] for q in qa_ids)
    worse = sum(large_ranks[q] > bm25_ranks[q] for q in qa_ids)
    print(f"Improved: {better} | Worsened: {worse} | Same: {35 - better - worse}")

    print("\n=== PER-QUESTION RANKS ===")
    print("QA ID | BM25 | BGE-small | BGE-large")
    for qa_id in qa_ids:
        print(
            f"{qa_id} | {bm25_ranks[qa_id]} | "
            f"{small_ranks[qa_id]} | {large_ranks[qa_id]}"
        )

    print("\n=== DIFFICULT CASES ===")
    for qa_id in (
        "qa_08_5b_preliminary_0004",  # gradient clipping 5.0 vs 1.0
        "qa_pilot_0012",  # modest-sized data
        "qa_pilot_0002",  # online/distributed BN settings
        "qa_manual_topup_0001",  # bidirectional annotation
        "qa_pilot_0011",  # factorization
    ):
        print(
            f"{qa_id}: BM25={bm25_ranks[qa_id]}, "
            f"small={small_ranks[qa_id]}, large={large_ranks[qa_id]}"
        )
    print("\nDIAGNOSTIC COMPLETED — no files were written")
    print("Recorded model revision:", revision)


if __name__ == "__main__":
    main()
