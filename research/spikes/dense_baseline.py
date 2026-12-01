"""Reproducible paragraph-level BGE dense known-evidence retrieval baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from research.spikes.bm25_baseline import (
    DATA_DIR,
    QA_FILE,
    SOURCE_FILES,
    load_jsonl,
    ranked_indices,
    reciprocal_rank_at_k,
)
from sra.dense import BATCH_SIZE, EMBEDDING_DIM, MAX_LENGTH, MODEL_NAME, MODEL_REVISION
from sra.dense import QUERY_PREFIX as QUERY_PREFIX

MODEL_SPECS = {
    "small": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        384,
        16,
    ),
    "large": (
        MODEL_NAME,
        MODEL_REVISION,
        EMBEDDING_DIM,
        BATCH_SIZE,
    ),
}
MAX_TOKENS = MAX_LENGTH
EXPECTED_SHA256 = {
    "source_paragraphs.jsonl": (
        "99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963"
    ),
    "source_paragraphs_research08_5b.jsonl": (
        "961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445"
    ),
    "qa_combined_candidates_v2.jsonl": (
        "a380a375bb040ba60a42a89bf6863535a93fada7c600bb9c2038fa138dc800a4"
    ),
    "source_paragraphs_depth1_batch01_v1.jsonl": (
        "bd128e341836956db0e545f3f0de95ff48adf2432474e701131d0e133fd8d757"
    ),
    "source_paragraphs_depth1_batch02_v1.jsonl": (
        "bac53ed3c6ed823c33b32b4851fd97b398754adce8fac1b2f5e166a7fe7a02d6"
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def known_rank(ranking: list[int], known_index: int) -> int:
    return ranking.index(known_index) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), default="small")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings-output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        metavar="FILENAME",
        help="Source JSONL filename; repeat to select multiple files.",
    )
    args = parser.parse_args()
    model_name, revision, dimension, batch_size = MODEL_SPECS[args.model]

    output: Path = args.output
    embeddings_output: Path = args.embeddings_output
    if output.resolve() == embeddings_output.resolve():
        parser.error("Output paths must be different")
    for path in (output, embeddings_output):
        if path.exists():
            parser.error(f"Output already exists (refusing overwrite): {path}")

    source_files = args.source_files if args.source_files is not None else SOURCE_FILES

    for filename in (*source_files, QA_FILE):
        expected = EXPECTED_SHA256.get(filename)
        if expected is None:
            raise ValueError(f"No pinned SHA-256 for input: {filename}")

        actual = sha256_file(DATA_DIR / filename)
        if actual != expected:
            raise ValueError(f"Input SHA-256 mismatch for {filename}: {actual}")

    sources = [
        row for filename in source_files for row in load_jsonl(DATA_DIR / filename)
    ]
    questions = load_jsonl(DATA_DIR / QA_FILE)
    source_ids = [row["source_id"] for row in sources]
    qa_ids = [row["qa_id"] for row in questions]
    if not sources or len(questions) != 35:
        raise ValueError("Unexpected corpus or QA count")
    if args.source_files is None and len(sources) != 482:
        raise ValueError("Unexpected default corpus count")
    if len(set(source_ids)) != len(source_ids) or len(set(qa_ids)) != len(qa_ids):
        raise ValueError("Duplicate source_id or qa_id")
    source_positions = {source_id: i for i, source_id in enumerate(source_ids)}
    if any(qa["source_id"] not in source_positions for qa in questions):
        raise ValueError("QA refers to source missing from the index")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    model = SentenceTransformer(model_name, revision=revision, device=args.device)
    model.max_seq_length = MAX_TOKENS
    if model.get_embedding_dimension() != dimension:
        raise ValueError("Unexpected embedding dimension")

    document_texts = [row["raw_latex"] for row in sources]
    query_texts = [QUERY_PREFIX + qa["question"] for qa in questions]
    doc_lengths = [
        len(tokens)
        for tokens in model.tokenizer(
            document_texts, add_special_tokens=True, truncation=False
        )["input_ids"]
    ]
    query_lengths = [
        len(tokens)
        for tokens in model.tokenizer(
            query_texts, add_special_tokens=True, truncation=False
        )["input_ids"]
    ]
    if max(query_lengths) > MAX_TOKENS:
        raise ValueError("Query would be truncated; stop and inspect")
    overlong_ids = [
        source_id
        for source_id, length in zip(source_ids, doc_lengths, strict=True)
        if length > MAX_TOKENS
    ]
    print(f"Model: {model_name}@{revision}")
    print(f"Device: {args.device}, sources: {len(sources)}, QA: {len(questions)}")
    print(f"Paragraphs truncated to {MAX_TOKENS} tokens: {overlong_ids}")

    doc_embeddings = model.encode(
        document_texts,
        batch_size=batch_size,
        device=args.device,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt="",
    )
    query_embeddings = model.encode(
        query_texts,
        batch_size=batch_size,
        device=args.device,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt="",
    )
    if doc_embeddings.shape != (len(sources), dimension) or query_embeddings.shape != (
        len(questions),
        dimension,
    ):
        raise ValueError("Unexpected embedding matrix shapes")
    if not (np.isfinite(doc_embeddings).all() and np.isfinite(query_embeddings).all()):
        raise ValueError("Non-finite embeddings")

    scores_matrix = query_embeddings @ doc_embeddings.T
    if not np.isfinite(scores_matrix).all():
        raise ValueError("Non-finite similarity scores")

    rows = []
    ranks = []
    for qa, scores in zip(questions, scores_matrix, strict=True):
        ranking = ranked_indices(scores, source_ids)
        known_index = source_positions[qa["source_id"]]
        rank = known_rank(ranking, known_index)
        ranks.append(rank)
        rows.append(
            {
                "qa_id": qa["qa_id"],
                "question": qa["question"],
                "known_evidence_source_id": qa["source_id"],
                "known_evidence_rank": rank,
                "known_evidence_score": float(scores[known_index]),
                "verification_status": qa["verification_status"],
                "model_name": model_name,
                "model_revision": revision,
                "top_10": [
                    {
                        "rank": position,
                        "source_id": sources[i]["source_id"],
                        "paper_id": sources[i]["paper_id"],
                        "source_sha256": sources[i]["source_sha256"],
                        "score": float(scores[i]),
                    }
                    for position, i in enumerate(ranking[:10], start=1)
                ],
                "ranked_source_ids": [source_ids[i] for i in ranking],
            }
        )

    n = len(ranks)
    print("\n=== DENSE BASELINE ===")
    for k in (1, 3, 5, 10):
        hits = sum(rank <= k for rank in ranks)
        print(f"Hit@{k}: {hits}/{n} ({hits / n:.2%})")
    mrr = sum(reciprocal_rank_at_k(rank, 10) for rank in ranks) / n
    print(f"MRR@10: {mrr:.4f}")

    output.parent.mkdir(parents=True, exist_ok=True)
    embeddings_output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with embeddings_output.open("xb") as stream:
        np.savez_compressed(
            stream,
            source_ids=np.asarray(source_ids),
            qa_ids=np.asarray(qa_ids),
            document_embeddings=doc_embeddings,
            query_embeddings=query_embeddings,
            model_name=np.asarray(model_name),
            model_revision=np.asarray(revision),
            query_prefix=np.asarray(QUERY_PREFIX),
            max_seq_length=np.asarray(MAX_TOKENS),
        )
    print(f"Saved: {output}")
    print(f"Embeddings: {embeddings_output}")
    reloaded = load_jsonl(output)
    if len(reloaded) != len(questions) or [row["qa_id"] for row in reloaded] != qa_ids:
        raise ValueError("JSONL readback did not match the input questions")
    for row in reloaded:
        ranked = row["ranked_source_ids"]
        if len(ranked) != len(source_ids) or set(ranked) != set(source_ids):
            raise ValueError(f"Invalid full ranking for {row['qa_id']}")
        if ranked[row["known_evidence_rank"] - 1] != row["known_evidence_source_id"]:
            raise ValueError(f"Evidence rank mismatch for {row['qa_id']}")
    with np.load(embeddings_output, allow_pickle=False) as saved:
        if (
            saved["document_embeddings"].shape != (len(sources), dimension)
            or saved["query_embeddings"].shape != (len(questions), dimension)
            or str(saved["model_revision"]) != revision
            or saved["source_ids"].tolist() != source_ids
            or saved["qa_ids"].tolist() != qa_ids
        ):
            raise ValueError("Embedding cache readback failed")
    print("Readback: PASSED")
    print(f"JSONL SHA-256: {sha256_file(output)}")
    print(f"NPZ SHA-256: {sha256_file(embeddings_output)}")


if __name__ == "__main__":
    main()
