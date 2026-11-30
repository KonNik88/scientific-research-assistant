# Cross-encoder reranking diagnostic v1

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-16
**Status:** Diagnostic completed; results saved and read back. Not an independently validated retrieval benchmark.
**Repository branch:** `feat/bm25-baseline`
**Last committed baseline at time of experiment:** `8041eb9` (`feat(retrieval): evaluate BM25+ and candidate union`)

## 1. Research question

Does a zero-shot cross-encoder improve ranking of *known source evidence* for the 35-question QA pilot, and does adding BGE-large candidates help beyond reranking the strong BM25 baseline alone?

The two reranking configurations are assessed with the **same** cross-encoder:

1. `BM25 top-10 -> cross-encoder`.
2. `BM25 top-10 UNION BGE-large top-10 -> cross-encoder`, deduplicated by exact `source_id`.

The original BM25 + stop/stem ranking is retained as the control. No cross-encoder fine-tuning or parameter search on these 35 QA items was performed.

## 2. Evaluation material and method

- **Corpus:** 482 source paragraphs from seven scientific papers.
- **Evaluation set:** 35 QA entries, one annotated `known_evidence_source_id` per question.
- **Lexical baseline:** BM25Okapi with established stop/stem preprocessing (baseline previously verified against the frozen BM25 experiment).
- **Dense candidate source:** frozen BGE-large embeddings/rankings; retrieval is not recomputed in this experiment.
- **Reranker:** `BAAI/bge-reranker-base`.
- **Model revision:** `2cfc18c9415c912f9d8155881c133215df768a70`.
- **Execution device:** CUDA.
- **Maximum encoded pair length:** 512 tokens.
- **Ranking:** cross-encoder score descending, `source_id` tie-breaker.
- **Metrics:** known-evidence Hit@1/3/5/10 and MRR@10. These are **not** measures of exhaustive evidence relevance, scientific factual correctness, or answer quality.

The reranking stage can reorder only the available candidates. Thus a known source outside BM25 top-10 is absent from the BM25-only reranking arm and is shown as `None` in that arm, rather than rank 25 in the full BM25 corpus.

## 3. Input verification and execution

- Frozen candidate-union input SHA-256: **MATCH**.
- Reranker model loaded successfully on CUDA.
- Inference time excluding tokenization: **3.73 s** for the diagnostic run (local machine; not a general latency benchmark).
- Pairs longer than 512 tokens: **3**.
- QA associated with truncated pairs: `qa_08_5b_preliminary_0001`, `qa_pilot_0010`, `qa_pilot_0011`.
- Saved output: `research/data/retrieval/cross_encoder_rerank_v1.jsonl` (**35 records**).
- Output SHA-256: `dbaf3b769736a5077345d04c794e9ac5cf0e00b7073e82fe736ecf9baf99a42e`.
- Output readback: **PASSED**.
- A second execution produced the same SHA-256, establishing byte-identical outputs for the observed local runs (this alone does not guarantee identical scores on all hardware or software configurations).

## 4. Results

| Metric | BM25 original | BM25 top-10 reranked | BM25 ∪ BGE-large top-10 reranked |
|---|---:|---:|---:|
| Hit@1 | **28/35 (80.00%)** | 27/35 (77.14%) | 27/35 (77.14%) |
| Hit@3 | 31/35 (88.57%) | **33/35 (94.29%)** | **33/35 (94.29%)** |
| Hit@5 | 33/35 (94.29%) | **34/35 (97.14%)** | 33/35 (94.29%) |
| Hit@10 | 34/35 (97.14%) | 34/35 (97.14%) | **35/35 (100.00%)** |
| MRR@10 | 0.8510 | 0.8533 | **0.8571** |

Relative to original BM25, BM25-only reranking improves MRR@10 by about **0.0023**, while union reranking improves it by about **0.0061**. The rounded differences are small. Neither reranking setup improves Hit@1.

### Selected known-evidence ranks

| QA ID | Full BM25 rank | BM25 reranked rank | Union reranked rank | Interpretation |
|---|---:|---:|---:|---|
| `qa_pilot_0002` | 25 | Not in candidates | **6** | BGE-large supplies known evidence missing from BM25 top-10, but not top-5 after reranking |
| `qa_08_5b_preliminary_0004` | 1 | 1 | 1 | Exact gradient-clipping comparison retained at rank 1, unlike earlier equal-weight RRF |
| `qa_pilot_0007` | 6 | 2 | 2 | Stronger rank after reranking |
| `qa_manual_topup_0001` | 4 | 2 | 2 | Stronger rank after reranking |
| `qa_08_5b_preliminary_0001` | 3 | 1 | 1 | Stronger rank; note a truncated pair occurred for this QA |
| `qa_08_5b_recovery_930be22e40ab` | 5 | 5 | 6 | Union reranking worsens known-evidence rank |
| `qa_08_5b_recovery_1afc984aec4c` | 1 | 1 | 1 | Strong evidence remains first |
| `qa_08_5b_recovery_33fb74e5a1c4` | 1 | 3 | 3 | Evidence is demoted by reranking |

## 5. Interpretation

1. **Cross-encoder reranking is not an unambiguous improvement** over the strong BM25 + stop/stem pilot baseline. Hit@3 improves, but Hit@1 falls by one question and MRR gains are modest.
2. **Candidate union increases available known-evidence coverage.** The one question not covered by BM25 top-10 (`qa_pilot_0002`) becomes available through BGE-large, and the cross-encoder places its known evidence at rank 6. This yields 35/35 known-evidence Hit@10 for the union-reranked arm, but not 35/35 at top-5.
3. **The cross-encoder is not an evidence sufficiency verifier.** A high score does not establish that a paragraph fully and correctly supports a specific scientific claim. Manual, claim-level top-result auditing remains necessary.
4. **Long pairs require careful review.** Three question–paragraph pairs exceeded 512 tokens. The run records which QA contained affected pairs, but does not yet establish whether the truncation removed the relevant evidence text in those pairs.
5. **Marginal retrieval gains do not yet justify fixing the final architecture.** The current pilot is small and has influenced method selection, so it cannot serve as an independent test set.

## 6. Recommended next checks

- Manually audit the top-3/top-5 reranked evidence for selected success and failure cases. Distinguish sufficient, partial, topical-only, irrelevant and truncated cases; preserve original source IDs and offsets.
- For the three QA with truncated pairs, inspect *which pair* was truncated and whether the decisive evidence falls past the cutoff.
- Keep the fixed BM25-only and BM25 ∪ BGE-large reranking configurations as comparators; avoid tuning on the same 35 pilot questions.
- Expand both corpus size and an **independent** set of questions, ideally with multiple valid evidence annotations where warranted. Re-evaluate candidate coverage, ranking quality and answer-level factual support separately.
- Retain the lightweight diagnostic script and saved JSONL; do not add a production retrieval/reranking framework until larger-scale evidence warrants it.

## 7. Reproduction

From repository root on a configured CUDA environment:

```bash
PYTHONIOENCODING=utf-8 uv run --locked python \
  -m research.spikes.cross_encoder_rerank_diagnostic \
  --output research/data/retrieval/cross_encoder_rerank_v1.jsonl
```

**Note:** The script refuses to overwrite existing output. For a repeat run, choose a new output filename and compare results/hashes. Preserve the current validated artifact.
