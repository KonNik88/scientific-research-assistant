# Candidate Union and Cross-Encoder Corpus Scaling v1

**Project:** Scientific Research Assistant

**Date:** 2026-11-24

**Branch:** `feat/cross-encoder-corpus-scaling`

**Starting commit:** `b5feacd` — hybrid RRF corpus scaling.

**Status:** Expanded exploratory experiments completed; final regression tests and independent evidence verification pending.

## 1. Objective

Evaluate whether cross-encoder reranking improves the strongest observed lexical baseline and whether adding dense candidates improves evidence recovery. Compare candidate depths 10 and 20 without changing the model, raw source text, QA set, or retrieval configuration. Retain equal-weight full-ranking RRF as a comparison rather than an obligatory pipeline component.

## 2. Data and controls

The historical corpus contains 482 source paragraphs from 7 papers. The expanded corpus contains 1,403 paragraphs from 22 papers, loaded from the following files under `research/data/qa_pilot/`:

- `source_paragraphs.jsonl`
- `source_paragraphs_research08_5b.jsonl`
- `source_paragraphs_depth1_batch01_v1.jsonl`
- `source_paragraphs_depth1_batch02_v1.jsonl`

The unchanged QA file is `qa_combined_candidates_v2.jsonl`: 35 exploratory QA candidates with one known evidence ID per question. The labels are not exhaustive relevance annotations. The input corpus and QA SHA-256 values matched the preceding retrieval experiments in the local run.

The lexical retriever is BM25 Stop/Stem. The dense inputs are frozen BGE-small and BGE-large v1.5 rankings. Candidate generation uses exact `source_id` deduplication, preserving the first occurrence in the concatenated per-retriever lists. This ordering is not a fused relevance ranking. No new preprocessing or training is introduced.

## 3. Candidate generation

Coverage is the number of QA records for which the single known evidence occurs in a candidate pool. The depth is applied separately to each constituent retriever. A union can contain more candidates than the indicated per-retriever depth.

| Candidate method | Depth 3 | Depth 5 | Depth 10 | Depth 20 |
|---|---:|---:|---:|---:|
| BM25 | 31 | 32 | 34 | 34 |
| BGE-small | 24 | 26 | 31 | 34 |
| BGE-large | 24 | 26 | 30 | 33 |
| BM25 + Small | 32 | 33 | 34 | 35 |
| BM25 + Large | 32 | 33 | 35 | 35 |
| BM25 + Small + Large | 32 | 33 | 35 | 35 |

All counts are out of 35 questions.

| Candidate method | Mean size at depth 10 | Min–max | Mean size at depth 20 | Min–max |
|---|---:|---:|---:|---:|
| BM25 | 10.00 | 10–10 | 20.00 | 20–20 |
| BM25 + Small | 15.26 | 12–19 | 30.51 | 24–37 |
| BM25 + Large | 15.14 | 12–18 | 30.26 | 25–36 |
| BM25 + Small + Large | 17.94 | 13–25 | 36.43 | 28–48 |

BM25 + Large at depth 10 covers all 35 known evidence IDs with fewer candidates on average than BM25 alone at depth 20. The additional hit is `qa_pilot_0002`. Both dense models together provide no additional known-evidence coverage over BM25 + Large at depths 10 and 20. This does not establish equivalence of the full relevance sets.

## 4. Cross-encoder methodology

| Parameter | Value |
|---|---|
| Model | `BAAI/bge-reranker-base` |
| Model revision | `2cfc18c9415c912f9d8155881c133215df768a70` |
| Maximum pair length | 512 tokens |
| Batch size | 4 |
| Device | CUDA |
| Inputs | Original question and raw LaTeX paragraph |
| Tie-breaking | Descending model score, then ascending `source_id` |

For each question, take the union of candidates needed by all six reranking arms, score each unique question/source pair once, and reuse those scores to rank the individual arm-specific candidate sets. No known evidence ID or QA answer is passed as a scoring feature. Known evidence is used for input validation and evaluation.

The eight arms comprise BM25 original and BM25 reranked at depths 10 and 20, and two hybrid candidate unions reranked at each of those depths. The original BM25 arms preserve the lexical order. An absent known evidence is represented by a null rank and contributes zero to Hit@k and MRR@10.

## 5. Historical reproduction

The historical candidate union and cross-encoder outputs were reproduced with identical SHA-256 hashes in the local environment. The cross-encoder historical run scored 510 unique pairs in 4.30 s of `predict` time, including internal tokenization. Three pairs exceeded the model length limit.

| Historical arm | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 original | 28 | 31 | 33 | 34 | 0.8510 |
| BM25 reranked | 27 | 33 | 34 | 34 | 0.8533 |
| BM25 + Large reranked | 27 | 33 | 33 | 35 | 0.8571 |

## 6. Expanded ranking results

| Arm | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| `bm25_10_original` | 27 | 31 | 32 | 34 | 0.8338 |
| `bm25_10_reranked` | 27 | 33 | 34 | 34 | 0.8533 |
| `bm25_small_10_reranked` | 27 | 32 | 33 | 34 | 0.8452 |
| `bm25_large_10_reranked` | 27 | 33 | 33 | 35 | 0.8524 |
| `bm25_20_original` | 27 | 31 | 32 | 34 | 0.8338 |
| `bm25_20_reranked` | 27 | 32 | 33 | 34 | 0.8493 |
| `bm25_small_20_reranked` | 27 | 32 | 33 | 34 | 0.8440 |
| `bm25_large_20_reranked` | 27 | 32 | 33 | 35 | 0.8469 |

Hit counts use the denominator of 35. All six reranked arms improve observed MRR@10 over BM25 Stop/Stem (0.8338); no arm improves Hit@1. The fixed equal-weight RRF baselines have MRR@10 of 0.7448 (Small) and 0.7552 (Large), and Hit@10 of 33/35 each.

BM25-10 + CE gives the highest observed MRR@10 (0.8533) and Hit@5 (34/35). Hybrid Large 10+10 + CE has an almost identical MRR@10 (0.8524), with 35/35 known-evidence hits at depth 10. Their MRR difference of 0.0009 is descriptive, not evidence of statistically established superiority. The hybrid has a larger scoring pool and an additional dense encoding stage.

Increasing candidate depth from 10 to 20 decreases MRR@10 for each matched reranking arm. Small at depth 20 recovers an additional known evidence in the candidate pool but loses a different hit after reranking; final Hit@10 remains 34/35. Large retains 35/35 final Hit@10 at both depths. Greater candidate coverage does not guarantee improved final rankings.

## 7. Per-question diagnostics

| QA | BM25 full rank | RRF Large | BM25-10 + CE | Large 10+10 + CE | Small 20+20 + CE | Large 20+20 + CE |
|---|---:|---:|---:|---:|---:|---:|
| `qa_08_5b_preliminary_0004` | 1 | 19 | 1 | 1 | 1 | 1 |
| `qa_pilot_0002` | 26 | 15 | absent | 6 | 8 | 8 |
| `qa_manual_topup_0001` | 8 | 3 | 2 | 3 | 3 | 3 |
| `qa_08_5b_recovery_930be22e40ab` | 7 | 5 | 5 | 6 | 11 | 10 |
| `qa_08_5b_recovery_6c9c8433d167` | 1 | 1 | 3 | 3 | 4 | 4 |

The first two examples demonstrate why union followed by reranking can be preferable to fixed equal-weight full-ranking fusion on this pilot: one strong lexical hit is preserved and one dense-only candidate is promoted into the final Top-10. The fourth and fifth examples demonstrate potential degradation from additional candidates or cross-encoder scoring. These rank changes alone cannot establish whether higher-ranked alternatives are actually irrelevant.

## 8. Computation and truncation

The expanded run scored 1,275 unique question/source pairs in 8.91 s of model `predict` time, including internal tokenization. This is an aggregate shared-scoring experiment, not an end-to-end online latency benchmark or a standalone latency measurement for any arm. It excludes model loading, first-stage retrieval, and the separate untruncated-length diagnostic.

Twelve pairs (12/1,275, approximately 0.94%) exceeded 512 tokens across 12 QA records. The run completed successfully. The tokenizer warning was emitted by the untruncated length diagnostic; prediction uses the configured maximum pair length. Expanded rows retain `truncated_source_ids` for further inspection. The saved-artifact audit found zero truncated known-evidence pairs. Truncation can still affect the scores of competing passages, including potentially relevant alternative evidence. No claim of negligible relevance impact is made from the percentage alone.

## 9. Reproduction and integrity

Run from the repository root using `uv run --locked`. Use fresh output paths; the scripts refuse overwriting existing outputs.

```bash
uv run --locked python -m research.spikes.candidate_union_diagnostic \
  --output ../sra_candidate_union_reproduction.jsonl

uv run --locked python -m research.spikes.cross_encoder_rerank_diagnostic \
  --device cuda \
  --revision 2cfc18c9415c912f9d8155881c133215df768a70 \
  --output ../sra_cross_encoder_reproduction.jsonl
```

Expanded candidate generation:

```bash
uv run --locked python -m research.spikes.candidate_union_diagnostic \
  --source-file source_paragraphs.jsonl \
  --source-file source_paragraphs_research08_5b.jsonl \
  --source-file source_paragraphs_depth1_batch01_v1.jsonl \
  --source-file source_paragraphs_depth1_batch02_v1.jsonl \
  --bm25-file bm25_preprocessing_corpus22_v1.jsonl \
  --small-file dense_corpus22_small_v1.jsonl \
  --large-file dense_corpus22_large_v1.jsonl \
  --include-top20 \
  --output research/data/retrieval/candidate_union_corpus22_v1.jsonl
```

Expanded reranking:

```bash
uv run --locked python -m research.spikes.cross_encoder_rerank_diagnostic \
  --source-file source_paragraphs.jsonl \
  --source-file source_paragraphs_research08_5b.jsonl \
  --source-file source_paragraphs_depth1_batch01_v1.jsonl \
  --source-file source_paragraphs_depth1_batch02_v1.jsonl \
  --candidate-file candidate_union_corpus22_v1.jsonl \
  --expanded --device cuda \
  --revision 2cfc18c9415c912f9d8155881c133215df768a70 \
  --output research/data/retrieval/cross_encoder_corpus22_v1.jsonl
```

All artifacts below are located under `research/data/retrieval/`.

| Artifact | SHA-256 |
|---|---|
| `candidate_union_v1.jsonl` | `594163aca2fb69db690f4265de784b22d4dc73d4b2151c166711c37209646a4f` |
| `cross_encoder_rerank_v1.jsonl` | `dbaf3b769736a5077345d04c794e9ac5cf0e00b7073e82fe736ecf9baf99a42e` |
| `candidate_union_corpus22_v1.jsonl` | `ba83aa54d9a38c329c09075b44f86ac8dcc0fe4388e7fe70b8756e83972f2297` |
| `cross_encoder_corpus22_v1.jsonl` | `00c4abaa321aa62c93af6d5e4ee2c252ca1d2037b76c20cc8f9db58ad32fba25` |

The historical and expanded local runs passed readback and the candidate file integrity checks. Ruff and mypy passed for the modified modules before inference. A subsequent local saved-artifact audit passed candidate pool consistency, score and ranking consistency, and nested candidate pool consistency. It confirmed 1,275 unique pairs, 12 truncated pairs, and zero truncated known-evidence pairs.

Relative to BM25 Top-20 (absence from a candidate pool treated as an infinite rank), the known-evidence rank changes were:

| Reranking arm | Improved | Worsened | Unchanged |
|---|---:|---:|---:|
| BM25-10 | 7 | 4 | 24 |
| BM25-20 | 6 | 4 | 25 |
| BM25 + Small 10+10 | 7 | 4 | 24 |
| BM25 + Small 20+20 | 7 | 5 | 23 |
| BM25 + Large 10+10 | 8 | 4 | 23 |
| BM25 + Large 20+20 | 7 | 5 | 23 |

Final automated regression checks are pending. Historical byte-level GPU reproduction was observed in the current environment; identical bytes on other hardware or library versions are not guaranteed.

Final automated regression checks passed: Ruff linting,
Ruff formatting, mypy, and all 357 pytest cases.

## 10. Limitations and next steps

The 35 QA candidates are repeatedly inspected pilot data, not an independent evaluation set. Known-evidence hits do not establish exhaustive recall, sufficient evidence, answer correctness, or citation accuracy. No statistical superiority, production latency, or generalization claim is made. Only one fixed reranker and two candidate depths were evaluated. Raw LaTeX noise and truncation remain potential sources of retrieval errors.

Retain BM25-10 + CE as a strong economical baseline and BM25 + BGE-large (10+10) + CE as a candidate architecture prioritizing known-evidence coverage. Retain BM25 Stop/Stem without reranking as the single-stage baseline. Do not introduce more encoders or tune fusion weights on the same 35 QA. Complete the final automated regression checks. The separately controlled TeX-comment ablation is a follow-up experiment; it need not block the ML checkpoint report. Independent evidence annotation and evaluation should precede any final architecture selection or metric learning.

**Conclusion:** On this expanded pilot corpus, cross-encoder reranking improves observed MRR@10 over BM25 Stop/Stem for all tested arms. Hybrid Large at per-retriever depth 10 preserves all 35 known evidence hits in the final Top-10, while BM25-only reranking has the highest observed MRR@10 and a smaller scoring pool. Both are viable candidates for subsequent independent evaluation.
