# Hybrid RRF Corpus Scaling v1

**Project:** Scientific Research Assistant

**Date:** 2026-11-24

**Branch:** `feat/hybrid-corpus-scaling`

**Starting commit:** `f5d196b` — BM25 preprocessing corpus scaling.

**Status:** Exploratory RRF experiments completed; independent evidence verification pending.

## 1. Objective

Evaluate fixed equal-weight Reciprocal Rank Fusion (RRF) on the expanded source corpus and determine whether combining BM25 Stop/Stem with either of the two previously evaluated BGE encoders improves known-evidence recovery relative to the individual retrievers.

The experiment retains the historical RRF configuration. No fusion weights, fusion constant, or model parameters are optimized on the 35 existing QA candidates.

## 2. Data and experimental controls

| Configuration | Papers | Source paragraphs | QA candidates |
|---|---:|---:|---:|
| Historical | 7 | 482 | 35 |
| Expanded | 22 | 1,403 | 35 |

The expanded corpus consists of four JSONL files in `research/data/qa_pilot/`:

- `source_paragraphs.jsonl`
- `source_paragraphs_research08_5b.jsonl`
- `source_paragraphs_depth1_batch01_v1.jsonl`
- `source_paragraphs_depth1_batch02_v1.jsonl`

The QA input is `qa_combined_candidates_v2.jsonl`. The original questions, known evidence identifiers, and raw LaTeX source records are unchanged. No additional text cleaning or model training is introduced. Each question has one annotated known evidence identifier; labels are not exhaustive and independent evidence verification remains pending.

The expanded BM25 reference is `bm25_preprocessing_corpus22_v1.jsonl`, mode `stop_stem`. Dense rankings are loaded from `dense_corpus22_small_v1.jsonl` and `dense_corpus22_large_v1.jsonl`. See the preceding corpus expansion, BM25 preprocessing, and dense scaling reports for data provenance, encoder revisions, and individual retriever configurations.

## 3. Fusion method and implementation

For each question, BM25 Stop/Stem rankings are recomputed over the selected corpus and checked against the saved known-evidence rank and score. Dense rankings are read from the corresponding saved retrieval artifact. Both rankings must be complete permutations of the same source IDs.

The fused score is

\[
\operatorname{RRF}_{60}(d)=\frac{1}{60+r_{\mathrm{BM25}}(d)}+\frac{1}{60+r_{\mathrm{Dense}}(d)}.
\]

Ranks are one-based. Both retrievers have equal weight. The fusion constant is `k=60`; fusion uses full rankings, not truncated candidate lists. The output is sorted by descending RRF score, then lexicographic source ID for deterministic tie-breaking.

`research/spikes/hybrid_rrf_baseline.py` now accepts repeated `--source-file` arguments and selected `--bm25-file` and `--dense-file` inputs. Selected retrieval artifact hashes are checked against pinned values. The original default configuration and its historical metric assertions are retained. No changes to the RRF scoring function are required.

The output records known-evidence ranks for both components and RRF, the full fused ranking, top-10 provenance, model metadata, and the QA verification status.

## 4. Historical reproduction

The original 482-paragraph BM25 Stop/Stem + BGE-small RRF experiment was reproduced with the modified CLI.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 Stop/Stem | 28/35 | 31/35 | 33/35 | 34/35 | 0.8510 |
| BGE-small | 17/35 | 24/35 | 26/35 | 32/35 | 0.6203 |
| RRF Small | 22/35 | 30/35 | 32/35 | 34/35 | 0.7425 |

Compared with BM25 Stop/Stem, RRF improved three known-evidence ranks, worsened nine, and left 23 unchanged.

The reproduction output SHA-256 is `bc34b4a0a26452b3339298e5389a27e0fb31f70e59939d9b34672750634f171d`. It matches the historical `hybrid_rrf_v1.jsonl` from the 2026-11-16 handoff archive, establishing byte-identical reproduction of that artifact in the current run.

## 5. Expanded corpus results

All results below use the same 1,403 source paragraphs and 35 QA candidates.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Raw BM25 | 19/35 | 29/35 | 30/35 | 31/35 | 0.6860 |
| BM25 Stop | 21/35 | 27/35 | 31/35 | 32/35 | 0.7088 |
| BM25 Stem | 22/35 | 30/35 | 31/35 | 33/35 | 0.7431 |
| BM25 Stop/Stem | 27/35 | 31/35 | 32/35 | 34/35 | 0.8338 |
| BGE-small | 17/35 | 24/35 | 26/35 | 31/35 | 0.6057 |
| BGE-large | 20/35 | 24/35 | 26/35 | 30/35 | 0.6436 |
| RRF Small | 22/35 | 29/35 | 33/35 | 33/35 | 0.7448 |
| RRF Large | 23/35 | 29/35 | 32/35 | 33/35 | 0.7552 |

Both RRF configurations outperform their corresponding standalone dense retrievers on the reported metrics. Neither exceeds BM25 Stop/Stem in Hit@1, Hit@3, Hit@10, or MRR@10. RRF Small improves Hit@5 by one question relative to BM25 Stop/Stem; RRF Large matches it at that depth.

Compared with BM25 Stop/Stem, MRR@10 decreases by 0.0890 for RRF Small and 0.0786 for RRF Large (approximately 10.7% and 9.4% relative decreases). RRF Large improves Hit@1 and MRR@10 relative to RRF Small, but has one fewer Hit@5 success and equal Hit@10.

Historical-to-expanded RRF Small MRR@10 changes from 0.7425 to 0.7448, while Hit@10 decreases from 34/35 to 33/35. There is no corresponding historical RRF Large run in this comparison.

## 6. Per-query analysis

Both expanded fusion configurations improve seven known-evidence ranks, worsen eight, and leave twenty unchanged relative to BM25 Stop/Stem.

| Cutoff | Small lost | Small gained | Large lost | Large gained |
|---|---:|---:|---:|---:|
| 1 | 8 | 3 | 7 | 3 |
| 3 | 2 | 0 | 3 | 1 |
| 5 | 1 | 2 | 2 | 2 |
| 10 | 1 | 0 | 1 | 0 |
| 20 | 0 | 1 | 0 | 1 |

The three new top-1 successes in both configurations are `qa_08_5b_preliminary_0001`, `qa_manual_topup_0002`, and `qa_08_5b_preliminary_0009`.

Selected cases (one-based known-evidence ranks):

| QA | BM25 Stop/Stem | BGE-small | BGE-large | RRF Small | RRF Large |
|---|---:|---:|---:|---:|---:|
| `qa_08_5b_preliminary_0004` | 1 | 191 | 149 | 19 | 19 |
| `qa_pilot_0002` | 26 | 14 | 10 | 16 | 15 |
| `qa_manual_topup_0001` | 8 | 3 | 3 | 4 | 3 |
| `qa_08_5b_recovery_930be22e40ab` | 7 | 11 | 14 | 5 | 5 |
| `qa_pilot_0012` | 1 | 14 | 14 | 5 | 6 |
| `qa_pilot_0011` | 1 | 10 | 11 | 3 | 3 |
| `qa_qwen3_8b_df71343494b1` | 1 | 10 | 26 | 2 | 5 |

The first case illustrates a limitation of equal-weight rank fusion when a strong lexical match is ranked poorly by the dense retriever. Both fused rankings move the annotated evidence from rank 1 to rank 19. The second illustrates the reverse: the BGE-large top-10 success is not retained in the fused top 10.

Conversely, `qa_08_5b_recovery_930be22e40ab` improves to rank 5 under both RRF configurations, better than either component. These cases demonstrate both positive and negative effects of agreement-based rank fusion. They do not establish whether other retrieved paragraphs provide sufficient evidence.

## 7. Candidate union and fusion losses

| Depth per retriever | BM25 Stop/Stem alone | Union with BGE-small | Union with BGE-large |
|---|---:|---:|---:|
| 1 | 27/35 | 27/35 | 30/35 |
| 3 | 31/35 | 32/35 | 32/35 |
| 5 | 32/35 | 33/35 | 33/35 |
| 10 | 34/35 | 34/35 | 35/35 |
| 20 | 34/35 | 35/35 | 35/35 |

At depth 10, the Small union contains `qa_08_5b_preliminary_0004` evidence that falls outside the RRF top 10. The Large union contains two such evidence records, for `qa_08_5b_preliminary_0004` and `qa_pilot_0002`.

Candidate union coverage is not directly comparable with Hit@10 of a ranked output: the union of two top-10 lists may contain up to 20 unique passages per question. The observed 35/35 coverage is recovery of known IDs, not a validated relevance or answer-quality metric.

Nevertheless, the union provides a useful candidate-generation baseline for a separate cross-encoder reranking stage, where final ranking can be evaluated at the same output depth as BM25 and RRF.

## 8. Reproducibility and artifact integrity

Run from the repository root with the locked environment. Historical reproduction (use a fresh output path):

```bash
uv run --locked python -m research.spikes.hybrid_rrf_baseline \
  --output ../sra_hybrid_rrf_reproduction.jsonl
```

Expanded runs (use fresh output paths; existing artifacts must not be overwritten):

```bash
for model in small large; do
  uv run --locked python -m research.spikes.hybrid_rrf_baseline \
    --source-file source_paragraphs.jsonl \
    --source-file source_paragraphs_research08_5b.jsonl \
    --source-file source_paragraphs_depth1_batch01_v1.jsonl \
    --source-file source_paragraphs_depth1_batch02_v1.jsonl \
    --bm25-file bm25_preprocessing_corpus22_v1.jsonl \
    --dense-file "dense_corpus22_${model}_v1.jsonl" \
    --output "../sra_hybrid_rrf_corpus22_${model}_reproduction.jsonl"
done
```

All listed retrieval artifacts are under `research/data/retrieval/`.

| Input or output | SHA-256 |
|---|---|
| `bm25_preprocessing_corpus22_v1.jsonl` | `59029d0e17ca5af0603b04e5e49e04282ecd71afa3936d7b37e7b69c2c1cdbd3` |
| `dense_corpus22_small_v1.jsonl` | `c9b3528476191b606bd2e94692ac27c90836d43717ff44b8f43b1fa9b4c678d6` |
| `dense_corpus22_large_v1.jsonl` | `26a59096edb070c6fcffa233f753c4799ac4d61e2e51dca3942746b77a41f13d` |
| `hybrid_rrf_corpus22_small_v1.jsonl` | `c2b211499d534fa57101546567456b7004afa201d2f5dcd52dc6e0de4cc18d85` |
| `hybrid_rrf_corpus22_large_v1.jsonl` | `9919b9f2eaef3f0d86e1372df188fe645841c0689cb76d7b67c6a28420339744` |

Both expanded output files contain 35 QA records and passed readback. Subsequent diagnostics verified matching known-evidence identifiers and lexical ranks between configurations, 1,403 unique ranked source IDs per query, and agreement between saved fused ranks and positions of known evidence.

Seven RRF unit test cases cover identical rankings, score computation, deterministic tie-breaking, and invalid rankings or fusion constants. The full repository checks at the end of the fusion diagnostics passed: Ruff, formatting, mypy (89 source files), and pytest (348 tests).

## 9. Limitations and next steps

- Evaluation uses a small, repeatedly inspected QA set with one known evidence ID per question. Other relevant or sufficient passages may exist. No generalization or statistical superiority claim is made.
- The experiment evaluates fixed equal-weight RRF with complete rankings and `k=60`; it does not rule out other fusion weights, truncation depths, or fusion methods.
- No new TeX cleaning, evidence annotation, answer generation, or cross-encoder evaluation is included in this experiment.
- Candidate coverage at a wider depth does not establish ranking quality at a smaller output depth.

Retain equal-weight RRF as a reproducible experimental baseline, without selecting additional fusion parameters on the same pilot questions. Next, evaluate a fixed cross-encoder on BM25-only candidates and on unions of BM25 and dense candidates. Compare candidate depths 10 and 20 under explicit budgets, including the lexical-only control at matching depths where needed. Report candidate coverage, final Hit@k/MRR@10, candidate counts, and truncation effects separately.

**Conclusion:** Fixed equal-weight RRF is less effective than the strongest observed standalone lexical configuration for most reported metrics on this expanded pilot corpus. Dense retrieval nevertheless contributes complementary candidates, motivating controlled experiments with candidate union and cross-encoder reranking. The final architecture remains subject to evaluation on independently verified evidence.
