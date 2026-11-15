# Hybrid Retrieval RRF v1 — Fixed-Weight Sparse–Dense Fusion

- **Project:** Scientific Research Assistant
- **Experiment date:** 2026-11-15
- **Status:** Fixed RRF v1 reproduced by the repository script; JSONL exported and read back successfully.
- **Repository branch / starting HEAD:** `feat/bm25-baseline` / `52365e9`.
- **Evaluation scope:** known annotated paragraph recovery, **not** independently validated evidence sufficiency.

## 1. Research question

Does an equal-weight Reciprocal Rank Fusion (RRF) of a strong lexical retriever (**BM25 + limited stop-word filtering + Snowball**) and a compact semantic retriever (**BAAI/bge-small-en-v1.5**) improve recovery of the annotated evidence paragraph compared with either component alone?

The experiment is intentionally **not tuned** on the 35 already-inspected questions. A hybrid is not presumed to outperform its components.

## 2. Fixed inputs

- **Corpus:** 482 raw-LaTeX paragraphs from seven arXiv papers (230 + 252); all documents are searched globally.
- **Queries:** 35 candidate QA items, each associated with one original `source_id` (not exhaustive relevance labels).
- **BM25 source:** `research/data/retrieval/bm25_preprocessing_v1.jsonl`, with the `stop_stem` configuration from `research/spikes/bm25_preprocessing_experiment.py`. BM25 full rankings are recomputed from the frozen corpus because that JSONL stores only the known-source rank and score; both are checked against saved values before fusion.
- **Dense source:** `research/data/retrieval/dense_baseline_v1.jsonl`, including *full* 482-paragraph ranking per query, from BGE-small-en-v1.5 at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- **Starting Git commit:** `52365e9` (`feat(retrieval): add reproducible dense baseline`). No changes to the archived QA, source paragraphs, original baselines, or evidence provenance.
- **Input integrity:** diagnostic run verified known BM25 ranks **and scores** and matching full Dense rankings; 35 unique questions and 482 documents.

## 3. Fusion method

For every paragraph \(d\), independently rank all 482 paragraphs by each retriever, then compute

\[
\operatorname{RRF}_{60}(d)
= \frac{1}{60 + r_{\mathrm{BM25}}(d)}
+ \frac{1}{60 + r_{\mathrm{Dense}}(d)}.
\]

- **Fusion constant:** `k=60`, fixed before inspection of RRF outcomes.
- **Weights:** 1 and 1 (no score calibration or weight optimization).
- **Candidate universe:** **all 482 paragraph IDs** for each query, not just top-10.
- **Tie-breaking:** decreasing fused score, then lexicographic `source_id`.
- **Retrieval measure:** rank of the *single annotated* known evidence `source_id`. Report Hit@1, @3, @5, @10, and MRR@10; no answer generation is evaluated.

## 4. Results

| Known-evidence metric | BM25 + Stop/Stem | BGE-small Dense | Equal-weight RRF (k=60) |
|---|---:|---:|---:|
| Hit@1 | **28/35 (80.00%)** | 17/35 (48.57%) | 22/35 (62.86%) |
| Hit@3 | **31/35 (88.57%)** | 24/35 (68.57%) | 30/35 (85.71%) |
| Hit@5 | **33/35 (94.29%)** | 26/35 (74.29%) | 32/35 (91.43%) |
| Hit@10 | **34/35 (97.14%)** | 32/35 (91.43%) | **34/35 (97.14%)** |
| MRR@10 | **0.8510** | 0.6203 | 0.7425 |

**RRF versus BM25 + Stop/Stem, per-query known-source rank:**

- **Improved:** 3 / 35.
- **Worsened:** 9 / 35.
- **Unchanged:** 23 / 35.
- **New Hit@10 successes:** none.
- **Lost Hit@10 successes:** none.

Thus, equal-weight fusion did **not** increase known-evidence top-10 coverage and substantially reduced top-1 accuracy and reciprocal rank relative to the stronger lexical retriever. The metric deltas are exploratory and do not establish a general claim about hybrid retrieval.

## 5. Case-level observations

| QA ID / question topic | BM25 rank | Dense rank | RRF rank | Observation |
|---|---:|---:|---:|---|
| `qa_08_5b_preliminary_0004` — gradient clipping 5.0 versus 1.0 | 1 | 69 | 9 | An exact numeric comparison found at rank 1 by BM25 is pushed out of the top-5 by equal-weight fusion. |
| `qa_pilot_0012` — Inception and modest training datasets | 1 | 14 | 5 | Dense promotes broadly related architecture descriptions; RRF degrades the original top-1 evidence. |
| `qa_pilot_0011` — factorization of Inception convolutions | 2 | 10 | 3 | Fusion mildly degrades ranking despite both models finding the annotated paragraph in top-10. |
| `qa_manual_topup_0001` — bidirectional annotation | 4 | 2 | 2 | An example where Dense improves the annotated-source rank. |
| `qa_pilot_0002` — two Batch Normalization limitations | 25 | 14 | 16 | Dense improves the fused rank relative to BM25, but evidence remains outside top-10. |
| `qa_08_5b_recovery_930be22e40ab` — varying RNN sequence lengths | 5 | 8 | 5 | The known-source rank is unchanged. Previously audited alternative sufficient evidence exists in Dense top-10; known-source metrics undercount this possible success. |

The **three query IDs with improved rank** are `qa_08_5b_preliminary_0001` (3→1), `qa_manual_topup_0001` (4→2), and `qa_pilot_0002` (25→16). Nine other queries worsened; the particularly damaging shifts are `qa_08_5b_preliminary_0004` (1→9) and `qa_pilot_0012` (1→5).

These observations are about **annotated paragraph ranks**. They are not independent S/P/T/N evidence labels for the final RRF output.

## 6. Interpretation and limitations

1. **Quality imbalance matters:** equal weights give substantial influence to a Dense ranking that is much weaker than BM25 on this fixed pilot. Complementarity *could* nevertheless be useful, but the observed top-10 known-source success sets overlap fully.
2. **This is not evidence that hybrids are generally inferior:** only one dense model, one fusion rule, and one small development set were tested. We have not assessed a union-of-candidates + cross-encoder reranking architecture.
3. **No post-hoc tuning:** adjusting RRF weights or `k` to maximize performance on these same 35 questions would risk overfitting; leave `k=60` as the frozen control.
4. **Incomplete labels:** an alternative paragraph may be scientifically sufficient even when the annotated `source_id` is ranked lower. For example, the earlier RNN-length evidence audit identified a likely sufficient alternative. Comprehensive evidence-level metrics need new annotations.
5. **Shared-corpus bias:** seven related papers and 35 candidate QA make this a pipeline diagnostic, not a representative evaluation of open-world scientific retrieval.
6. **Reproducibility:** `research/spikes/hybrid_rrf_baseline.py` checked both frozen baselines, recomputed complete BM25 Stop/Stem ranks, reproduced the diagnostic metrics, and exported `research/data/retrieval/hybrid_rrf_v1.jsonl` with 35 question records and full RRF rankings. Output readback completed successfully. Focused unit tests for `rrf_ranked_ids` remain a possible follow-up; no tests of final answer correctness were performed.

## 7. Research decision and next steps

- **Freeze this negative RRF control** before testing other models or parameters. Reproduction command: `uv run --locked python -m research.spikes.hybrid_rrf_baseline --output research/data/retrieval/hybrid_rrf_v1.jsonl` (refuses to overwrite an existing output).
- **BGE-large diagnostic has also been completed:** its Hit@1 was 20/35, Hit@10 was 31/35, and MRR@10 was 0.6474. It found the lone BM25-missed known paragraph at rank 10 (`qa_pilot_0002`), motivating candidate union rather than equal-rank fusion. These BGE-large results belong to a *separate diagnostic* and do not alter the frozen RRF v1. See `research/reports/dense_large_diagnostic_v1.md`.
- **Next pipeline alternative:** test **union of sparse and dense candidates → cross-encoder reranking → evidence validation**, if the pilot indicates adequate candidate coverage.
- **Later:** assess multiple retrievers only if they add independently useful candidates; strengthen the QA/evidence evaluation on new, independently checked questions before claims of generalization.

**Conclusion:** Fixed equal-weight RRF recovered the same 34/35 known evidence paragraphs within top-10 as BM25 + Stop/Stem but reduced Hit@1 from 28 to 22 and MRR@10 from 0.8510 to 0.7425. The result motivates improving candidate quality and checking evidence-level complementarity rather than tuning fusion weights against 35 familiar questions.

**RRF output SHA-256:** `bc34b4a0a26452b3339298e5389a27e0fb31f70e59939d9b34672750634f171d` (readback: PASSED).
