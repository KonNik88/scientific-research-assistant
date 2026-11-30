# BM25+ diagnostic comparison v1

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-16
**Status:** Read-only diagnostic completed; output consists of the recorded console results below. No separate ranking JSONL was saved.
**Baseline branch at experiment start:** `feat/bm25-baseline` (last reported commit `b12c22a`).

## 1. Question

Does replacing the fixed `BM25Okapi` lexical ranker with `BM25Plus` improve *known-evidence paragraph retrieval* in the existing 482-paragraph / 35-question QA pilot, without changing preprocessing or source data?

This is an exploratory comparison on a development set, **not** a held-out generalization test or an assessment of all sufficient evidence passages.

## 2. Fixed inputs and scoring

- Corpus: **482 paragraphs** from the existing frozen source-paragraph JSONL; **35 QA** with one annotated original `source_id` each.
- Lexical representation: the existing **`stop_stem`** preprocessing, applied identically to documents and questions.
- Resulting corpus: **2 empty tokenized paragraphs**; **median 43 tokens per paragraph**.
- Package: `rank-bm25==0.2.2`.
- **Okapi:** `BM25Okapi(k1=1.5, b=0.75, epsilon=0.25)`.
- **Plus:** `BM25Plus(k1=1.5, b=0.75, delta=1.0)`.
- Query token duplicates removed in input order, as in the frozen lexical experiment. Same corpus, QA, source-ID tie breaker, and known-evidence ranking procedure for both variants.
- The existing Okapi `stop_stem` ranks were regenerated and matched the **saved 35/35 ranks** in `research/data/retrieval/bm25_preprocessing_v1.jsonl` (`Saved BM25 baseline: VERIFIED`). The diagnostic did not check saved score equality and did not write a new JSONL artifact.

The BM25+ `delta` term in the installed implementation does **not** make these two variants a one-parameter ablation: BM25Plus and BM25Okapi also use different scoring/IDF behavior. In particular, changing `delta` alone should not change within-query document order in that implementation (its contribution is a document-independent offset).

## 3. Results

| Metric | BM25Okapi + stop/stem | BM25Plus + stop/stem | Plus minus Okapi |
|---|---:|---:|---:|
| Known-evidence Hit@1 | **28/35 (80.00%)** | 27/35 (77.14%) | −1 QA |
| Hit@3 | 31/35 (88.57%) | 31/35 (88.57%) | 0 |
| Hit@5 | 33/35 (94.29%) | **34/35 (97.14%)** | +1 QA |
| Hit@10 | 34/35 (97.14%) | 34/35 (97.14%) | 0 |
| MRR@10 | **0.8510** | 0.8376 | −0.0134 |

**Per-question changes:**

| QA | Okapi evidence rank | Plus evidence rank | Interpretation |
|---|---:|---:|---|
| `qa_pilot_0007` | 6 | 5 | Improvement, moves into top-5 |
| `qa_08_5b_preliminary_0009` | 1 | 2 | Regression from top-1 |

All other **33/35** known-evidence ranks were unchanged. Overall: improved **1**, worsened **1**, unchanged **33**.

**Crucial diagnostic:** `qa_pilot_0002` (Layer Normalization) remained **rank 25** in both variants, so BM25+ did not recover the only known-evidence miss at Hit@10. `qa_08_5b_preliminary_0004` (gradient clipping) and `qa_pilot_0012` (Inception) remained at **rank 1**.

**Coverage effect:** no newly retrieved known evidence at top-10 and no lost known evidence at top-10.

## 4. Interpretation and decision

On this pilot, replacing BM25Okapi with BM25Plus changes only **two** ranks, improves Hit@5 by one question, and reduces Hit@1 and MRR@10 slightly. Neither is uniformly better at every cutoff, but **there is no demonstrated overall reason to replace the strong BM25Okapi + stop/stem baseline**.

**Decision:** retain `BM25Okapi + stop_stem` as the frozen lexical reference. Do not tune BM25+ parameters on these 35 questions or add another retrieval subsystem solely for this result. Keep this diagnostic report as the record of the alternative tested.

Future work can compare `BM25L`, preferably after verifying the exact third-party implementation, or test other lexical formulations on independently reviewed evaluation data. The next priority is **Candidate Union**: measure unique candidate counts and incremental coverage of known evidence when combining the frozen BM25 baseline with Dense models. The diagnostic BGE-large run indicates that BM25 top-10 ∪ BGE-large top-10 includes **35/35 original evidence sources**, but independent sufficiency judgments and a larger evaluation set are required before generalizing.

## 5. Limitations

- Only **35** related, source-derived QA and **one nominated source** per question; different paragraphs could also contain sufficient evidence.
- The same diagnostic set informed earlier preprocessing decisions, so this comparison must not be reported as unbiased generalization performance.
- Differences of a single question are unstable at this sample size; no significance claim is warranted.
- The comparison was run in an interactive read-only command, **not** a standalone committed `BM25Plus` experiment module. It can be reproduced from the reported corpus, preprocessing and parameters; a separate program is not justified unless needed for subsequent experiments.
- Citation/LaTeX structural concerns identified in the previous audit remain unchanged; this experiment does not rewrite evidence or offsets.
