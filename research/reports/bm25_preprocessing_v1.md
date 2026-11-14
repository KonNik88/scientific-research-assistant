# BM25 Preprocessing v1 — Controlled Lexical Normalization Pilot

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-14
**Status:** Exploratory diagnostic comparison; not an independently validated retrieval benchmark
**Starting implementation:** `feat/bm25-baseline`, following BM25 baseline commit `b906396` and evidence-audit commit `74c0bc6`

## 1. Objective

Assess how two fixed lexical transformations — a **small explicit English stop-word list** and **English Snowball stemming** — affect the rank of the **known source paragraph** for the existing pilot QA questions. The objective is to characterize the effect of preprocessing, not to optimize retrieval quality on a held-out benchmark.

The original BM25 baseline (`research/spikes/bm25_baseline.py`, `research/data/retrieval/bm25_baseline_v1.jsonl`) is unchanged.

## 2. Fixed experimental data and protocol

- **Corpus:** 482 exported `RawParagraph` records from seven arXiv papers, aggregated from two existing JSONL files; all 482 `source_id` values remain in the index in every condition.
- **Queries:** 35 questions from `qa_combined_candidates_v2.jsonl`, associated with 30 distinct known source paragraphs.
- **Retrieval scope:** all seven papers, no filtering by the known paper.
- **Retriever:** `rank-bm25==0.2.2`, `BM25Okapi`, `k1=1.5`, `b=0.75`, `epsilon=0.25`.
- **Basic tokenization:** lowercase plus regex `[a-z0-9]+(?:_[a-z0-9]+)*` on `raw_latex` and questions. Original source texts and provenance metadata are not modified.
- **Queries:** repeated terms removed **after** each preprocessing transformation, preserving first occurrence. Document term frequencies are retained.
- **Tie-breaking:** decreasing BM25 score, then increasing `source_id`.
- **Evaluation:** known-evidence Hit@1/3/5/10, and MRR@10 (rank >10 contributes zero); these are not exhaustive evidence-relevance metrics.

**Input SHA-256 hashes** (from the frozen BM25 v1 dataset):

| Input JSONL | SHA-256 |
|---|---|
| `research/data/qa_pilot/source_paragraphs.jsonl` | `99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963` |
| `research/data/qa_pilot/source_paragraphs_research08_5b.jsonl` | `961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445` |
| `research/data/qa_pilot/qa_combined_candidates_v2.jsonl` | `a380a375bb040ba60a42a89bf6863535a93fada7c600bb9c2038fa138dc800a4` |

## 3. Compared configurations

The experiment is a **2×2 factor design**, not a sequential search for the best settings:

| Mode | Limited stop-word removal | Snowball stemming |
|---|---|---|
| `baseline` | No | No |
| `stop` | Yes | No |
| `stem` | No | Yes |
| `stop_stem` | Yes | Yes |

The stop-word list is defined explicitly in `bm25_preprocessing_experiment.py`. It is intentionally much smaller than the external `stop-words` library list (1,333 entries), which was rejected after inspection because it removes scientifically important words including `length`, `same`, `must`, `contain`, `information`, and negations. The retained explicit list preserves `no`, `not`, `never`, `without`, as well as terms such as `length`, `same`, and `must`.

Stemming uses the English Snowball implementation from `snowballstemmer`; it applies only to alphabetic tokens, leaving mixed alphanumeric or underscore-containing tokens such as `sigma_i` unchanged. In the combined mode, stop words are removed **before** stemming. The `stop` and `stem` modes each apply one independent transformation relative to baseline.

## 4. Results

| Metric | `baseline` | `stop` | `stem` | `stop_stem` |
|---|---:|---:|---:|---:|
| Known-evidence Hit@1 | 21/35 (60.00%) | 23/35 (65.71%) | 24/35 (68.57%) | **28/35 (80.00%)** |
| Hit@3 | 29/35 (82.86%) | 28/35 (80.00%) | 30/35 (85.71%) | **31/35 (88.57%)** |
| Hit@5 | 30/35 (85.71%) | 30/35 (85.71%) | **33/35 (94.29%)** | **33/35 (94.29%)** |
| Hit@10 | 31/35 (88.57%) | 32/35 (91.43%) | **34/35 (97.14%)** | **34/35 (97.14%)** |
| MRR@10 | 0.7207 | 0.7434 | 0.7833 | **0.8510** |
| Empty tokenized documents | 0 | 2 | 0 | 2 |
| Known evidence with nonpositive score | 0 | 0 | 0 | 0 |

Compared with the unmodified baseline, `stop_stem` raises Hit@1 by **7 questions** and Hit@10 by **3 questions**, while its MRR@10 is higher by **0.1303**. Relative to `stem` alone, the combined method raises Hit@1 by 4 questions, leaves Hit@5 and Hit@10 unchanged, and improves MRR@10 by 0.0677.

Of 35 queries, the known-source rank relative to baseline improved / worsened / stayed equal for:

| Mode | Improved | Worsened | Unchanged |
|---|---:|---:|---:|
| `stop` | 5 | 6 | 24 |
| `stem` | 8 | 3 | 24 |
| `stop_stem` | 12 | 2 | 21 |

**Important:** these figures concern exact known-source ranks; they are not measurements of all sufficient evidence, scientific correctness, or downstream answer quality.

## 5. Diagnostic cases and plausible mechanisms

| QA ID | Baseline rank | Stop | Stem | Stop+Stem | Observation |
|---|---:|---:|---:|---:|---|
| `qa_08_5b_recovery_930be22e40ab` | 47 | 51 | 4 | 5 | Snowball adds matching stems `decod`, `encod`, `propos`, `sequenc` between question and known source. |
| `qa_manual_topup_0001` | 30 | 21 | 10 | 4 | Stemming adds `contain` among overlapping terms; combined processing moves known evidence into top-5. |
| `qa_pilot_0011` | 19 | 7 | 2 | 2 | Stemming adds `aggress` and `dimens` to overlap; result still requires careful distinction between efficiency, parameter count, and end-to-end quality. |
| `qa_pilot_0002` | 14 | 17 | 20 | 25 | All transformations **worsen** known-evidence rank; no new overlapping stems were observed. |

These token-overlap observations are consistent with some changes but **do not establish full causal explanations**: preprocessing also changes document term frequency, document length, collection-wide document frequency and IDF, and therefore the ordering of all candidates. In particular, `qa_pilot_0002` demonstrates that a transformation can worsen ranking without creating new overlap with its known evidence.

The previous qualitative audit of four cases identified a preliminarily sufficient alternative passage at rank 4 for the RNN length question under the **unmodified** BM25 baseline. The corresponding evidence-sufficiency judgments have **not** been re-evaluated for the new preprocessing modes. Better known-source rank should therefore not be read as better evidence sufficiency.

## 6. Reproducibility and integrity checks

- Experiment module: `research/spikes/bm25_preprocessing_experiment.py`.
- Output: `research/data/retrieval/bm25_preprocessing_v1.jsonl`, **35 records**, with one known-source rank and score for each of the four modes per QA.
- Output SHA-256 (local run, 2026-11-14): `d36ac713bfdf6dbd3f25d6529a7888a71c8cfa9e06d1874e4a30bbe7d8adf833`.
- Readback: **PASSED** — 35 unique QA IDs, exact QA/source mapping, four result modes per QA, finite scores and ranks within 1–482.
- The recomputed `baseline` ranks **and scores** match the saved `bm25_baseline_v1.jsonl` for all 35 questions (score comparison with floating-point tolerance).
- Full local checks reported: **336 passed** in pytest, Ruff check passed, mypy passed for **82 source files**. A separate commit has not yet been recorded for this experiment.
- The original BM25 code and results were not changed. Input JSONL were not rewritten. Document identity and provenance remain anchored to the original `source_id` records.

**Reproduction** (use a new output name: the script opens its output in exclusive-create mode):

```bash
uv run --locked python -m research.spikes.bm25_preprocessing_experiment \
  --output research/data/retrieval/bm25_preprocessing_v1_reproduced.jsonl
sha256sum research/data/retrieval/bm25_preprocessing_v1_reproduced.jsonl
```

The above hash comparison assumes identical frozen input JSONL, script, library versions, and the lockfile. The result JSONL should be committed explicitly (`research/data/` is ignored by default), retaining the existing `.gitattributes` LF rule for `research/data/retrieval/*.jsonl`.

## 7. Interpretation and next steps

This pilot supports a limited observation: **in this particular paragraph corpus and source-derived QA set**, the combined stop-word filter and Snowball stemmer produced the best of the four tested known-evidence rankings by Hit@1 and MRR@10, tied with stemming-only on Hit@5 and Hit@10. It also failed to improve one previously audited Layer Normalization case.

The sample is small, includes related questions and repeated sources, and was already examined before the preprocessing rules were chosen. This makes it a **development/diagnostic set**, not an unbiased held-out test. Differences of a few QA correspond to substantial percentage-point changes. No independent completeness or scientific sufficiency annotation is available. Do not claim a general improvement in scientific evidence retrieval or treat the chosen preprocessing as universally optimal.

**Next steps:**

1. Commit this fixed comparison and its report without further stop-word/stemming tuning on the 35 QA.
2. If investigating LaTeX normalization, treat it as a separate, narrowly specified representation experiment; preserve original `raw_latex` and provenance, and audit whether mathematical notation is lost.
3. Compare BM25 versus BM25+ with fixed text processing and a predeclared evaluation protocol; do not conflate preprocessing changes with algorithm changes.
4. Build a broader, independently reviewed scientific QA/evidence evaluation set before making claims about dense, hybrid, citation-aware, or answer-grounding quality.
