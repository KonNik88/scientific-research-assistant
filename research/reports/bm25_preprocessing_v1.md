# BM25 Preprocessing v1 — Controlled Lexical Normalization Pilot

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-14
**Status:** Exploratory diagnostic comparison; not an independently validated retrieval benchmark
**Starting implementation:** `feat/bm25-baseline`, following BM25 baseline commit `b906396` and evidence-audit commit `74c0bc6`
**Preprocessing implementation commit:** `a70125d` (`feat/bm25-baseline`)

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
- Full local checks reported: **336 passed** in pytest, Ruff check passed, mypy passed for **82 source files**. The preprocessing experiment was committed as `a70125d`; pre-commit Ruff, format, and mypy checks passed.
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

1. Keep this fixed comparison and its committed results unchanged; avoid further stop-word/stemming tuning on the 35 QA.
2. Record the read-only LaTeX representation audit (Section 8); do not introduce generic LaTeX-to-text conversion or modify original `raw_latex` and provenance.
3. Implement one fixed dense-retrieval baseline over the same paragraphs, using the existing known-evidence evaluation protocol; compare with both lexical BM25 variants. Keep BM25+ optional as a later independent comparison.
4. Follow with a minimal sparse+dense hybrid comparison and expand independently reviewed QA/evidence annotations before claiming general retrieval or answer-grounding quality.


## 8. Post-experiment LaTeX representation audit (read-only)

**Purpose.** Determine whether raw TeX markup produces enough lexical noise to justify a separate BM25 cleanup variant, while checking whether a generic LaTeX-to-text conversion can preserve scientific notation. **This was diagnostic inspection, not an additional ranking experiment.** All 482 exported paragraphs and their source offsets remain unchanged.

### 8.1 Corpus-wide command census

A simple regular expression (`\\([A-Za-z@]+)`) identified TeX control-word names in the two frozen source-paragraph JSONL files:

| Diagnostic count | Observed |
|---|---:|
| Total paragraphs | 482 |
| Paragraphs with at least one TeX command | 344 (71.4%) |
| Paragraphs containing one of the selected formatting commands | 36 (7.5%) |
| Paragraphs containing one of the selected citation **or internal-reference** commands | 212 (44.0%) |
| Distinct command names | 121 |

Selected command frequencies (occurrences, **not** document counts): `cite` 136, `ref` 126, `citep` 103, `times` 72, `mbox` 63, `citet` 39, `footnote` 35, `emph` 34, `textit` 28, `eqref` 19, `ora` 15, `ola` 11, `textbf` 11. The formatting and citation/reference categories overlap, and the category membership was limited to explicit command-name lists; the percentages should not be interpreted as exact shares of all formatting or citation constructs.

A separate regex-based count of recognized citation commands and their bibliography-key arguments found **138/482 paragraphs (28.6%)**, **273 citation-command matches**, and **423 tokens originating from citation-key arguments** out of **32,334 tokens** in the raw paragraph corpus (approximately **1.31%**). This estimate excludes citation command names and may miss nonstandard/nested syntax. The discrepancy between 138 and 212 paragraphs is expected: the broader 212 count also includes internal references such as `\ref` and `\eqref`.

### 8.2 Manual conversion audit

`pylatexenc.latex2text.LatexNodes2Text` was applied in memory to the *known evidence* paragraphs for the four previously audited QA cases:

| QA | Raw to converted tokens | Observation |
|---|---:|---|
| `qa_08_5b_recovery_930be22e40ab` | 96 → 90 | `\textit{encode}` and `\textit{decode}` retain the words while formatting commands disappear; mathematical typography changes |
| `qa_manual_topup_0001` | 104 → 87 | Different user-defined macro expressions `\ora{h}_j` and `\ola{h}_j` both become `h_j`; `\eqref{...}` becomes an unresolved `<ref>` placeholder |
| `qa_pilot_0011` | 89 → 88 | `\times` converts to `×`; surrounding scientific prose remains unchanged |
| `qa_pilot_0002` | 92 → 92 | The source paragraph contains no markup requiring conversion and remains unchanged |

**Material issue:** generic conversion collapses two distinct mathematical notations in the bidirectional-encoder example. Although the nearby prose still distinguishes forward and backward hidden states, the mathematical expressions are no longer distinct. Unresolved internal-reference identifiers are also lost in the converted text. These transformations are therefore not safe as a general replacement for original evidence.

### 8.3 Decision and limitation

**Decision:** do **not** introduce an automatic `LatexNodes2Text` BM25 preprocessing variant or blanket citation-key removal at this stage. Raw TeX remains the immutable, provenance-bearing evidence source; its lexical search representation may be changed only in explicitly measured future experiments. The citation-key arguments represent a small measured fraction of raw tokens, but **this does not establish that removing them has no ranking effect**. Likewise, 36 formatting-affected paragraphs alone do not prove that cleanup would be useless. The current diagnostics simply provide insufficient justification for the added complexity and potential scientific-notation loss.

The next priority is a **single controlled dense-retrieval baseline** on the same 482 paragraphs and 35 QA, then analysis of sparse vs. dense retrieval errors. The 35 QA remain a development/diagnostic set; independent relevance/evidence annotation will be needed before making claims about general retrieval effectiveness.
