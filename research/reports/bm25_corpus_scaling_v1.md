# BM25 Corpus Scaling v1 — Known-Evidence Retrieval on 482 vs 1,403 Paragraphs

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-21
**Branch:** `feat/bm25-corpus-scaling`
**Starting Git commit:** `9466e90` (corpus expansion report committed; scaling changes not yet committed)
**Status:** Controlled corpus-scaling diagnostic; not an independently validated retrieval benchmark.

## 1. Objective

Assess how enlarging the candidate corpus affects the paragraph-level BM25 ranks of **the same 35 annotated source paragraphs**. The comparison uses the original 482-paragraph corpus and an expanded 1,403-paragraph corpus, while retaining the QA set and the BM25 implementation and parameters.

This is a **known-evidence ranking** experiment, not an evaluation of exhaustive evidence recall, answer correctness, or retrieval on new questions.

## 2. Data and experimental controls

| Component | Original run | Expanded run |
|---|---:|---:|
| Scientific papers | 7 | 22 |
| Indexed `RawParagraph` records | 482 | 1,403 |
| Additional records | — | 921 |
| QA candidates | 35 | 35 |
| Unique annotated source paragraphs in QA | 30 | 30 |

**Source files** (relative to `research/data/qa_pilot/`):

- Both runs: `source_paragraphs.jsonl` and `source_paragraphs_research08_5b.jsonl`.
- Expanded run additionally: `source_paragraphs_depth1_batch01_v1.jsonl` (311 records) and `source_paragraphs_depth1_batch02_v1.jsonl` (610 records).
- Same questions and annotations for both: `qa_combined_candidates_v2.jsonl`.

**Input checksums already established in the project:**

| Input | SHA-256 |
|---|---|
| `source_paragraphs.jsonl` | `99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963` |
| `source_paragraphs_research08_5b.jsonl` | `961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445` |
| `source_paragraphs_depth1_batch01_v1.jsonl` | `bd128e341836956db0e545f3f0de95ff48adf2432474e701131d0e133fd8d757` |
| `source_paragraphs_depth1_batch02_v1.jsonl` | `bac53ed3c6ed823c33b32b4851fd97b398754adce8fac1b2f5e166a7fe7a02d6` |
| `qa_combined_candidates_v2.jsonl` | `a380a375bb040ba60a42a89bf6863535a93fada7c600bb9c2038fa138dc800a4` |

The expansion retained the original source records and identifiers; a previous integrity check found **1,403 unique `source_id` values**, without overlapping paragraph intervals in the new Batch 02 papers. No QA records were changed.

## 3. Retrieval method

- Library: `rank-bm25==0.2.2`, `BM25Okapi`.
- Parameters: `k1=1.5`, `b=0.75`, `epsilon=0.25`.
- Index unit: one exported `RawParagraph`; index text is `raw_latex`.
- Tokenization: lowercase regex `[a-z0-9]+(?:_[a-z0-9]+)*`; no stemming, stop-word removal, or LaTeX normalization.
- Query processing: same tokenizer, with duplicate query tokens removed while preserving order.
- Ranking: descending BM25 score; deterministic ascending `source_id` tie-break.
- Each query is searched against **all** paragraphs in its run, without restricting retrieval to the known source paper.
- Evaluation target: the rank of the one `source_id` attached to each QA. `Hit@k` counts ranks at most `k`; `MRR@10` uses `1 / rank` for ranks 1–10 and zero otherwise.

The CLI was extended with a repeatable optional `--source-file FILENAME` argument. **Without this argument**, the script still indexes the original two source files. The ranking method, QA set, and output schema were not changed. Because BM25 is fitted anew for each corpus, **IDF and document-length statistics are recalculated**: this comparison does not isolate the effect of additional candidates from changes in BM25 collection statistics.

## 4. Aggregate results

| Known-evidence metric | 482 paragraphs | 1,403 paragraphs | Change |
|---|---:|---:|---:|
| Hit@1 | 21/35 (60.00%) | 19/35 (54.29%) | −2 queries (−5.71 pp) |
| Hit@3 | 29/35 (82.86%) | 29/35 (82.86%) | 0 |
| Hit@5 | 30/35 (85.71%) | 30/35 (85.71%) | 0 |
| Hit@10 | 31/35 (88.57%) | 31/35 (88.57%) | 0 |
| MRR@10 | 0.7207 | 0.6860 | −0.0347 (rounded) |
| Zero-score annotated evidence | 0/35 | 0/35 | 0 |

At the **same fixed 35 questions**, the expanded corpus preserves aggregate Hit@3, Hit@5, and Hit@10, but reduces Hit@1 and MRR@10. Unchanged aggregate Hit@k does **not** imply unchanged membership or ordering of the corresponding top-k sets.

## 5. Per-query rank changes

Comparison of the two saved per-query JSONL files yielded:

| Direction | QA count |
|---|---:|
| Rank unchanged | 28/35 |
| Rank worsened | 5/35 |
| Rank improved | 2/35 |

**Cutoff crossings** (old → new):

| Cutoff | Lost known-evidence hit | Gained known-evidence hit |
|---|---:|---:|
| Top-1 | 2 | 0 |
| Top-3 | 1 | 1 |
| Top-5 | 0 | 0 |
| Top-10 | 0 | 0 |

**All seven changed ranks:**

| QA ID | Original rank | Expanded rank | Δ rank |
|---|---:|---:|---:|
| `qa_08_5b_recovery_930be22e40ab` | 47 | 128 | +81 |
| `qa_manual_topup_0001` | 30 | 81 | +51 |
| `qa_pilot_0011` | 19 | 13 | −6 |
| `qa_08_5b_preliminary_0009` | 2 | 5 | +3 |
| `qa_pilot_0006` | 1 | 2 | +1 |
| `qa_manual_topup_0002` | 1 | 2 | +1 |
| `qa_pilot_0008` | 4 | 3 | −1 |

The two largest deteriorations (47 → 128, 30 → 81) concern annotated sources **already outside top-10**. Thus, they change full ranks but do not contribute to the change in truncated MRR@10. Within top-10, MRR is affected by two 1 → 2 shifts, one 2 → 5 shift, and one compensating 4 → 3 improvement.

A changed known-evidence rank is not necessarily a change in evidentiary sufficiency. An alternative paragraph might support the same answer, but the present comparison does not independently assess this.

## 6. Interpretation and limitations

1. **Preliminary stability, not generalization.** The same 35 questions are evaluated before and after corpus expansion; there are no held-out questions drawn from the 15 newly added papers.
2. **Single annotated evidence per QA.** The corpus may contain other sufficient passages. Hit@k and MRR@10 here measure ranking of that specified source, not exhaustive relevant-document retrieval.
3. **Pending verification.** All 35 QA candidates remain preliminary (`verification_status=pending`); independently adjudicated evidence labels are unavailable.
4. **Small and thematically related dataset.** Observed differences are descriptive, not statistical proof of robust performance in arbitrary scientific corpora.
5. **Two coupled changes when corpus grows.** More competing paragraphs enter the ranking, and BM25 corpus statistics (including IDF) change. The experiment does not causally attribute rank movements to either mechanism.
6. **Extraction artifacts remain.** `RawParagraph` may include TeX control directives, and some short paragraphs depend on adjacent math or lists. The corpus expansion audit found **at least 24 structural-only candidates** under a limited heuristic; this is not an exhaustive error count.
7. **No alternative-evidence relabeling.** Prior qualitative sufficiency observations for some low-ranked baseline queries were not repeated or validated on the expanded top-10; the original known-evidence metrics are left unchanged.

**Bounded conclusion:** On this frozen QA set, tripling the paragraph candidate pool leaves known-evidence Hit@10 at 31/35 while lowering Hit@1 from 21/35 to 19/35 and MRR@10 from 0.7207 to 0.6860. Twenty-eight annotated sources retain exactly the same full rank. This supports a limited descriptive claim of ranking stability for many queries; it does not establish robust scientific evidence retrieval.

## 7. Reproducibility and checks

**Original corpus** (default behavior):

```bash
uv run --locked python -m research.spikes.bm25_baseline
```

**Expanded corpus** (saved output from the reported experiment):

```bash
uv run --locked python -m research.spikes.bm25_baseline \
  --source-file source_paragraphs.jsonl \
  --source-file source_paragraphs_research08_5b.jsonl \
  --source-file source_paragraphs_depth1_batch01_v1.jsonl \
  --source-file source_paragraphs_depth1_batch02_v1.jsonl \
  --output research/data/retrieval/bm25_corpus22_v1.jsonl
```

The output writer opens its target with exclusive creation (`"x"`), so a reproduction must use a **different output filename** if the original result already exists.

**Saved artifacts:**

| Artifact | SHA-256 |
|---|---|
| `research/data/retrieval/bm25_baseline_v1.jsonl` | `f3fe62a9d0ef472d2fe9526c9cffb9d2bd8ae1a85a017af4288cb51061d92d2d` |
| `research/data/retrieval/bm25_corpus22_v1.jsonl` | `80e5d32ed1da1593822bc636cd83708150db4c33ef8e5c0a9480b8ea570c9481` |

Both contain 35 QA results with the annotated source ID, full known-evidence rank and score, and the top-10 ranked items. The rank-difference analysis confirmed matching QA IDs and matching annotated source IDs across the two files.

**Validation (local 2026-11-21 run):**

- `ruff check .`: PASSED.
- `ruff format --check .`: PASSED (99 files already formatted).
- `mypy research/spikes tests`: PASSED (87 source files).
- `pytest -q`: **337 passed in 3.82 s**.
- Added one CLI regression test verifying the unchanged two-file default, repeatable explicit `--source-file` selection, and output writing; the BM25 test file now contains **4 passing tests**.
- `git diff --check`: no whitespace issues in the BM25 code/test changes.

## 8. Next steps (not part of v1)

1. Inspect the two lost Hit@1 cases and the new top-ranked competitor paragraphs, distinguishing lexical overlap from sufficient scientific evidence.
2. Run a controlled dense-retriever corpus-scaling experiment with the **same 35 QA** and record whether its candidates complement BM25. Keep model, pooling/normalization, and embedding settings fixed between corpora.
3. Form an independently reviewed QA/evidence set from the newly added articles; document answerability, direct/indirect support and alternative sufficient passages.
4. Only after independent annotation, assess candidate union/reranking and the value of metric learning without optimizing to the original 35 questions.
