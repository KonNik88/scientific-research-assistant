# Corpus Expansion v1 — Depth-1 Source Paragraphs

**Project:** Scientific Research Assistant  
**Date:** 2026-11-20  
**Branch:** `feat/depth1-corpus-expansion`  
**Status:** Source corpus expansion completed; preliminary quality audit.

## Objective

Expand the paragraph-level source corpus using previously acquired arXiv depth-1 citation sources while preserving existing source records, source identifiers, and provenance.

The expansion prepares a larger candidate pool for retrieval experiments and subsequent QA/evidence annotation.

## Data

| Dataset | Papers added | Paragraphs |
|---|---:|---:|
| Existing pilot and research08_5b | 7 | 482 |
| Depth-1 Batch 01 | 5 | 311 |
| Depth-1 Batch 02 | 10 | 610 |
| **Total** | **22** | **1,403** |

The expansion adds 921 paragraph records from 15 previously acquired papers.

The original 482 source records and 35 QA candidates were not modified.

**New dataset SHA-256:**

- Batch 01: `bd128e341836956db0e545f3f0de95ff48adf2432474e701131d0e133fd8d757`
- Batch 02: `bac53ed3c6ed823c33b32b4851fd97b398754adce8fac1b2f5e166a7fe7a02d6`

## Validation

- 1,403 unique source IDs across four source JSONL files.
- No cross-dataset source ID collisions.
- Original source archive SHA-256 checks passed for Batch 02; Batch 01 archive hashes matched previously recorded source hashes.
- Paragraph coordinate, length, and source-span consistency checks passed.
- No overlapping paragraph intervals within Batch 02 papers.
- Ruff, mypy, and the full test suite passed: 336 tests.

## Corpus EDA

- Publications: 22
- Paragraphs: 1,403
- Sections containing paragraphs: 421
- Median paragraph length: 422 characters
- Minimum / maximum length: 3 / 2,282 characters
- Multi-span paragraphs: 18

**Length distribution:**

| Length (characters) | Paragraphs |
|---|---:|
| <100 | 153 |
| 100–249 | 223 |
| 250–499 | 452 |
| 500–999 | 482 |
| 1,000–1,999 | 89 |
| ≥2,000 | 4 |

## Structural Quality Audit

A heuristic audit identified 24 structural-only candidates (approximately 1.7% of the corpus), primarily bibliography directives, appendix markers, and page-control commands.

An additional inspection of paragraphs shorter than 30 characters found 34 records, including context-dependent fragments such as `where`, `and`, and introductory text preceding mathematical expressions.

These counts do not constitute an exhaustive classification of extraction artifacts.

**Known limitations:**

- Some LaTeX control commands are classified as `RawParagraph`.
- Some short paragraphs depend on adjacent equations, lists, or other document blocks.
- `RawParagraph` coverage is not equivalent to full scientific-content coverage.
- The export has not been independently validated for evidentiary sufficiency.
- The existing 35 QA candidates remain preliminary, with independent verification pending.

## Decisions and Next Steps

The original source JSONL records remain unchanged.

No broad parser refactoring or irreversible content filtering is introduced at this stage. Any future retrieval-oriented cleaning or passage construction must preserve original source references and be evaluated as an explicit experimental configuration.

Next steps:

1. Measure retrieval performance with the original 35 QA candidates on the expanded 1,403-paragraph corpus.
2. Compare results with the frozen 482-paragraph baselines.
3. Prepare new QA/evidence annotations from the additional publications.
4. Evaluate retrieval on independently verified evidence before proceeding to metric learning.

**Conclusion:** The expanded source corpus is technically consistent and ready for controlled retrieval experiments. Its suitability as a validated scientific evidence benchmark remains unestablished.