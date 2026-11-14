# BM25 Baseline v1 — Paragraph-Level Known-Evidence Retrieval

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-14
**Status:** First diagnostic baseline; not an independently validated scientific retrieval benchmark.
**Starting Git commit:** `9f43bfadf8acf502ddd59f45d29327e381a8a5c9`
**Working branch:** `feat/bm25-baseline` (experiment commit pending).

## 1. Objective

Measure how reliably a lexical BM25 retriever ranks the **known source paragraph** associated with a QA candidate. This experiment measures known-evidence retrieval, **not** the quality of generated scientific answers, the completeness of evidence discovery, or answer faithfulness.

## 2. Data

- Index: **482** exported `RawParagraph` records across **seven** arXiv papers, combined from two existing source-paragraph JSONL files (230 + 252 paragraphs).
- Queries: **35** questions from `qa_combined_candidates_v2.jsonl`; they refer to **30 unique known source paragraphs**.
- Retrieval scope: all 482 paragraphs for every query, without filtering to the known paper.
- Document identity: the existing `source_id`. Source archive hashes, section metadata, assembled offsets, `source_spans`, and original `raw_latex` remain in the input records.
- QA data are preliminary `combined_candidate` records with `verification_status=pending`. Alternative relevant/evidence-bearing paragraphs have not been exhaustively annotated.

**Exact input files and SHA-256:**

| Input | SHA-256 |
|---|---|
| `research/data/qa_pilot/source_paragraphs.jsonl` | `99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963` |
| `research/data/qa_pilot/source_paragraphs_research08_5b.jsonl` | `961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445` |
| `research/data/qa_pilot/qa_combined_candidates_v2.jsonl` | `a380a375bb040ba60a42a89bf6863535a93fada7c600bb9c2038fa138dc800a4` |

## 3. Method

- Library: `rank-bm25==0.2.2` (`BM25Okapi`), Python 3.12 project environment.
- Parameters: `k1=1.5`, `b=0.75`, `epsilon=0.25`.
- Indexing unit: one `RawParagraph`, indexed from the original `raw_latex` through an **independent, minimal** lexical tokenization step; source records are not rewritten.
- Tokenization: lowercase; regex `[a-z0-9]+(?:_[a-z0-9]+)*`; no stemming, lemmatization, stop-word filtering, or LaTeX-to-text conversion. TeX commands may thus become index tokens.
- Query processing: same tokenizer; repeated tokens removed while retaining first-occurrence order, using `list(dict.fromkeys(...))`.
- Rank ordering: descending score, then ascending `source_id` for deterministic tie-breaking.
- All known evidence IDs were checked for presence in the index. No empty tokenized source paragraphs were encountered in this run.

**Evaluation:** For each query, obtain the full rank of its *one annotated source paragraph*. `Known-evidence Hit@k` is the fraction with rank ≤ k. `MRR@10` averages `1/rank` if rank ≤ 10, and `0` otherwise. As additional diagnostics, record known-evidence BM25 scores and whether any equal zero. This is **not** exhaustive evidence recall.

## 4. Results

| Metric | Value |
|---|---:|
| Known-evidence Hit@1 | 21/35 (**60.00%**) |
| Known-evidence Hit@3 | 29/35 (**82.86%**) |
| Known-evidence Hit@5 | 30/35 (**85.71%**) |
| Known-evidence Hit@10 | 31/35 (**88.57%**) |
| Known-evidence MRR@10 | **0.7207** |
| Queries with zero known-evidence BM25 score | **0/35** |

### Lowest known-evidence ranks

| QA ID | Question focus | Known-evidence rank | Score |
|---|---|---:|---:|
| `qa_08_5b_recovery_930be22e40ab` | Whether RNN Encoder–Decoder input and output lengths must match | 47 | 12.1900 |
| `qa_manual_topup_0001` | Bidirectional encoder annotation and context | 30 | 13.7074 |
| `qa_pilot_0011` | Factorized convolutions and dimension reduction | 19 | 10.5208 |
| `qa_pilot_0002` | Settings unsuitable for batch normalization | 14 | 17.5407 |
| `qa_pilot_0007` | Alignment model versus fixed-length sentence encoding | 7 | 21.9415 |

Four queries place the annotated source beyond top-10. These results should be examined against alternative retrieved source fragments before interpreting them as failures to find *any* adequate scientific evidence.

## 5. Preliminary error analysis and limitations

The observed ranking behavior suggests plausible failure modes that deserve controlled follow-up experiments:

1. **Lexical/morphological mismatch.** For example, `proposed` versus `propose`, `sequences` versus `sequence`, and `encoder` versus `encode` are distinct tokens.
2. **Missing structural context.** Paragraph-only indexing omits the section heading and nearby mathematical or list blocks; terms present there are unavailable to BM25.
3. **Lexical relevance versus evidentiary sufficiency.** High-scoring paragraphs may share terminology without directly supporting the answer. Conversely, a paragraph other than the annotated source may support it.
4. **LaTeX artifacts and common words.** Minimal tokenization indexes commands such as `textit`, `citep`, and `sqrt`; BM25Okapi's IDF implementation can also assign nonzero contributions to frequent function words.
5. **Dataset bias.** The evaluation contains only 35 preliminary QA, derived partly from the same paragraphs that are indexed, with shared sources across questions and no exhaustive alternative-evidence labels. The corpus comprises only seven thematically related papers; results cannot be generalized to unconstrained scientific question answering.
6. **Incomplete structural coverage.** The index contains exported `RawParagraph` records, not all equations, tables, figures, list items, or all text from the original publications.

The present findings are **diagnostic observations**, not a causal demonstration that any single normalization or alternative retriever would perform better.

## 6. Provenance and reproducibility

- Ranked outputs store `source_id`, `paper_id`, `source_sha256`, rank, and BM25 score; original sources stay in the existing JSONL.
- Saved per-query results: `research/data/retrieval/bm25_baseline_v1.jsonl`, 35 rows with top-10 (350 ranked hits total).
- Output JSONL SHA-256 (local 2026-11-14 run): `f3fe62a9d0ef472d2fe9526c9cffb9d2bd8ae1a85a017af4288cb51061d92d2d`.
- Output was read back successfully (35 unique `qa_id`, exactly 10 ranked hits per query, ranks 1–10).
- Full repository test suite: **332 passed** (2026-11-14 local run). Ruff check and Ruff format check passed. Mypy passed for the new BM25 module and its three tests in an earlier run; a full-project mypy check should be executed before the experiment commit.
- The output file matches the repository's `research/data/` ignore rule, so it was explicitly staged with `git add -f`; do not broaden `.gitignore` merely to commit this artifact.
- **Line-ending safeguard before finalizing the commit:** extend `.gitattributes` with `research/data/retrieval/*.jsonl text eol=lf`, then re-stage this JSONL and verify its SHA-256. Otherwise a future Windows checkout may convert its LF line endings to CRLF and change the on-disk SHA-256 without changing its logical records.

**Reproduction command (uses a new output path, because the script refuses overwrite):**

```bash
uv run --locked python -m research.spikes.bm25_baseline \
  --output research/data/retrieval/bm25_baseline_v1_reproduced.jsonl
```

Compare the new artifact's SHA-256 to the value above. Input JSONL hashes, `uv.lock`, preprocessing, scores/tie-breaking policy, and Git commit should be held fixed. The *final implementation commit* should be added to this report once available.

## 7. Next experiments (not included in v1)

1. Manually inspect the top-10 results for low-ranked annotated evidence; separately record whether an alternative passage provides a **sufficient** scientific justification.
2. Establish a controlled preprocessing comparison (e.g. stop-word handling and/or morphological normalization), changing one factor at a time while keeping corpus and QA frozen.
3. Compare BM25+ on the same queries, passages, and evaluation rules, with explicit parameterization.
4. In later stages, test structure-aware passages, dense retrieval, hybrid retrieval, and citation-aware evidence discovery on a better-validated benchmark.

**Conclusion:** The first BM25 baseline is technically reproducible and returns the annotated source in top-10 for 31/35 pilot questions. This is encouraging for pipeline readiness but insufficient to conclude that scientific evidence retrieval or answer generation is reliable. The next priority is error analysis and validation of alternative evidence, not tuning toward a higher pilot score.
