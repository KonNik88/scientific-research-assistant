# BM25 Baseline v1 — Paragraph-Level Known-Evidence Retrieval

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-14
**Status:** First diagnostic baseline; not an independently validated scientific retrieval benchmark.
**Starting Git commit:** `9f43bfadf8acf502ddd59f45d29327e381a8a5c9`
**Implementation commit:** `b906396` (`feat/bm25-baseline`; local commit at audit time).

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
- Full repository test suite: **332 passed** (2026-11-14 local run). Ruff check and Ruff format check passed. Full mypy check passed for `research/spikes` and `tests` (80 source files); the commit also passed pre-commit Ruff and mypy checks.
- The output file matches the repository's `research/data/` ignore rule, so it was explicitly staged with `git add -f`; do not broaden `.gitignore` merely to commit this artifact.
- **Line endings:** `.gitattributes` includes `research/data/retrieval/*.jsonl text eol=lf`; `git ls-files --eol` reported `i/lf w/lf` and the result JSONL hash remained unchanged.

**Reproduction command (uses a new output path, because the script refuses overwrite):**

```bash
uv run --locked python -m research.spikes.bm25_baseline \
  --output research/data/retrieval/bm25_baseline_v1_reproduced.jsonl
```

Compare the new artifact's SHA-256 to the value above. Input JSONL hashes, `uv.lock`, preprocessing, scores/tie-breaking policy, and Git commit should be held fixed.

## 7. Next experiments (not included in v1)

1. Manually inspect the top-10 results for low-ranked annotated evidence; separately record whether an alternative passage provides a **sufficient** scientific justification.
2. Establish a controlled preprocessing comparison (e.g. stop-word handling and/or morphological normalization), changing one factor at a time while keeping corpus and QA frozen.
3. Compare BM25+ on the same queries, passages, and evaluation rules, with explicit parameterization.
4. In later stages, test structure-aware passages, dense retrieval, hybrid retrieval, and citation-aware evidence discovery on a better-validated benchmark.

**Conclusion:** The first BM25 baseline is technically reproducible and returns the annotated source in top-10 for 31/35 pilot questions. This is encouraging for pipeline readiness but insufficient to conclude that scientific evidence retrieval or answer generation is reliable. The next priority is error analysis and validation of alternative evidence, not tuning toward a higher pilot score.

## 8. Post-baseline qualitative evidence audit (exploratory)

**Scope.** We manually inspected the annotated evidence and the retrieved top-10 paragraphs for the four queries whose known source was ranked below 10. These queries were *selected because they failed known-evidence Hit@10*, not sampled at random. The judgments below were developed with LLM assistance; independent expert validation and adjudication remain pending. No original QA record, source paragraph, or saved BM25 output was modified.

**Interpretation protocol.** For each **individual retrieved paragraph**:

- **S (sufficient):** independently supports the complete QA answer, including any essential qualifiers; direct or logically sufficient indirect evidence is acceptable.
- **P (partial):** supports only part of the answer or its mechanism, but does not establish the full claim.
- **T (topical):** discusses related concepts without substantiating the answer.
- **N (not relevant):** does not meaningfully address the claim.
- **U (uncertain):** available context is insufficient for a defensible judgment.

Ratings concern *single-paragraph sufficiency*, not whether several passages could jointly support an answer or whether a related publication describes an identical experimental setting. `S@10` below is a **case-level qualitative observation**, **not** a new validated benchmark metric.

| QA ID | Known source rank | Notable retrieved fragments | Preliminary single-passage S in top-10? | Main observation |
|---|---:|---|---|---|
| `qa_08_5b_recovery_930be22e40ab` | 47 | Rank 4: `1406.1078v3:paragraph:40940-41582` (**S**); rank 3 partial | **Yes (rank 4)** | Another paragraph in the same paper states that input and output can each have arbitrary length, indirectly but sufficiently supporting unequal lengths. |
| `qa_manual_topup_0001` | 30 | Rank 2: `1409.0473v7:paragraph:10289-10660` (**P**); rank 5: `1508.07909v5:paragraph:4529-4979` (**P**) | **No identified S** | Rank 2 describes contextual content; rank 5 describes forward/backward state concatenation in another paper. Neither independently states the complete answer under the strict criterion. |
| `qa_pilot_0011` | 19 | Rank 6: `1512.00567v3:paragraph:9897-10502` (**P**); rank 4 (`1610.02357v3:paragraph:3317-3634`) discusses parameter efficiency | **No identified S** | A nearby passage explains computationally efficient factorization and representational expressiveness but does not directly establish both low computation and high end-to-end model quality. Many results concern related Xception mechanisms. |
| `qa_pilot_0002` | 14 | Ranks 2, 4, and 7 provide background on normalization, mini-batches, or inter-example dependencies (**P/T**) | **No identified S** | All top-10 paragraphs come from the correct Layer Normalization paper, yet none explicitly names the requested settings: online learning and very large distributed models requiring small mini-batches. |

### Evidence-specific cautions

1. **Case 1: alternative evidence is not identical evidence.** The annotated source explicitly states that input length $T$ and output length $T'$ may differ. The paragraph ranked fourth states that the architecture maps a sequence of arbitrary length to another sequence of arbitrary length. This supports the same answer by inference, but is less direct; its **S** label is preliminary.
2. **Case 2: partial evidence cannot automatically be combined across papers.** The rank-2 and rank-5 paragraphs cover complementary aspects of bidirectional annotations, but come from different publications. Their consistency and applicability to the specifically asked model would need to be checked before calling the union sufficient.
3. **Case 3: related efficiency terms are not interchangeable.** Fewer parameters, greater representational expressiveness, less computation, faster execution, and higher task quality are distinct properties. A paragraph supporting one is not necessarily evidence for all others.
4. **Case 4: correct paper identification is insufficient.** In the current question, the terms that uniquely identify the requested *settings* occur primarily in the answer, not the query. Lexical matching to `batch` and `normalization` retrieves many relevant-looking but non-answering passages.

### Conclusions and implications

For **one of the four selected queries**, the top-10 contains a **preliminarily sufficient alternative paragraph** despite the known source being ranked 47th. The other three have no identified single-paragraph sufficient result in top-10 under the strict labeling protocol, though several contain partial evidence. This does **not** justify changing the previously reported known-evidence metrics or computing a new corpus-wide sufficiency rate: the four-case sample is outcome-selected, no exhaustive alternative-evidence annotation exists, and these judgments are not independent expert labels.

The audit motivates (a) evaluating alternative evidence as a separate, better-annotated task, (b) controlled lexical preprocessing comparisons, and later (c) testing structure-aware passage expansion and dense retrieval. Improvements in known-source rank must not be equated with improvements in scientific evidentiary sufficiency. Any further preprocessing comparison on these 35 inspected questions is **exploratory** rather than an unbiased held-out evaluation.
