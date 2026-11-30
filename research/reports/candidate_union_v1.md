# Candidate Union v1 — controlled retrieval diagnostic

**Project:** Scientific Research Assistant
**Date:** 2026-11-16
**Experiment:** `research/spikes/candidate_union_diagnostic.py`
**Output:** `research/data/retrieval/candidate_union_v1.jsonl`
**Output SHA-256:** `594163aca2fb69db690f4265de784b22d4dc73d4b2151c166711c37209646a4f`
**Readback:** PASSED

## 1. Research question

Does a union of lexical and dense retrieval candidates recover additional *known source evidence* compared with BM25 alone, and how many additional paragraphs would have to be processed by a downstream reranker? Does adding a second dense retriever improve this coverage?

This experiment **does not evaluate final answer correctness or reranked positions**. There is one recorded known-evidence `source_id` per QA item, not an exhaustively annotated set of relevant or sufficient passages.

## 2. Fixed inputs and procedure

- Corpus: **482** source paragraphs; evaluation: **35** QA items.
- Frozen retrievers: **BM25Okapi + stop/stem**, **BGE-small-en-v1.5**, and **BGE-large-en-v1.5**.
- Candidate identity and deduplication key: exact original `source_id`.
- For each query and each retriever, select its **top-k** paragraphs, where `k ∈ {3, 5, 10}`. For a union, combine the lists and deduplicate by `source_id`.
- Union order recorded in the diagnostic: **BM25, small, large**. **Union membership is not a final relevance ranking**.
- Coverage@k: fraction of QA items whose one recorded known-evidence paragraph is present in the selected candidates. Here, `k` is the depth **per retriever**, not the final number of unique paragraphs.
- Candidate cost: average and min–max number of unique paragraphs in the union across 35 QA items.
- *Rescue*: a known-evidence paragraph absent from BM25 top-k but present in at least one additional retriever's top-k.
- Model embeddings were **not recomputed** in this diagnostic: it used previously saved complete rankings. This experiment does not modify source paragraphs or evidence identifiers.

## 3. Results

### 3.1. Top-3 per retriever

| Candidate sources | Known-evidence coverage | Average unique candidates | Range | Additional successes vs BM25 |
|---|---:|---:|---:|---:|
| BM25 | 31/35 | 3.00 | 3–3 | 0 |
| BGE-small | 24/35 | 3.00 | 3–3 | 1 |
| BGE-large | 24/35 | 3.00 | 3–3 | 1 |
| BM25 ∪ small | 32/35 | 4.26 | 3–6 | 1 |
| BM25 ∪ large | 32/35 | 4.37 | 3–6 | 1 |
| BM25 ∪ small ∪ large | 32/35 | 5.00 | 3–8 | 1 |

Rescued known-evidence QA: `qa_manual_topup_0001` (both dense models).

### 3.2. Top-5 per retriever

| Candidate sources | Known-evidence coverage | Average unique candidates | Range | Additional successes vs BM25 |
|---|---:|---:|---:|---:|
| BM25 | 33/35 | 5.00 | 5–5 | 0 |
| BGE-small | 26/35 | 5.00 | 5–5 | 0 |
| BGE-large | 27/35 | 5.00 | 5–5 | 1 |
| BM25 ∪ small | 33/35 | 7.26 | 5–10 | 0 |
| BM25 ∪ large | 34/35 | 7.37 | 6–10 | 1 |
| BM25 ∪ small ∪ large | 34/35 | 8.49 | 6–14 | 1 |

Rescued known-evidence QA: `qa_pilot_0007` (BGE-large).

### 3.3. Top-10 per retriever

| Candidate sources | Known-evidence coverage | Average unique candidates | Range | Additional successes vs BM25 |
|---|---:|---:|---:|---:|
| BM25 | 34/35 | 10.00 | 10–10 | 0 |
| BGE-small | 32/35 | 10.00 | 10–10 | 0 |
| BGE-large | 31/35 | 10.00 | 10–10 | 1 |
| BM25 ∪ small | 34/35 | 14.46 | 11–19 | 0 |
| **BM25 ∪ large** | **35/35** | **14.57** | **11–18** | **1** |
| BM25 ∪ small ∪ large | 35/35 | 16.89 | 12–26 | 1 |

Rescued known-evidence QA: `qa_pilot_0002` (Layer Normalization; BM25 rank 25, BGE-large rank 10).

## 4. Interpretation

1. **Complementarity matters more than standalone dense Hit@10.** At top-10, BGE-large individually covers 31/35 known evidence items, fewer than BGE-small's 32/35. Yet only BGE-large recovers the one known-evidence item BM25 misses. Therefore BM25 ∪ large reaches **35/35**, whereas BM25 ∪ small remains at **34/35**.
2. **Three retrievers do not increase the observed known-evidence coverage over BM25 ∪ large** at any tested per-retriever depth. At top-10, adding BGE-small raises the mean unique candidate count from **14.57** to **16.89**, and the observed maximum from **18** to **26**, with no extra known-evidence rescue.
3. **Union coverage and ranking quality are different metrics.** These results do not contradict the earlier negative equal-weight RRF experiment: RRF combined ranks and reduced MRR@10 relative to BM25; candidate union retains paragraphs for a separate downstream decision stage, without claiming they are ordered correctly.
4. **The 35/35 result is a pilot-specific upper-bound opportunity, not a verified system recall or QA accuracy.** A reranker may move the known evidence below the final cutoff; conversely, some other paragraphs could supply valid alternative evidence that the current labels do not count.

## 5. Decision and next experiment

- **Keep BM25Okapi + stop/stem as the primary lexical retriever.** BM25+ was separately checked and did not improve known-evidence Hit@10 on this pilot.
- **Use BM25 top-10 ∪ BGE-large top-10 as the initial candidate pool** for a controlled reranking study. The result is on average 14.57 distinct paragraphs per question, with 11–18 in the observed sample.
- Include **BM25-only top-10** as a reranking control. An optional BM25 ∪ BGE-small ablation can separate the effect of additional candidates from the specific BGE-large rescue.
- **Do not add the third retriever by default.** Revisit it only if additional evidence annotation or a larger held-out QA set reveals new useful coverage.
- Choose a cross-encoder based on pairwise question–paragraph relevance, then evaluate final **Hit@1, Hit@3, Hit@5, MRR@10**, plus qualitative sufficiency judgments. Record candidate counts, inference time and any truncation of question–paragraph pairs. A correct `source_id` match alone is not evidence-sufficiency validation.

## 6. Reproducibility and limitations

The run reported: `Verified: 482 paragraphs, 35 QA, three frozen retrieval baselines`; saved `candidate_union_v1.jsonl`; **SHA-256** as recorded above; and **Readback: PASSED**.

Limitations include the small and non-independent QA pilot, only one known original source per question, possible alternative sufficient paragraphs, no cross-encoder evaluation yet, no latency benchmarks, and no held-out set for selecting among architectures. The observed candidate counts are descriptive of this corpus and should not be extrapolated to much larger document collections without remeasurement.
