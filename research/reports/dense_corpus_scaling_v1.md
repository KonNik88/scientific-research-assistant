# Dense Corpus Scaling v1 — BGE-small and BGE-large on 482 vs 1,403 Paragraphs

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-24
**Branch:** `feat/dense-corpus-scaling`
**Starting Git commit:** `47d0a6f`
**Status:** Controlled corpus-scaling diagnostic on the existing QA pilot; independent relevance verification pending.

## 1. Objective

Measure how additional scientific paragraphs affect known-evidence ranks for two fixed dense retrievers, and assess their complementarity with lexical retrieval. Preserve the original source records, questions, model revisions and text representation.

This experiment evaluates recovery of a single annotated source paragraph per question, not exhaustive evidence recall or answer-generation quality.

## 2. Data and experimental controls

| Component | Original corpus | Expanded corpus |
|---|---:|---:|
| Publications | 7 | 22 |
| Paragraph records | 482 | 1,403 |
| Added records | — | 921 |
| QA candidates | 35 | 35 |
| Unique annotated source paragraphs | 30 | 30 |

Both corpora use `source_paragraphs.jsonl` and `source_paragraphs_research08_5b.jsonl`. The expanded corpus additionally includes `source_paragraphs_depth1_batch01_v1.jsonl` (311 records) and `source_paragraphs_depth1_batch02_v1.jsonl` (610 records), in that order. The QA file remains `qa_combined_candidates_v2.jsonl`. All 35 QA records have `verification_status=pending`.

The input files reside under `research/data/qa_pilot/`. Their pinned SHA-256 values are retained in the Dense CLI and documented in `bm25_corpus_scaling_v1.md`. No source or QA records were modified. Retrieval uses the full selected corpus, without a known-paper filter.

## 3. Retrieval method

| Configuration | BGE-small | BGE-large |
|---|---|---|
| Model | `BAAI/bge-small-en-v1.5` | `BAAI/bge-large-en-v1.5` |
| Revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` |
| Embedding dimension | 384 | 1,024 |
| Batch size | 16 | 4 |
| Maximum input sequence length | 512 tokens | 512 tokens |

Both configurations use `SentenceTransformer`, document text from `raw_latex`, the query prefix `Represent this sentence for searching relevant passages: ` (including the trailing space), L2-normalized float32 embeddings, and exhaustive cosine scoring via matrix multiplication. Ranking uses descending similarity with ascending `source_id` as the deterministic tie-break. No additional LaTeX cleaning, chunking, fine-tuning or approximate nearest-neighbor index was introduced.

`research/spikes/dense_baseline.py` was extended with repeatable `--source-file` arguments, pinned checksums for both new source files, and corpus-dependent embedding shapes. The default source set remains the original 482 paragraphs. Duplicate ID, QA membership, model-dimension, finite-value and readback checks remain in place.

Both runs used CUDA on the NVIDIA GeForce RTX 2070 SUPER. Document encoding progress logs showed approximately 4 seconds (small) and 20 seconds (large); these are approximate encoding times, not end-to-end latency benchmarks.

## 4. Aggregate results

Counts are out of 35 questions. Historical Dense metrics were recalculated from `dense_baseline_v1.jsonl` and `dense_large_v1.jsonl`; expanded metrics are from the saved experiment runs. Historical BGE-large embeddings were not available for a direct numerical comparison.

| Method | Corpus size | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (raw) | 482 | 21 | 29 | 30 | 31 | 0.7207 |
| BM25 (raw) | 1,403 | 19 | 29 | 30 | 31 | 0.6860 |
| BGE-small | 482 | 17 | 24 | 26 | 32 | 0.6203 |
| BGE-small | 1,403 | 17 | 24 | 26 | 31 | 0.6057 |
| BGE-large | 482 | 20 | 24 | 27 | 31 | 0.6474 |
| BGE-large | 1,403 | 20 | 24 | 26 | 30 | 0.6436 |

Hit@k counts known-evidence ranks at most k. MRR@10 averages reciprocal rank with ranks above ten contributing zero. Both Dense models preserve their original Hit@1 and Hit@3. BGE-large loses one Hit@5; both lose one Hit@10. The absolute MRR@10 decreases (from rounded values) are 0.0146 for small and 0.0038 for large, compared with 0.0347 for raw BM25. On this fixed pilot, raw BM25 has the highest expanded-corpus MRR@10, while BGE-large has the highest Hit@1.

## 5. Per-query scaling analysis

| Direction | BGE-small | BGE-large |
|---|---:|---:|
| Improved | 0 | 0 |
| Worsened | 5 | 4 |
| Unchanged | 30 | 31 |

All changed known-evidence ranks:

| QA ID | Small: old → new | Large: old → new |
|---|---:|---:|
| `qa_08_5b_preliminary_0004` | 69 → 191 | 62 → 149 |
| `qa_08_5b_recovery_930be22e40ab` | 8 → 11 | 12 → 14 |
| `qa_pilot_0006` | 4 → 5 | unchanged |
| `qa_manual_topup_0001` | 2 → 3 | unchanged |
| `qa_08_5b_preliminary_0009` | 2 → 3 | unchanged |
| `qa_pilot_0007` | unchanged | 5 → 6 |
| `qa_pilot_0011` | unchanged | 10 → 11 |

Neither model gained a hit at any of the four cutoffs. Small lost one Top-10 hit (`qa_08_5b_recovery_930be22e40ab`); large lost one Top-5 hit (`qa_pilot_0007`) and one Top-10 hit (`qa_pilot_0011`).

Restricting each expanded full ranking to the original 482 source IDs recovered all 35 historical known-evidence ranks for both models. Thus the observed known-evidence rank losses correspond to additional candidates appearing above the annotated paragraph, with no change in its rank among the original documents. This does not establish identical ordering of every non-annotated document.

Unlike Dense retrieval, the BM25 scaling experiment also recalculates collection-dependent term and document-length statistics.

## 6. Embedding integrity and truncation

Both expanded caches passed readback, source/QA ID ordering checks and shape checks: 1,403 document vectors and 35 query vectors at the respective model dimensions. All checked vectors were finite and normalized. The maximum L2-norm deviation from one was approximately `1.1920929e-07` for both document and query arrays in both models.

BGE-small historical vs expanded cache comparison:

| Check | Result |
|---|---|
| Model name, revision, query prefix, max length | Identical |
| Historical source IDs vs first 482 expanded IDs | Identical, same order |
| QA IDs | Identical, same order |
| Document vectors, maximum absolute component difference | `2.682209e-07` |
| Document vectors, minimum cosine similarity | `0.9999998807907104` |
| Query vectors | Exactly equal |

The small document vectors are numerically very close but not bitwise identical. Historical BGE-large cache comparison was not performed; its restricted-rank result provides a rank-level check instead.

Both expanded runs reported the same two paragraphs above the 512-token limit:

- `1406.1078v3:paragraph:32822-34589`
- `1601.06733v7:paragraph:49469-51608`

Neither is the annotated evidence of any of the 35 QA records. The length warning was emitted during the untruncated tokenizer audit; the subsequent model encoding completed with the configured 512-token limit. Truncation can still affect other candidates and is an acknowledged limitation.

## 7. Candidate coverage and complementarity

Candidate union denotes the number of questions for which at least one retriever includes the known evidence in its own top-k list. It is not Hit@k of a fused ranking.

| Depth per retriever | Raw BM25 + Small | Raw BM25 + Large | Small + Large | All three |
|---|---:|---:|---:|---:|
| 1 | 23/35 | 27/35 | 21/35 | 27/35 |
| 3 | 31/35 | 31/35 | 26/35 | 31/35 |
| 5 | 31/35 | 31/35 | 26/35 | 31/35 |
| 10 | 33/35 | 33/35 | 32/35 | 34/35 |
| 20 | 35/35 | 35/35 | 34/35 | 35/35 |

At depth ten, the unique hits relative to both other retrievers are:

- Raw BM25: `qa_08_5b_preliminary_0004`, `qa_pilot_0012`.
- BGE-small: `qa_pilot_0011`.
- BGE-large: `qa_pilot_0002`.
- Missed by all three: `qa_08_5b_recovery_930be22e40ab`.

The two questions missed by both raw BM25 and BGE-small at depth ten have the following expanded-corpus ranks:

| QA ID | BM25 | BGE-small | BGE-large |
|---|---:|---:|---:|
| `qa_08_5b_recovery_930be22e40ab` | 128 | 11 | 14 |
| `qa_pilot_0002` | 14 | 14 | 10 |

A lexical+dense pair at depth 20 covers all annotated evidence in this pilot, with at most 40 candidates per query before deduplication. At depth ten, using all three increases coverage by one question over either lexical+dense pair, but requires up to 30 candidates and two Dense encoders. There is no sufficient basis here to commit to a three-retriever production architecture.

## 8. Interpretation and limitations

- Dense ranking complements lexical retrieval even where its standalone aggregate metrics are lower. BGE-large offers better early ranking than BGE-small but lower standalone Hit@10 on the expanded corpus.
- The QA pilot has only 35 questions from seven papers, with repeated evidence sources and no exhaustive independent relevance judgments. Newly added papers are competing candidates, not a new QA test set.
- A rank loss may reflect competition from an alternative valid evidence paragraph, not necessarily retrieval failure. Candidate union coverage cannot establish exhaustive scientific evidence recall, relevance precision, or answer correctness.
- Neither the encoder choice nor retrieval depth should be optimized solely against this pilot. The depth-20 results motivate a candidate-budget experiment, not a validated optimal cutoff.
- The lexical comparator is raw BM25, not the historically stronger stopword-removal + stemming configuration. The latter must be evaluated on the same expanded corpus before selecting a hybrid configuration.

## 9. Reproduction and artifacts

Run from the repository root with the locked uv environment and access to the pinned model revisions. The output files must not already exist. For repeat runs choose new output paths rather than overwriting frozen results.

```bash
for model in small large; do
  uv run --locked python -m research.spikes.dense_baseline \
    --model "$model" --device cuda \
    --source-file source_paragraphs.jsonl \
    --source-file source_paragraphs_research08_5b.jsonl \
    --source-file source_paragraphs_depth1_batch01_v1.jsonl \
    --source-file source_paragraphs_depth1_batch02_v1.jsonl \
    --output "research/data/retrieval/dense_corpus22_${model}_v1.jsonl" \
    --embeddings-output "research/data/retrieval/dense_corpus22_${model}_embeddings_v1.npz" || break
done
```

The historical files remain unchanged. Expanded results contain full ranked source-ID lists for all 35 questions, permitting restricted ranking and candidate union analysis without additional model inference.

**SHA-256 values reported at export** (files under `research/data/retrieval/`):

| Artifact | SHA-256 |
|---|---|
| `dense_corpus22_small_v1.jsonl` | `c9b3528476191b606bd2e94692ac27c90836d43717ff44b8f43b1fa9b4c678d6` |
| `dense_corpus22_small_embeddings_v1.npz` | `e2709e96b4df15faa5a9eae820137482ac9d502d6847a009cd44051758c9bdbb` |
| `dense_corpus22_large_v1.jsonl` | `26a59096edb070c6fcffa233f753c4799ac4d61e2e51dca3942746b77a41f13d` |
| `dense_corpus22_large_embeddings_v1.npz` | `4483929f6597f97969becb2f000048efac42e58a87ad162f62cfd1b64f1e2c3d` |

The pre-experiment full suite passed (339 tests), including two parameterized Dense CLI configuration checks without model inference. Ruff, formatting and mypy passed. The two actual GPU runs provide the model-inference and output-readback checks. Repeat the full suite before committing.

## 10. Next steps

1. Reproduce the frozen BM25 stopword-removal + stemming configuration on 1,403 paragraphs; keep raw BM25 results unchanged.
2. Evaluate candidate union and rank fusion with a lexical+dense pair, and evaluate cross-encoder reranking under explicitly reported candidate budgets (e.g., top-10 and top-20 from each retriever). Compare against the standalone baselines.
3. Treat TeX comment removal as a separate preprocessing ablation, motivated by the observed false lexical match in `qa_manual_topup_0002`; preserve the original source records.
4. Prioritize new independently reviewed QA/evidence from additional papers, with paper-level separation and judgments of alternative evidence, before drawing generalization conclusions or training a retriever with metric learning.
