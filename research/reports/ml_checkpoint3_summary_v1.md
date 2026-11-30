# ML Checkpoint 3 — Retrieval experiments summary v1

**Project:** Scientific Research Assistant
**Date:** 2026-11-30
**Experimental snapshot:** `4098827` (2026-11-24)
**Engineering checkpoint:** `5c88b81` (historical dense diagnostic input-validation fix)
**Status:** Exploratory retrieval experiments completed; independent evaluation and runtime service pending.

## 1. Objective and research questions

The project investigates evidence retrieval across a scientific paper and its citation neighborhood, with traceable source locations as a prerequisite for evidence-grounded RAG. This checkpoint focuses on paragraph-level retrieval, not answer generation or graph-based ranking.

The experiments address three questions:

1. How do lexical preprocessing and pretrained dense encoders affect known-evidence retrieval?
2. How does corpus expansion affect retrieval with a fixed set of questions?
3. Can lexical and dense candidate generation complement each other, and does cross-encoder reranking improve the resulting ranks?

The working reference is BM25Okapi with controlled lexical preprocessing. Dense retrieval, rank fusion and reranking are compared against this reference before selecting a provisional inference pipeline.

## 2. Data and evaluation protocol

The seed publication is *Attention Is All You Need* (`1706.03762v7`). The expanded corpus includes the seed and 21 cited works with usable TeX sources. One additional identified reference requires PDF fallback and is excluded from this TeX experiment.

| Source set | Papers | Paragraphs |
|---|---:|---:|
| Initial pilot | 3 | 230 |
| Research 08.5b | 4 | 252 |
| Depth-1 Batch 01 | 5 | 311 |
| Depth-1 Batch 02 | 10 | 610 |
| Expanded total | 22 | 1,403 |

The original 482 records remain unchanged. The expanded corpus has 1,403 unique source IDs. Source records retain versioned paper IDs, original LaTeX, source archive hashes, assembled offsets and original-file spans. Structural blocks such as equations and tables are extracted by the research prototype but are not included as separate retrieval units in this experiment.

The fixed evaluation input is [`qa_combined_candidates_v2.jsonl`](../data/qa_pilot/qa_combined_candidates_v2.jsonl) (35 QA candidates, five per paper across the original seven papers, 30 distinct nominated source paragraphs). Each question has one nominated evidence source. All verification statuses remain pending. The QA were partly generated from source paragraphs and are not independently validated gold labels. The additional 15 papers increase the candidate space; they do not introduce new evaluation questions.

Two comparisons are kept distinct: algorithm/preprocessing comparisons on a fixed corpus and corpus scaling with unchanged questions and nominated evidence. This is an exploratory development set, not a held-out test set.

Let `r_i` be the one-based rank of the nominated source for question `i` (absent sources contribute zero). The reported metrics are:

- Hit@k = fraction of questions with `r_i <= k`.
- MRR@10 = mean of `1 / r_i` when `r_i <= 10`, zero otherwise.
- Candidate coverage = fraction of questions whose nominated source is present in the union of candidate sets before reranking.

Hit counts in the tables below have denominator 35. Coverage is not Hit@k of a fused ranking. None of these measures establishes exhaustive evidence recall, precision, answer correctness or sufficiency.

## 3. Methods and controlled changes

| Method | Configuration |
|---|---|
| Raw BM25 | `rank-bm25==0.2.2`, BM25Okapi, k1=1.5, b=0.75, epsilon=0.25; lowercase regex tokens, deduplicated query tokens |
| Lexical preprocessing | Minimal stopword removal and English Snowball stemming; four configurations (raw, stop, stem, stop/stem) |
| BM25+ diagnostic | Same stop/stem inputs; BM25Plus, k1=1.5, b=0.75, delta=1.0; original corpus only |
| Dense retrieval | BGE-small and BGE-large, normalized embeddings, exact dot-product scoring |
| RRF | Equal-weight fusion of full BM25 stop/stem and dense rankings, sum of `1/(60 + rank)` |
| Candidate union | Top-k from each retriever, deduplicated by source ID; no fusion score |
| Cross-encoder (CE) | Joint question–raw LaTeX scoring; candidate ranking by descending score |

All score-based rankings use ascending source ID for ties. The dense models use the query prefix `Represent this sentence for searching relevant passages: `, no document prefix, and a 512-token input limit. CE uses a 512-token pair limit. Model scores are not calibrated probabilities of evidence sufficiency.

| Neural model | Pinned revision | Embedding dimension | Batch size |
|---|---|---:|---:|
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | 384 | 16 |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | 1,024 | 4 |
| `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` | — | 4 |

Neural models are pretrained. No project-specific neural training or fine-tuning was performed. BM25 corpus statistics are fitted on the corresponding indexed corpus.

## 4. Results

### 4.1. Original corpus (482 paragraphs)

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Raw BM25 | 21 | 29 | 30 | 31 | 0.7207 |
| BM25 Stop | 23 | 28 | 30 | 32 | 0.7434 |
| BM25 Stem | 24 | 30 | 33 | 34 | 0.7833 |
| BM25 Stop/Stem | 28 | 31 | 33 | 34 | 0.8510 |
| BGE-small | 17 | 24 | 26 | 32 | 0.6203 |
| BGE-large | 20 | 24 | 27 | 31 | 0.6474 |
| RRF Small | 22 | 30 | 32 | 34 | 0.7425 |
| BM25-10 + CE | 27 | 33 | 34 | 34 | 0.8533 |
| BM25 + Large 10+10 + CE | 27 | 33 | 33 | 35 | 0.8571 |
| BM25+ Stop/Stem (diagnostic) | 27 | 31 | 34 | 34 | 0.8376 |

BM25+ was a read-only diagnostic with recorded console results, not a separate exported ranking artifact. It did not justify replacing Okapi. Configurations not evaluated on the original corpus are omitted.

### 4.2. Expanded corpus (1,403 paragraphs)

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Raw BM25 | 19 | 29 | 30 | 31 | 0.6860 |
| BM25 Stop | 21 | 27 | 31 | 32 | 0.7088 |
| BM25 Stem | 22 | 30 | 31 | 33 | 0.7431 |
| BM25 Stop/Stem | 27 | 31 | 32 | 34 | 0.8338 |
| BGE-small | 17 | 24 | 26 | 31 | 0.6057 |
| BGE-large | 20 | 24 | 26 | 30 | 0.6436 |
| RRF Small | 22 | 29 | 33 | 33 | 0.7448 |
| RRF Large | 23 | 29 | 32 | 33 | 0.7552 |
| BM25-10 + CE | 27 | 33 | 34 | 34 | 0.8533 |
| BM25-20 + CE | 27 | 32 | 33 | 34 | 0.8493 |
| BM25 + Small 10+10 + CE | 27 | 32 | 33 | 34 | 0.8452 |
| BM25 + Large 10+10 + CE | 27 | 33 | 33 | 35 | 0.8524 |
| BM25 + Small 20+20 + CE | 27 | 32 | 33 | 34 | 0.8440 |
| BM25 + Large 20+20 + CE | 27 | 32 | 33 | 35 | 0.8469 |

The table includes 14 distinct reported configurations. The two original BM25 candidate arms in the CE experiment are omitted because their metrics through rank 10 match BM25 Stop/Stem.

**Lexical preprocessing.** Stop/stem improves expanded-corpus MRR@10 from 0.6860 to 0.8338 and Hit@1 from 19 to 27 questions. The same configuration improved MRR@10 from 0.7207 to 0.8510 on the original corpus. It is the strongest standalone retriever on this pilot by MRR@10.

**Corpus scaling.** Raw BM25 loses two top-1 hits, while Hit@3/5/10 remains unchanged. Stop/stem and both dense models show modest decreases in MRR@10. Restricting the expanded dense rankings to the original 482 source IDs reproduces the historical known-evidence ranks for both encoders. These observations concern additional competing documents, not generalization to new questions or domains.

**Fusion.** Equal-weight RRF reduces MRR@10 relative to BM25 Stop/Stem for both dense models on the expanded corpus, despite some individual rank improvements. RRF is retained as an experimental comparator, not selected for the initial service.

**Reranking.** All six reranked expanded-corpus configurations improve MRR@10 over BM25 Stop/Stem, but none increases Hit@1. BM25-10 + CE gives the largest observed MRR@10 (0.8533). BM25 + Large 10+10 + CE gives 35/35 known-evidence hits at rank 10, with nearly the same MRR@10 (0.8524). Increasing the per-retriever depth from 10 to 20 reduces MRR@10 for all three reranked families in this experiment.

### 4.3. Candidate coverage and budget

The following counts are measured before CE reranking. Depth denotes the number retrieved by each component, not the final result limit.

| Candidate method | Coverage@3 | Coverage@5 | Coverage@10 | Coverage@20 | Mean pool size (10) | Mean pool size (20) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 31 | 32 | 34 | 34 | 10.00 | 20.00 |
| BGE-small | 24 | 26 | 31 | 34 | 10.00 | 20.00 |
| BGE-large | 24 | 26 | 30 | 33 | 10.00 | 20.00 |
| BM25 + Small | 32 | 33 | 34 | 35 | 15.26 | 30.51 |
| BM25 + Large | 32 | 33 | 35 | 35 | 15.14 | 30.26 |
| All three | 32 | 33 | 35 | 35 | 17.94 | 36.43 |

BM25 + Large at depth 10 covers all 35 nominated sources with a mean of 15.14 unique candidates (range 12–18). Adding BGE-small to that pool does not improve observed coverage. BM25 at depth 20 covers 34/35 sources with 20 candidates. These pool sizes measure reranker workload, not total service latency; a dense encoder adds its own inference cost.

## 5. Selected failure cases

| QA ID | BM25 Stop/Stem rank | BGE-large rank | RRF Large rank | BM25-10 + CE rank | Large 10+10 + CE rank |
|---|---:|---:|---:|---:|---:|
| `qa_08_5b_preliminary_0004` | 1 | 149 | 19 | 1 | 1 |
| `qa_pilot_0002` | 26 | 10 | 15 | absent | 6 |
| `qa_manual_topup_0001` | 8 | 3 | 3 | 2 | 3 |
| `qa_08_5b_recovery_930be22e40ab` | 7 | 14 | 5 | 5 | 6 |

The gradient-clipping question illustrates loss of a strong lexical match under equal-weight fusion. The Layer Normalization question shows why dense candidate generation remains useful despite weaker standalone aggregate metrics: it supplies the nominated source missing from BM25 top-10. The reranker cannot recover a source absent from its input pool. Reranking is not uniformly beneficial; for example, `qa_08_5b_recovery_6c9c8433d167` moves from BM25 rank 1 to CE rank 3 at depth 10.

A separate raw BM25 case (`qa_manual_topup_0002`) found that masking one competing paragraph's TeX comment changed the nominated evidence rank from 2 to 1 after refitting the index. This motivates a controlled corpus-wide comment-masking ablation, not a claim that general LaTeX cleaning improves retrieval. Alternative sufficient evidence may exist above the nominated source; individual rank changes alone do not establish relevance errors.

## 6. Reproducibility and engineering status

The repository retains source JSONL, QA records, retrieval outputs and four embedding NPZ files. The original and expanded artifacts are kept separately. Raw BM25 exports top-10 results plus nominated-source rank and score; dense and RRF artifacts retain full rankings. Preprocessing exports per-mode nominated ranks and scores, while candidate union and CE retain the corresponding candidate sets and rankings.

Detailed reports contain reproduction commands, fixed input hashes, pinned model revisions, output hashes and diagnostics. Historical RRF (small), candidate union and CE outputs were reproduced byte-for-byte in the recorded experiments. Floating-point equivalence across arbitrary hardware and library configurations is not guaranteed.

The expanded CE run scored 1,275 unique question–source pairs in 8.91 s of model prediction time, including internal tokenization, on the local CUDA environment. Twelve pairs exceeded the token limit; none contained the nominated evidence. This timing excludes initialization and first-stage retrieval and is not an online latency benchmark. Two dense corpus passages exceeded the 512-token limit; neither was a nominated source.

At engineering commit `5c88b81`, the user-reported local checks passed: Ruff lint and format (108 formatted files), strict mypy (91 source files) and pytest (358 tests). The input-validation fix does not change the recorded retrieval methods or artifacts. These engineering tests do not establish scientific validity.

## 7. Limitations

- The 35 questions come from seven related publications, partly generated from known passages; lexical overlap and repeated use of the pilot for model selection may bias results.
- The expanded corpus does not provide independently formulated questions about the additional papers. There is no independent held-out evaluation or task-specific neural training.
- One nominated passage per question is not an exhaustive relevance judgment. Multiple alternative or jointly sufficient passages may exist. Unjudged passages cannot be assumed to be negative examples.
- Raw LaTeX contains commands, comments and context-dependent fragments. Passage-only retrieval may omit equations, tables or adjacent context; truncation may affect competing candidates.
- Citation links currently guide corpus acquisition, not retrieval ranking. Evidence sufficiency and grounded answer generation remain unimplemented.
- One question represents approximately 2.86 percentage points of Hit@k; differences between the strongest configurations are descriptive, not evidence of statistically established superiority.

## 8. Decision and next steps

The provisional service configuration is BM25 Stop/Stem top-10 plus BGE-large top-10, source-ID union and BGE cross-encoder reranking. BM25-10 + CE remains a simpler comparator and a viable initial service configuration if resource constraints require it. No vector database or approximate search is needed for the current corpus.

The runtime will be implemented incrementally: BM25, BM25 + CE, dense query encoding using validated document embeddings, hybrid candidate union + CE, and a thin FastAPI layer. It will accept new English scientific questions, perform real inference and return ranked passages with provenance, without depending on QA labels or cached question rankings. The exact API contract and deployment requirements remain to be confirmed. Corpus ingestion and grounded generation are separate subsequent integration tasks.

Research priorities are a controlled TeX comment ablation, qualitative error analysis, independent multi-evidence relevance annotation, and paper/topic-aware data separation. Structure-aware passages, citation-aware ranking and metric learning will be evaluated against appropriate baselines once evaluation data support them. The existing pilot remains a development set.

## 9. Detailed research reports

- Data: [Research 08.5b EDA](research08_5b_eda.md), [Corpus expansion](corpus_expansion_v1.md).
- Lexical retrieval: [BM25 baseline](bm25_baseline_v1.md), [Corpus scaling](bm25_corpus_scaling_v1.md), [Preprocessing](bm25_preprocessing_v1.md), [Expanded preprocessing](bm25_preprocessing_corpus_scaling_v1.md), [BM25+ diagnostic](bm25_plus_diagnostic_v1.md).
- Dense retrieval: [Dense baseline](dense_baseline_v1.md), [BGE-large diagnostic](dense_large_diagnostic_v1.md), [Dense corpus scaling](dense_corpus_scaling_v1.md).
- Fusion and reranking: [RRF baseline](hybrid_rrf_v1.md), [Expanded RRF](hybrid_corpus_scaling_v1.md), [Candidate union](candidate_union_v1.md), [Cross-encoder baseline](cross_encoder_rerank_v1.md), [Expanded candidate union and CE](cross_encoder_corpus_scaling_v1.md).
