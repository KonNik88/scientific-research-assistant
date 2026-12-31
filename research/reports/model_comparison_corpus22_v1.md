# Retrieval model comparison: BGE versus Qwen3

## 1. Objective

This study evaluates whether replacing the BGE embedding model and/or
the BGE cross-encoder reranker with Qwen3 alternatives improves
retrieval quality in the Scientific Research Assistant (SRA).

The objectives are:

- Compare dense retrieval quality.
- Evaluate the effect of embedding models on hybrid candidate coverage.
- Compare rerankers on identical candidate pools.
- Estimate uncertainty in paired retrieval quality differences.
- Compare observed computational costs.
- Document the limitations of the current pilot evaluation.

This is an exploratory study, not a confirmatory benchmark.

## 2. Evaluation dataset

| Parameter | Value |
|---|---:|
| Corpus articles | 22 |
| Source paragraphs | 1,403 |
| Evaluation questions | 35 |
| Distinct evidence articles | 7 |
| Known evidence paragraphs per question | 1 |
| Dense retrieval depth | 10 |
| BM25 candidate retrieval depth | 10 |
| Evaluation cutoff | 10 |

The evaluation uses the existing combined QA dataset and frozen
corpus22 source paragraphs.

Source files:

- `source_paragraphs.jsonl`
- `source_paragraphs_research08_5b.jsonl`
- `source_paragraphs_depth1_batch01_v1.jsonl`
- `source_paragraphs_depth1_batch02_v1.jsonl`

The QA dataset contains one known evidence paragraph per question.
Other retrieved paragraphs may also be relevant but are not
exhaustively annotated.

Consequently, Hit@K measures retrieval of the known evidence,
rather than exhaustive recall over all relevant documents.

All configurations are evaluated on the same frozen corpus and
the same questions.

## 3. Models

### 3.1. Dense retrieval

| Model | Hugging Face identifier | Embedding dimension |
|---|---|---:|
| BGE-large | `BAAI/bge-large-en-v1.5` | 1,024 |
| Qwen3 | `Qwen/Qwen3-Embedding-0.6B` | 1,024 |

Pinned revisions:

- BGE-large: `d4aa6901d3a41ba39fb536a557fa166f842b0e09`
- Qwen3: `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`

Both models are evaluated with:

- Maximum sequence length: 512 tokens.
- Batch size: 4.
- L2-normalized float32 embeddings.
- Cosine similarity implemented as a dot product between
  normalized embeddings.

Qwen3 uses its native query prompt:

    Instruct: Given a web search query, retrieve relevant passages that answer the query
    Query:

Documents are encoded without the query instruction.

The Qwen3 model is loaded in float32 precision with
`trust_remote_code=False`.

Although Qwen3 supports substantially longer input sequences,
the 512-token limit is retained for this controlled comparison.

### 3.2. Reranking

| Model | Hugging Face identifier |
|---|---|
| BGE reranker | `BAAI/bge-reranker-base` |
| Qwen3 reranker | `Qwen/Qwen3-Reranker-0.6B` |

Pinned revisions:

- BGE: `2cfc18c9415c912f9d8155881c133215df768a70`
- Qwen3: `e61197ed45024b0ed8a2d74b80b4d909f1255473`

Both rerankers use a maximum input pair length of 512 tokens.

Qwen3 is evaluated through its native Sentence Transformers
CrossEncoder implementation, using the query instruction:

    Given a web search query, retrieve relevant passages that answer the query

The Qwen3 reranker uses the difference between the relevant
and non-relevant token logits as its ranking score.

Raw scores from different model architectures are not directly
compared. Evaluation is based on the resulting rankings.

## 4. Dense retrieval results

| Model | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BGE-large | 20/35 | 24/35 | 26/35 | 30/35 | 0.6436 |
| Qwen3 | 17/35 | 23/35 | 26/35 | 30/35 | 0.5965 |

Replacing BGE-large with Qwen3 produces:

- Lower Hit@1 and Hit@3.
- Identical Hit@5 and Hit@10.
- Lower observed MRR@10.

Individual known-evidence ranks change as follows:

| Rank change | Questions |
|---|---:|
| Improved | 8 |
| Unchanged | 17 |
| Worsened | 10 |

The mean overlap between the two dense top-10 result sets is
5.63 paragraphs.

The models therefore exhibit partially complementary retrieval
behavior. However, Qwen3 does not improve aggregate dense retrieval
quality on this pilot dataset.

These differences are descriptive and do not establish statistically
significant superiority.

## 5. Hybrid candidate coverage

Hybrid candidates are constructed as the union of BM25 and dense
retrieval results, deduplicated by exact source identifier.

Candidate coverage indicates whether the known evidence is present
in the candidate pool before reranking.

| Candidate method | Depth 3 | Depth 5 | Depth 10 |
|---|---:|---:|---:|
| BM25 | 31/35 | 32/35 | 34/35 |
| BM25 + BGE-large | 32/35 | 33/35 | 35/35 |
| BM25 + Qwen3 | 32/35 | 33/35 | 34/35 |

At depth 10:

| Configuration | Coverage | Mean candidate count |
|---|---:|---:|
| BM25 + BGE-large | 35/35 | 15.14 |
| BM25 + Qwen3 | 34/35 | 15.09 |

The question `qa_pilot_0002` illustrates an important difference:

- BGE-large retrieves its known evidence at rank 10.
- Qwen3 retrieves the same evidence at rank 12.
- BM25 top-10 does not contain this evidence.

Consequently, the BGE hybrid candidate pool contains the evidence,
while the Qwen3 hybrid pool does not.

A reranker cannot recover evidence that is absent from its input
candidate set.

## 6. Controlled reranker comparison

A 2 × 2 experimental design is used to separate the effects of
embedding model replacement and reranker replacement.

All four configurations include BM25 candidate retrieval.

| Configuration | Dense encoder | Reranker |
|---|---|---|
| A | BGE-large | BGE |
| B | Qwen3 | BGE |
| C | BGE-large | Qwen3 |
| D | Qwen3 | Qwen3 |

The rerankers score identical frozen candidate pools for each
candidate method. In total, 646 unique question–paragraph pairs
are scored by each reranker.

This controls differences in candidate composition when comparing
rerankers with the encoder held fixed.

### 6.1. Retrieval quality

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 original | 27/35 | 31/35 | 32/35 | 34/35 | 0.8338 |
| BM25 + BGE reranker | 27/35 | 33/35 | 34/35 | 34/35 | 0.8533 |
| BM25 + Qwen3 reranker | 26/35 | 34/35 | 34/35 | 34/35 | 0.8476 |
| A: BGE + BGE | 27/35 | 33/35 | 33/35 | 35/35 | 0.8524 |
| B: Qwen3 + BGE | 27/35 | 33/35 | 33/35 | 34/35 | 0.8517 |
| C: BGE + Qwen3 | 26/35 | 33/35 | 35/35 | 35/35 | 0.8476 |
| D: Qwen3 + Qwen3 | 26/35 | 34/35 | 34/35 | 34/35 | 0.8476 |

Configurations A and C retrieve all 35 known evidence paragraphs
within the top 10.

Configuration C additionally achieves Hit@5 of 35/35, compared
with 33/35 for configuration A.

However, configuration A has a slightly higher observed MRR@10
and Hit@1.

These metrics reveal different trade-offs rather than a universally
better ranking configuration.

## 7. Paired statistical analysis

### 7.1. Methodology

The statistical analysis uses paired observations because all
configurations are evaluated on the same questions.

For a known evidence rank r, reciprocal rank at cutoff 10 is:

    RR@10 = 1/r, if 1 <= r <= 10
    RR@10 = 0, otherwise

MRR@10 is the mean reciprocal rank over all questions.

For every paired comparison:

    delta_i = RR_after_i - RR_before_i

The mean paired difference estimates the observed change in MRR@10.

Four comparisons are investigated:

- A → B: encoder replacement with BGE reranker fixed.
- A → C: reranker replacement with BGE encoder fixed.
- B → D: reranker replacement with Qwen3 encoder fixed.
- C → D: encoder replacement with Qwen3 reranker fixed.

Implemented statistical procedures:

1. Paired question-level percentile bootstrap.
2. Paper-cluster percentile bootstrap.
3. Question-level paired sign-flip test.
4. Paper-cluster sign-flip test.
5. Exact McNemar tests for Hit@1, Hit@3, Hit@5 and Hit@10.

Bootstrap settings:

- Number of resamples: 20,000.
- Random seed: 42.
- Confidence level: 95%.

Paper-cluster bootstrap resamples the seven evidence-article
clusters with replacement and computes a question-weighted
mean difference within each resample.

The cluster-level analysis is included because questions associated
with the same evidence article may not be independent.

Sign-flip tests use exact enumeration when feasible and otherwise
use Monte Carlo sampling.

### 7.2. Results

Positive differences favor the replacement configuration.

| Comparison | Delta MRR@10 | Question-level 95% CI | Paper-cluster 95% CI | Question p-value | Cluster p-value |
|---|---:|---|---|---:|---:|
| A → B | -0.00068 | [-0.01497, 0.01361] | [-0.01429, 0.01361] | 1.0000 | 1.0000 |
| A → C | -0.00476 | [-0.11673, 0.10952] | [-0.06905, 0.06190] | 0.9705 | 1.0000 |
| B → D | -0.00408 | [-0.10952, 0.10478] | [-0.07075, 0.06259] | 1.0000 | 1.0000 |
| C → D | 0.00000 | [-0.02143, 0.02143] | [-0.02143, 0.02143] | 1.0000 | 1.0000 |

All confidence intervals include zero.

None of the paired sign-flip or exact McNemar tests provides
evidence of a statistically significant difference at the
nominal 0.05 significance level.

### 7.3. Individual rank changes

| Comparison | Improved | Unchanged | Worsened |
|---|---:|---:|---:|
| A → B | 1 | 32 | 2 |
| A → C | 7 | 21 | 7 |
| B → D | 6 | 22 | 7 |
| C → D | 1 | 33 | 1 |

These counts use exact evidence ranks, with absent evidence
treated as ranked after all retrieved candidates.

Similar aggregate metrics do not imply identical rankings.
For example, configurations C and D have identical MRR@10
despite two individual evidence rank changes.

### 7.4. Interpretation

The results do not establish superiority or equivalence of
the compared models.

The study is limited by:

- A small evaluation set of 35 questions.
- Only seven distinct evidence-article clusters.
- Potential dependence between questions and evidence articles.
- Incomplete relevance annotations.
- Exploratory comparisons selected within the existing pilot study.
- Multiple comparisons without multiplicity adjustment.

Question-level statistical tests do not account for all possible
dependencies. Paper-cluster analyses offer a sensitivity check,
but inference based on only seven clusters remains uncertain.

The absence of statistically significant differences must not be
interpreted as evidence that the models are equivalent.

## 8. Computational measurements

Experiments are conducted on a local NVIDIA GeForce RTX 2070 SUPER
with 8 GiB of VRAM.

Environment:

- Windows.
- PyTorch 2.15.0+cu134.
- Transformers 5.23.0.
- Sentence Transformers 6.3.0.

### 8.1. Dense retrieval

| Measurement | BGE-large | Qwen3 |
|---|---:|---:|
| Encoding 1,403 paragraphs | 23.275 s | 34.584 s |
| Encoding 35 questions | 0.216 s | 0.397 s |
| Similarity matrix calculation | 0.000851 s | 0.000806 s |
| Peak allocated GPU memory | 1.344 GiB | 2.334 GiB |
| Peak reserved GPU memory | 1.400 GiB | 2.436 GiB |
| Truncated paragraphs | 2 | 1 |

The BGE-large control run reproduces the previously frozen
dense retrieval results.

### 8.2. Reranking

| Measurement | BGE | Qwen3 |
|---|---:|---:|
| Unique scored pairs | 646 | 646 |
| Total predict time | 5.09 s | 27.80 s |
| Pairs exceeding 512 tokens | 5 | 6 |
| Truncated known evidence pairs | 0 | 0 |

The Qwen3 reranker uses approximately 5.46 times as much
scoring time in this experiment.

Its observed peak allocated GPU memory is 2.326 GiB,
and peak reserved GPU memory is 2.455 GiB.

Comparable peak GPU memory measurements were not recorded
for the BGE reranker in this specific run.

These measurements are single-run experimental observations,
not repeated performance benchmarks.

Predict time includes internal tokenization of the experimental
pairs and must not be interpreted as per-query latency,
end-to-end service latency, or a production throughput benchmark.

## 9. Visualization

The following interactive visualizations are implemented:

1. Retrieval quality heatmap.
2. Forest plot of paired MRR differences with confidence intervals.
3. Sankey diagrams of evidence-rank group transitions.
4. Stacked bars of improved, unchanged and worsened evidence ranks.
5. Reranker quality versus observed experimental scoring time.

The Sankey diagrams use four rank groups:

- Top-1.
- Top-2–5.
- Top-6–10.
- Outside Top-10 or absent from the candidate pool.

The diagrams allow switching between all four paired comparisons.

The visualization script reads frozen rankings and statistical
results without loading or running ML models.

Plotly is isolated in the `research` dependency group.

## 10. Reproducibility

### 10.1. Research artifacts

Artifacts are stored under `research/data/retrieval/`.

| Artifact | SHA-256 |
|---|---|
| `dense_corpus22_qwen_v1.jsonl` | `9d55ea0e6234e0cb713d9374ef6f907dfb01c0baf81ecdffbcc6525f2bd5c7f2` |
| `dense_corpus22_qwen_embeddings_v1.npz` | `82f3edd60231e4720caf8dcfaa93b8a0b14f37a8d048f57d5b1ba0b0732a4c28` |
| `candidate_union_corpus22_qwen_v1.jsonl` | `7bad2524c34350995c7ede87ca9de976eb8e277f2377468dad1cff4d1c6f52a6` |
| `cross_encoder_corpus22_bge_comparison_v1.jsonl` | `9473e09e1927832daa356580964cb950de68f2b4f92adb7f707f689123562b4c` |
| `cross_encoder_corpus22_qwen_comparison_v1.jsonl` | `68a2b8b4a9b50649f68a37b64189d9644f5ab44708c63d4bba28945ca43ae39c` |
| `model_comparison_statistics_corpus22_v1.json` | `4ef7bac9f415cae9349633d4bf8d0c2c5546562f8172100c9c1ad44e0fe5416d` |

The statistics and visualization scripts validate the identities
of the frozen experimental inputs.

The statistics artifact was reproduced with byte-level equality
after extracting the shared ranking-loading function.

### 10.2. Implementation

Research scripts:

- `research/spikes/dense_baseline.py`
- `research/spikes/candidate_union_diagnostic.py`
- `research/spikes/cross_encoder_rerank_diagnostic.py`
- `research/spikes/model_comparison_statistics.py`
- `research/spikes/model_comparison_visualization.py`

Associated tests:

- `tests/test_dense_baseline.py`
- `tests/test_candidate_union_diagnostic.py`
- `tests/test_cross_encoder_rerank_diagnostic.py`
- `tests/test_model_comparison_statistics.py`
- `tests/test_model_comparison_visualization.py`

### 10.3. Regenerate statistics and visualizations

From the repository root:

```bash
uv sync --locked --group research

control_dir=$(mktemp -d)

uv run --locked --group research python \
    -m research.spikes.model_comparison_statistics \
    --output "$control_dir/statistics.json"

cmp \
    "$control_dir/statistics.json" \
    research/data/retrieval/model_comparison_statistics_corpus22_v1.json
```

Generate an interactive HTML report:

```bash
uv run --locked --group research python \
    -m research.spikes.model_comparison_visualization \
    --output "$control_dir/model_comparison_corpus22_v1.html"
```

The HTML report is self-contained and can be opened offline.
It is not tracked in Git because it is reproducible from the
stored experiment artifacts and includes the Plotly.js library.

Run the statistics and visualization tests:

```bash
uv run --locked --group research python -m pytest \
    tests/test_model_comparison_statistics.py \
    tests/test_model_comparison_visualization.py -q
```

## 11. Engineering decision

The existing BGE-based runtime configuration is retained.

Reasons:

1. BGE-large achieves higher observed dense MRR@10.
2. BM25 + BGE-large provides complete known-evidence candidate coverage
   on the current pilot dataset.
3. The Qwen3 alternatives do not demonstrate a statistically
   supported improvement.
4. Qwen3 has higher observed computational costs in the current setup.
5. There is insufficient evidence to justify replacing the
   existing runtime models.

This is a provisional engineering decision based on the available
pilot evidence and hardware constraints, not a claim that BGE is
universally superior.

The experiments do not modify the production retrieval configuration,
FastAPI endpoints, or PostgreSQL schema.

## 12. Future work

The next research stage should prioritize evaluation quality
before further model selection.

Planned directions:

- Expand the scientific article corpus.
- Increase the number and diversity of evaluation questions.
- Increase the number of independent evidence-article groups.
- Annotate multiple relevant evidence paragraphs where appropriate.
- Introduce held-out evaluation data.
- Define primary metrics and comparisons in advance.
- Re-evaluate statistical uncertainty on the expanded dataset.
- Investigate alternative and larger embedding and reranker models.
- Study task-specific query instructions.
- Investigate citation-aware candidate retrieval and ranking.
- Benchmark latency and GPU memory using repeated controlled runs.
- Continue developing the research assistant interface and
  downstream evidence-grounded answer generation.

## 13. Conclusion

The current study establishes a reproducible model comparison
framework for SRA, combining frozen retrieval experiments,
paired statistical analysis and interactive visualization.

The BGE-based configuration remains a reasonable operational
baseline under the current hardware and evaluation constraints.

The primary scientific limitation is the size and structure of
the evaluation dataset rather than the absence of additional
model variants.

Further conclusions about model superiority require a larger,
more diverse and independently evaluated dataset.