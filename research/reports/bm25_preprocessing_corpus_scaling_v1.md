# BM25 Preprocessing Corpus Scaling v1

**Project:** Scientific Research Assistant

**Date:** 2026-11-24

**Branch:** `feat/bm25-preprocessing-scaling`

**Status:** Exploratory retrieval experiment completed; independent evidence verification pending.

## 1. Objective

Evaluate whether the effect of lexical preprocessing observed on the original 482-paragraph corpus persists after expansion to 1,403 paragraphs. Compare four fixed BM25 configurations and measure the complementarity of the strongest observed lexical configuration with the two previously evaluated BGE encoders.

The experiment uses the same 35 QA candidates and known evidence identifiers as the historical experiments. It evaluates corpus scaling, not generalization to unseen questions.

## 2. Data and experimental controls

| Configuration | Papers | Source paragraphs | QA candidates |
|---|---:|---:|---:|
| Original | 7 | 482 | 35 |
| Expanded | 22 | 1,403 | 35 |

The expanded corpus consists of four source JSONL files under `research/data/qa_pilot/`:

- `source_paragraphs.jsonl`
- `source_paragraphs_research08_5b.jsonl`
- `source_paragraphs_depth1_batch01_v1.jsonl`
- `source_paragraphs_depth1_batch02_v1.jsonl`

The QA file is `qa_combined_candidates_v2.jsonl`. Source records, evidence identifiers, and questions are unchanged. No new TeX cleaning or filtering was introduced. See `corpus_expansion_v1.md`, `bm25_corpus_scaling_v1.md`, and `dense_corpus_scaling_v1.md` for the preceding experiments.

The historical and expanded raw BM25 outputs are used as separate reference artifacts. Known-evidence ranks for the `baseline` mode reproduced the corresponding raw BM25 ranks. QA and known-evidence identifiers were consistent across all compared retrieval artifacts.

## 3. Retrieval method

`research/spikes/bm25_preprocessing_experiment.py` evaluates the same four preprocessing modes as the historical experiment:

| Mode | Stopword removal | English Snowball stemming |
|---|---|---|
| `baseline` | No | No |
| `stop` | Yes | No |
| `stem` | No | Yes |
| `stop_stem` | Yes | Yes |

All modes use the existing lowercase regex tokenizer and BM25Okapi with `k1=1.5`, `b=0.75`, and `epsilon=0.25`. The predefined stopword set is unchanged. Stemming applies only to alphabetic tokens; query tokens are deduplicated. Documents are ranked by descending BM25 score, with source ID as a deterministic tie-breaker.

The CLI now accepts repeated `--source-file` arguments and a `--baseline-file` argument. The default configuration remains the original corpus and historical raw BM25 reference. The algorithm and output schema are unchanged. The output contains per-query known-evidence ranks and scores for all four modes, not full ranked lists.

## 4. Aggregate results

### Original corpus (482 paragraphs; historical experiment reproduced)

| Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| baseline | 21/35 | 29/35 | 30/35 | 31/35 | 0.7207 |
| stop | 23/35 | 28/35 | 30/35 | 32/35 | 0.7434 |
| stem | 24/35 | 30/35 | 33/35 | 34/35 | 0.7833 |
| stop_stem | 28/35 | 31/35 | 33/35 | 34/35 | 0.8510 |

### Expanded corpus (1,403 paragraphs)

| Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| baseline | 19/35 | 29/35 | 30/35 | 31/35 | 0.6860 |
| stop | 21/35 | 27/35 | 31/35 | 32/35 | 0.7088 |
| stem | 22/35 | 30/35 | 31/35 | 33/35 | 0.7431 |
| stop_stem | 27/35 | 31/35 | 32/35 | 34/35 | 0.8338 |

On the expanded corpus, stop/stem increases Hit@1 from 54.29% to 77.14%, Hit@10 from 88.57% to 97.14%, and MRR@10 by 0.1478 relative to raw BM25. The stop/stem MRR@10 decreases by 0.0172 compared with its historical value.

The number of empty tokenized documents increases from 2 to 3 for `stop` and `stop_stem`; it remains zero for the other modes. All modes have zero nonpositive known-evidence scores in both corpora. No source records were removed.

## 5. Per-query stop/stem rank changes with corpus expansion

Of the 35 QA candidates, 28 known-evidence ranks are unchanged, 2 improve, and 5 worsen.

| QA ID | Original rank | Expanded rank | Delta (new - old) |
|---|---:|---:|---:|
| qa_08_5b_recovery_930be22e40ab | 5 | 7 | +2 |
| qa_manual_topup_0001 | 4 | 8 | +4 |
| qa_pilot_0007 | 6 | 4 | -2 |
| qa_manual_topup_0002 | 1 | 2 | +1 |
| qa_pilot_0011 | 2 | 1 | -1 |
| qa_pilot_0002 | 25 | 26 | +1 |
| qa_08_5b_preliminary_0009 | 1 | 2 | +1 |

For `qa_08_5b_recovery_930be22e40ab`, raw BM25 ranks known evidence 128th on the expanded corpus, whereas stemming and stop/stem both rank it seventh. Conversely, for `qa_pilot_0002`, stop/stem worsens the raw BM25 rank from 14 to 26; BGE-large ranks this evidence tenth. These cases motivate complementary retrieval rather than selecting a single method on aggregate metrics alone.

## 6. Candidate-pool complementarity

Coverage is the number of questions whose known evidence occurs in at least one retriever's first k results. It is not Hit@k of a fused or reranked list. Two retrievers contribute at most 2k distinct candidates per question.

| k per retriever | Stop/Stem alone | Stop/Stem + BGE-small | Stop/Stem + BGE-large |
|---:|---:|---:|---:|
| 1 | 27/35 | 27/35 | 30/35 |
| 3 | 31/35 | 32/35 | 32/35 |
| 5 | 32/35 | 33/35 | 33/35 |
| 10 | 34/35 | 34/35 | 35/35 |
| 20 | 34/35 | 35/35 | 35/35 |

At k=10, BGE-large recovers the sole stop/stem miss (`qa_pilot_0002`); BGE-small does not recover it until k=20. Both combinations cover all 35 known evidence records at k=20. At k=1, BGE-large additionally covers `qa_08_5b_preliminary_0001`, `qa_08_5b_preliminary_0009`, and `qa_manual_topup_0002`.

The results support testing two-retriever configurations. They do not establish the optimal candidate depth, encoder, or final pipeline for unseen queries.

## 7. Reproducibility

Historical reproduction:

```bash
uv run --locked python -m research.spikes.bm25_preprocessing_experiment
```

Expanded experiment (use a fresh output path when repeating, because the writer refuses overwrite):

```bash
uv run --locked python -m research.spikes.bm25_preprocessing_experiment \
  --source-file source_paragraphs.jsonl \
  --source-file source_paragraphs_research08_5b.jsonl \
  --source-file source_paragraphs_depth1_batch01_v1.jsonl \
  --source-file source_paragraphs_depth1_batch02_v1.jsonl \
  --baseline-file research/data/retrieval/bm25_corpus22_v1.jsonl \
  --output research/data/retrieval/bm25_preprocessing_corpus22_v1.jsonl
```

Artifact: `research/data/retrieval/bm25_preprocessing_corpus22_v1.jsonl` (35 records).

SHA-256: `59029d0e17ca5af0603b04e5e49e04282ecd71afa3936d7b37e7b69c2c1cdbd3`

The saved artifact was read back for QA/evidence consistency, raw BM25 rank reproduction, stop/stem rank changes, and candidate-pool coverage. Existing preprocessing tests (4), Ruff, and mypy passed before the expanded experiment.

## 8. Limitations and next steps

- The same preliminary 35 QA candidates are used throughout. Their known evidence remains pending independent verification, and additional valid evidence may exist.
- Preprocessing choices were explored using this QA set; these results are descriptive, not an independent estimate of generalization.
- BM25 corpus scaling changes both the candidate pool and corpus-dependent statistics, including IDF and average document length.
- Raw LaTeX includes structural commands and potentially inactive comments. No comment-stripping ablation is included in this experiment.
- Candidate-pool coverage does not measure the ordering achieved by RRF or a cross-encoder. Perfect known-evidence coverage on this pilot does not establish perfect retrieval.

Next, reuse the existing equal-weight RRF implementation (`k=60`) with the expanded stop/stem configuration and each of the two BGE rankings. Evaluate candidate union and cross-encoder reranking at fixed candidate depths. Keep the historical experiments immutable. Evaluate TeX comment removal separately, and obtain independently annotated evidence before selecting final models or training a retriever.
