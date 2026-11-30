# Scientific Research Assistant

**Citation-Aware Retrieval and Evidence-Grounded RAG for Scientific Papers**

A master's annual research project exploring how to search and answer questions across a scientific paper **and the publications it cites**, while preserving verifiable evidence and its original source.

> **Project status — November 2026:** Research prototypes for arXiv acquisition,
> citation-neighborhood construction, provenance-preserving TeX extraction and
> lexical/dense/hybrid retrieval with cross-encoder reranking are implemented.
> The current corpus contains 1,403 paragraphs from 22 papers. Evaluation uses
> 35 exploratory QA candidates from seven papers. Independent relevance labels,
> task-specific neural fine-tuning, the inference service and grounded answer
> generation remain pending.

**Latest research summary:** [Checkpoint 3 — Retrieval experiments](research/reports/ml_checkpoint3_summary_v1.md).

## Overview

Scientific papers rarely exist in isolation. Understanding a claim, method, or experimental result often requires following references, opening cited publications, locating relevant passages, and reconstructing their context.

Most "chat with PDF" tools focus on a single document. **Scientific Research Assistant** instead aims to construct a **local, citation-aware corpus** centered on a selected paper, so that evidence can come from both the original paper and its references.

The envisioned system will:

1. accept a scientific paper (initially an arXiv identifier or URL, with PDF ingestion as a fallback);
2. acquire and parse its full text and bibliography;
3. resolve bibliographic references to real publications, retaining unresolved cases explicitly;
4. acquire available cited papers and build a **depth-1 citation neighborhood**;
5. extract structured scientific content with traceable source positions;
6. build and evaluate a question–answer–evidence dataset;
7. compare lexical, dense, hybrid, and reranked retrieval;
8. generate answers grounded in retrieved passages, with verifiable citations.

This is an **independent project**, with possible future integration into [ML Research Radar](https://github.com/KonNik88/ml-research-radar). Integration is not a dependency of the master's project.

## Problem

A scientific claim may depend on a method, equation or experiment described in a
cited publication. Following references and locating the relevant passages is
costly. The research challenge is not just generating a fluent answer, but
finding the right evidence, preserving its origin, and measuring whether it
supports the answer.

## Architecture

```mermaid
flowchart TD
    A[Seed scientific paper] --> B[Source and bibliography acquisition]
    B --> C[Reference resolution and depth-1 acquisition]
    B --> D[Structured TeX extraction]
    C --> D
    D --> E[Source paragraphs and provenance]
    E --> F[BM25 Stop/Stem]
    E --> G[BGE dense retrieval]
    F --> H[Candidate union]
    G --> H
    H --> I[Cross-encoder reranking]
    I --> J[Ranked passages with provenance]
    J -.-> K[Grounded answer generation - planned]
    E -.-> L[QA and evidence dataset]
    L -.-> M[Retrieval evaluation]
    J -.-> M
```

Solid arrows represent the research-stage data flow, not a deployed application.
The planned inference service will query a prepared corpus; acquisition and index
updates will be integrated separately. Citation links currently guide corpus
construction, not retrieval ranking. Equal-weight RRF is retained as an
experimental comparator rather than part of the selected retrieval pipeline.

## Current Implementation

### Scientific sources and extraction

The initial seed is [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
(`1706.03762v7`). Its bibliography contains 40 entries, of which 22 have explicit
arXiv identifiers. Metadata and cached source artifacts were verified for all
22 identified references. Of these, 21 are suitable for the current TeX pipeline;
one requires a PDF fallback. The remaining 18 bibliography entries are not
necessarily unresolvable.

The source-first approach uses arXiv archives rather than treating all papers
as unstructured PDF text. The extraction prototype supports:

- static `\input` / `\include` assembly with original file offsets;
- section headings, paragraphs, display mathematics, tables, figures and lists;
- bibliography, citation observations, reference identifiers and metadata;
- provenance through versioned paper IDs, source hashes, assembled offsets,
  source spans and original `raw_latex`.

The prototype does not compile or execute third-party TeX. Preserving a table or
formula as a block does not imply semantic understanding of its contents. The
current retrieval corpus consists of paragraphs, not all extracted block types.

### Corpus and QA pilot

| Data | Original pilot | Expanded corpus |
|---|---:|---:|
| Papers | 7 | 22 |
| Source paragraphs | 482 | 1,403 |
| QA candidates | 35 | 35 |
| Papers represented by QA | 7 | 7 |
| Distinct nominated evidence paragraphs | 30 | 30 |

The expansion adds 921 paragraphs from 15 papers without modifying the original
records or QA candidates. All 1,403 source IDs are unique. The QA records retain
answers, evidence quotes, source coordinates and generation/review metadata.

The versioned [QA pilot](research/data/qa_pilot/qa_combined_candidates_v2.jsonl)
is technically validated but is not an independently adjudicated gold benchmark.
It serves as an exploratory development set. See
[Research 08.5b EDA](research/reports/research08_5b_eda.md) and
[Corpus expansion](research/reports/corpus_expansion_v1.md).

### Retrieval experiments

| Method | Implementation |
|---|---|
| Lexical | BM25Okapi; raw, stopword removal, Snowball stemming and combined preprocessing |
| Dense | BAAI/bge-small-en-v1.5 and BAAI/bge-large-en-v1.5; normalized embeddings and exact NumPy search |
| Fusion | Equal-weight Reciprocal Rank Fusion (RRF) |
| Candidate generation | Union of lexical and dense top-k results, deduplicated by source ID |
| Reranking | BAAI/bge-reranker-base cross-encoder |

The experiments use fixed inputs, model revisions and preserved output artifacts.
The neural models are pretrained; no task-specific neural fine-tuning has been
performed.

## Selected Retrieval Results

Expanded corpus: 1,403 paragraphs, 35 questions. Hit@k is the number of questions
whose nominated evidence appears within the first k results, out of 35.

| Method | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Raw BM25 | 19 | 30 | 31 | 0.6860 |
| BM25 Stop/Stem | 27 | 32 | 34 | 0.8338 |
| BGE-small | 17 | 26 | 31 | 0.6057 |
| BGE-large | 20 | 26 | 30 | 0.6436 |
| RRF Large | 23 | 32 | 33 | 0.7552 |
| BM25-10 + CE | 27 | 34 | 34 | 0.8533 |
| BM25 + BGE-large (10+10) + CE | 27 | 33 | 35 | 0.8524 |

CE denotes cross-encoder reranking. The depths 10 and 10+10 refer to the number
of candidates from each retriever before deduplication and reranking.

- Stop/stem preprocessing improves the lexical baseline and outperforms both
  standalone dense models on this pilot.
- Expansion tests competition from additional documents, not generalization to
  new questions or scientific domains.
- Equal-weight RRF underperforms BM25 Stop/Stem by MRR@10. Dense retrieval still
  contributes complementary candidates that lexical retrieval misses.
- Reranking improves MRR@10 over the lexical baseline. Increasing the candidate
  depth from 10 to 20 does not improve MRR@10 in the tested configurations.

The provisional service configuration is BM25 Stop/Stem top-10 + BGE-large
top-10 + candidate union + CE. BM25-10 + CE remains a simpler comparator and
resource-conscious alternative. Their observed MRR difference does not establish
statistical superiority.

See the [ML checkpoint summary](research/reports/ml_checkpoint3_summary_v1.md)
for all 14 expanded-corpus configurations, historical comparisons, failure cases
and links to detailed reproduction commands.

## Known Limitations

- The QA pilot is small, partly generated from known source passages and not
  independently adjudicated. It has been used for model selection; no held-out
  test set is available.
- One nominated paragraph per question is not an exhaustive relevance judgment.
  Hit@10 of 35/35 does not imply complete retrieval or answer correctness.
- The current corpus is narrow in scientific scope. Raw LaTeX comments, macros
  and context-dependent fragments may affect retrieval. Full scientific-content
  coverage and semantic table/figure extraction have not been established.
- PDF fallback, unified ingestion for new papers, structure-aware passages,
  citation-aware ranking and evidence sufficiency assessment remain research tasks.
- The HTTP API and grounded answer generation are not yet implemented.
  Reranker scores are not calibrated probabilities of evidence sufficiency.

## Engineering and Reproducibility

### Tooling and repository organization

Python 3.12, uv, pylatexenc, rank-bm25, Snowball stemming, NumPy,
Sentence Transformers, PyTorch, Pydantic, Ruff, strict mypy, pytest,
pre-commit and GitHub Actions.

```text
scientific-research-assistant/
├── .github/workflows/       # CI
├── research/
│   ├── spikes/              # acquisition, extraction, QA and retrieval experiments
│   ├── prompts/             # QA-generation prompts
│   ├── reports/             # research reports and reproduction instructions
│   └── data/                # selected versioned source/QA/retrieval artifacts
├── src/                     # reserved for stabilized application modules
├── tests/                   # offline regression tests
├── pyproject.toml
├── uv.lock
└── README.md
```

Original arXiv archives under `research/data/arxiv/` and model weights are not
versioned. The repository retains selected source and QA JSONL, retrieval
outputs and four document/query embedding NPZ artifacts.

### Set up and run checks

From the repository root, with uv installed:

```bash
uv sync --locked --dev
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy research/spikes tests
uv run --locked python -m pytest -q
```

The current lock pins CUDA-enabled PyTorch (cu134). The recorded local inference
experiments use Windows and an NVIDIA RTX 2070 SUPER. Platform compatibility and
CPU deployment requirements should be checked separately before deployment.
The regression suite is intended to run without downloading model weights or
performing real GPU inference. At commit `5c88b81`, the local checks passed:
358 tests, Ruff lint/format and strict mypy.

### Reproduce an experiment

For example, reproduce the raw BM25 baseline on the expanded corpus using the
versioned input artifacts, without downloading arXiv archives or neural weights:

```bash
uv run --locked python -m research.spikes.bm25_baseline \
  --source-file source_paragraphs.jsonl \
  --source-file source_paragraphs_research08_5b.jsonl \
  --source-file source_paragraphs_depth1_batch01_v1.jsonl \
  --source-file source_paragraphs_depth1_batch02_v1.jsonl \
  --output research/data/retrieval/bm25_corpus22_reproduced.jsonl
```

The output path must not exist. Use fresh paths when reproducing experiments;
do not overwrite historical artifacts. Dense and CE reproduction requires the
corresponding pretrained weights and compatible hardware/software. The detailed
[research reports](research/reports/ml_checkpoint3_summary_v1.md#9-detailed-research-reports)
contain input hashes, model revisions, commands and output diagnostics.

### Research principles

1. **Preserve provenance.** Retain original artifacts, document versions, source offsets, and reversible source mappings.
2. **No silent content loss.** Unknown syntax must be reported or explicitly classified as unsupported.
3. **Measure quality.** Successful execution is not sufficient evidence of extraction completeness or correct citation attribution.
4. **Keep experiments separate.** Validate approaches in `research/`; move stable contracts into `src/` only when justified.
5. **Grow from the corpus.** Inspect real failure cases before extending LaTeX handling; avoid building a full TeX interpreter.
6. **Keep artifacts reproducible.** Record inputs, hashes, parser versions, settings, and evaluation runs.

## Roadmap

| Phase | Status |
|---|---|
| Source acquisition and depth-1 citation neighborhood | Pilot implemented |
| Structured TeX extraction and provenance | Research prototype implemented; coverage and PDF fallback pending |
| Paragraph corpus and QA pilot | 22 papers / 1,403 paragraphs; 35 QA candidates; independent labels pending |
| BM25, dense, RRF and cross-encoder experiments | Exploratory evaluation completed |
| Runtime retrieval and FastAPI | Next engineering milestone |
| Independent benchmark and structure-aware retrieval | Planned research |
| Integrated ingestion and citation-aware ranking | Planned |
| Metric learning | Planned after suitable training and evaluation data |
| Evidence-grounded RAG | Planned |

The runtime will be built incrementally: BM25, BM25 + CE, dense query encoding
with validated document embeddings, hybrid candidate union + CE, then FastAPI.
It will accept new questions and return ranked evidence with provenance without
using QA labels or cached question rankings. Ingestion and corpus updates remain
separate integration tasks.

## Project Scope and Non-goals

The initial deliverable focuses on a seed paper and its direct citation
neighborhood, verifiable scientific evidence and measured retrieval quality.
It does not initially require a distributed search engine, vector database,
generalized GraphRAG, autonomous agents, Kubernetes or a universal document
parser. New infrastructure should address demonstrated research or engineering
needs.

## Relation to ML Research Radar

The two projects are complementary but independent:

- **ML Research Radar:** broader publication discovery, canonical paper identity, metadata reconciliation, and scientific analytics;
- **Scientific Research Assistant:** full-text source processing, local citation corpora, passage retrieval, evidence-based QA, and grounded RAG.

Possible future integration includes a Python package, a service, or a dedicated adapter. The integration boundary and mapping between paper identifiers will be decided after the research components stabilize.

## Academic Context

- **Program:** Master's in Artificial Intelligence, HSE University (Faculty of Computer Science)
- **Project track:** Deep Learning (PRO)
- **Project type:** Individual annual project
- **Supervisor:** Timofey Sobornov
- **Author:** Konstantin Nikiforov
