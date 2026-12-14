# Scientific Research Assistant

**Citation-Aware Retrieval and Evidence-Grounded RAG for Scientific Papers**

A master's annual research project exploring how to search and answer questions across a scientific paper **and the publications it cites**, while preserving verifiable evidence and its original source.

> **Project status — 14 December 2026:** Citation-neighborhood construction,
> provenance-preserving TeX extraction, and lexical/dense/hybrid retrieval with
> cross-encoder reranking have been implemented and evaluated on an exploratory
> corpus of 1,403 paragraphs from 22 papers, with 35 QA candidates from seven papers.
> The retrieval runtime is exposed through FastAPI, with PostgreSQL persistence,
> Alembic migrations, JWT authentication, role-based access control, personal
> search history and administrative statistics. Docker Compose deployment has
> been verified on an NVIDIA GPU, including initialization from an empty database
> and successful authenticated HTTP retrieval. The full local suite passed
> 669 tests against a newly initialized PostgreSQL instance.
> Independent relevance labels, task-specific fine-tuning, integrated ingestion
> and grounded answer generation remain pending.

**Latest research summary:** [Checkpoint 3 — Retrieval experiments](research/reports/ml_checkpoint3_summary_v1.md).

**Run the application:** [Docker Compose quick start](#run-with-docker-compose-and-nvidia-gpu).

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

Solid arrows represent the research and retrieval data flow. The local HTTP
inference service queries a prepared corpus; acquisition and index updates
will be integrated separately. Citation links currently guide corpus
construction, not retrieval ranking. Equal-weight RRF is retained as an
experimental comparator rather than part of the selected retrieval pipeline.

The service keeps the frozen corpus and validated document embeddings as its
retrieval inputs. PostgreSQL stores the versioned corpus, user accounts, search
requests and ranked results; it does not replace BM25 or the NumPy dense
index. A successful authenticated retrieval saves its request and results in
one transaction. Paper and paragraph lookup expose original source provenance.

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

### Service and persistence

- FastAPI exposes health, runtime metadata, retrieval, and scientific corpus
  navigation. One inference pipeline is loaded per worker.
- SQLAlchemy models versioned corpus snapshots, papers, paragraphs, users,
  search requests and results. Alembic manages schema changes. The corpus
  importer verifies an existing snapshot instead of duplicating it.
- Accounts are created through a local CLI. Passwords are hashed with Argon2id;
  signed HS256 JWTs (30-minute lifetime) identify active users. Roles (`user` and `admin`) are resolved
  from PostgreSQL on each protected request.
- Retrieval in database mode requires authentication and saves owner-scoped
  history. Users can read and delete only their own history, including admins.
  The admin role additionally permits access to global aggregate statistics.
- Docker Compose coordinates PostgreSQL, one-shot migration/corpus initialization,
  and the GPU API. The database and model cache reside in separate named volumes.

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
- The HTTP API retrieves and reranks evidence from the frozen corpus; it does
  not generate answers or abstain on out-of-domain questions. Reranker scores
  are not calibrated probabilities of evidence sufficiency.
- Deployment is intended for local development and demonstration. TLS, public
  account registration, refresh tokens, rate limiting and production secret
  management are outside the current scope. The Compose stack is not the
  previously audited read-only/offline standalone container.

## Engineering and Reproducibility

### Tooling and repository organization

Python 3.12, uv, pylatexenc, rank-bm25, Snowball stemming, NumPy,
Sentence Transformers, PyTorch, Pydantic, FastAPI, SQLAlchemy, PostgreSQL 16,
psycopg, Alembic, pwdlib/Argon2id, PyJWT, Ruff, strict mypy, pytest,
pre-commit, Docker Compose and GitHub Actions.

```text
scientific-research-assistant/
├── .github/workflows/       # CI, including PostgreSQL integration tests
├── alembic/                 # versioned database migrations
├── alembic.ini
├── research/
│   ├── spikes/              # acquisition, extraction, QA and retrieval experiments
│   ├── prompts/             # QA-generation prompts
│   ├── reports/             # research reports and reproduction instructions
│   └── data/                # selected versioned source/QA/retrieval artifacts
├── src/sra/                 # retrieval runtime, FastAPI, authentication
│   └── db/                  # persistence, corpus importer and user creation CLI
├── tests/                   # regression and PostgreSQL integration tests
├── Dockerfile
├── .dockerignore
├── compose.yaml
├── .env.example
├── pyproject.toml
├── uv.lock
└── README.md
```

Original arXiv archives under `research/data/arxiv/` and model weights are not
versioned. The repository retains selected source and QA JSONL, retrieval
outputs and four document/query embedding NPZ artifacts. The frozen corpus files
have explicit line-ending rules in `.gitattributes` to preserve their
byte-level hashes on checkout.

### Run with Docker Compose and NVIDIA GPU

This is the recommended local deployment with persistence. Requirements:

- Docker Engine with Compose and working NVIDIA GPU access (Docker Desktop
  with WSL2 on the tested Windows workstation);
- the checked-out repository and tracked frozen corpus/embedding artifacts;
- network access on the first image build and when uncached model weights
  need to be downloaded;
- sufficient storage for CUDA-enabled PyTorch and the model cache.

From the repository root, prepare a local `.env` using the
[configuration template](.env.example). Use a random hexadecimal PostgreSQL
password (the URL is assembled by Compose) and a separate random JWT signing
secret of at least 32 bytes. For example, with Python 3 installed:

```bash
python - <<'PY'
from pathlib import Path
from secrets import token_hex

with Path(".env").open("x", encoding="utf-8", newline="\n") as file:
    file.write(
        f"POSTGRES_PASSWORD={token_hex(24)}\n"
        f"SRA_JWT_SECRET={token_hex(32)}\n"
        "SRA_API_PORT=8000\n"
    )
PY
```

The exclusive creation mode prevents accidental replacement of an existing
configuration. Keep the generated values stable for the same database volume
and across API restarts. Do not commit or share `.env`. If the shell contains
conflicting `POSTGRES_PASSWORD`, `SRA_JWT_SECRET` or `SRA_API_PORT` values,
unset them before using the file. The template contains no real secrets.

Create or reuse the external Hugging Face cache volume and launch the stack:

```bash
docker volume create sra-hf-cache
docker compose config --quiet
docker compose up -d --build
docker compose ps -a
docker compose logs init
docker compose logs -f api
```

After startup, stop following the logs with Ctrl+C. The expected state is
`db` healthy, `init` exited with code 0, and `api` healthy.

```mermaid
flowchart TD
    DB["db: PostgreSQL 16"] -->|healthy| INIT["init: Alembic and corpus import"]
    INIT -->|exit code 0| API["api: FastAPI and CUDA retrieval"]
    DB <--> API
    DB --- VOL["postgres_data: persistent database"]
    API --- HF["sra-hf-cache: external model cache"]
```

- The `init` and `api` services share the same application image.
- Database migrations and the frozen corpus import must succeed before API
  startup. Initialization is safe to repeat for the same corpus.
- PostgreSQL is only reachable through the Compose network; its port is not
  published on the host. The API is bound to `127.0.0.1:8000` by default.
- The image runs as the non-root user `sra`, includes migrations and frozen
  inputs, and installs dependencies from `uv.lock`. Model weights are
  downloaded or read from the external cache at startup.
- No accounts are created automatically. Create them using the CLI below.

Use `http://127.0.0.1:8000/docs` for interactive API documentation (adjust
the port if `SRA_API_PORT` differs). Wait until the service reports healthy
before sending retrieval requests.

To inspect the database and confirm the schema matches the ORM:

```bash
docker compose exec db psql -U sra -d sra -c "SELECT version_num FROM alembic_version;"
docker compose exec -T api alembic check
```

To stop the stack while keeping its data, and later start it again:

```bash
docker compose down
docker compose up -d --no-build
```

Do not use `docker compose down -v` unless you deliberately intend to delete
the Compose-managed PostgreSQL data. The external model cache is independent
of the Compose stack. The separate native-development database, if present,
is not used by this stack.

### Create accounts and use the API

Create a regular user and, if needed, an administrator once the API is running:

```bash
docker compose exec api python -m sra.db.create_user researcher
docker compose exec api python -m sra.db.create_user administrator --role admin
```

On Windows Git Bash, prefix either interactive command with `winpty` if
secure password input or TTY allocation does not work. Usernames must contain
3–64 lowercase ASCII letters, digits or underscores and start with a letter.
Passwords must contain 15–128 characters and are entered interactively.

The following routes are available in database mode:

| Method and path | Access | Purpose |
|---|---|---|
| `GET /health` | Public | Service readiness |
| `GET /info` | Public | Runtime, corpus and model metadata |
| `GET /papers` | Public | Paginated paper list |
| `GET /papers/{paper_id}` | Public | Paper metadata and paragraph references |
| `GET /paragraphs/{source_id}` | Public | Original paragraph and provenance |
| `POST /auth/login` | Credentials | Issue a Bearer access token |
| `GET /auth/me` | Authenticated | Current user identity and role |
| `POST /retrieve` | Authenticated | Rank and persist evidence |
| `GET /history` | Authenticated | Paginated own search history |
| `GET /history/{request_id}` | Owner | Stored request and ranked results |
| `DELETE /history` | Authenticated | Delete all own search history |
| `GET /stats` | Admin | Aggregate persisted service statistics |

List endpoints support `limit` (1–100, default 50) and `offset`
(0–1,000,000, default 0). Retrieval accepts a nonblank question of up to
4,096 characters, a separate dense-encoder token budget of 512, and
`top_k` between 1 and 10 (default 10). Invalid queries return HTTP 422.
Results include ranks, cross-encoder scores and original source provenance.
A saved retrieval returns its request identifier in `X-SRA-Request-ID`.

To authenticate, open Swagger UI at `/docs` and execute `POST /auth/login`
with the username and password of the account you created. Copy the returned
`access_token` into the Bearer **Authorize** dialog, or read it into a local
Bash variable without displaying it:

```bash
BASE_URL="http://127.0.0.1:8000"
IFS= read -r -s -p "Access token: " SRA_TOKEN
printf '\n'

curl -fsS "$BASE_URL/health"
curl -fsS "$BASE_URL/info"
curl -fsS "$BASE_URL/papers?limit=5"
curl -fsS "$BASE_URL/auth/me" \
  -H "Authorization: Bearer $SRA_TOKEN"
curl -fsS "$BASE_URL/retrieve" \
  -H "Authorization: Bearer $SRA_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why is scaled dot-product attention used?","top_k":5}'
curl -fsS "$BASE_URL/history" \
  -H "Authorization: Bearer $SRA_TOKEN"
```

Using an administrator's token:

```bash
curl -fsS "$BASE_URL/stats" \
  -H "Authorization: Bearer $SRA_TOKEN"
```

The stats response contains `registered_users`, `saved_requests`,
`saved_results` and `mean_inference_ms`. These are aggregates over the
currently stored data (including any legacy requests without an owner), not
lifetime monitoring counters or HTTP latency benchmarks. When there are no saved requests in the database, the mean inference time
is null.

An absent, expired or invalid token gives HTTP 401 for protected endpoints
when authentication is configured. A regular user receives HTTP 403 from
`/stats`. Even administrators cannot read another user's history;
a foreign or missing request returns HTTP 404. Deleting history affects only
the authenticated user's requests and their corresponding ranked results.

To delete your own history deliberately:

```bash
curl -fsS -X DELETE "$BASE_URL/history" \
  -H "Authorization: Bearer $SRA_TOKEN"
unset SRA_TOKEN
```

**Warning:** this removes all search history for the account, not merely the
last query. The service does not expose an HTTP endpoint for account creation
or role assignment. Do not expose this local deployment directly to an
untrusted network.

### Configuration and native development

| Setting | Purpose |
|---|---|
| `POSTGRES_PASSWORD` | Compose database password; use random hexadecimal text |
| `SRA_API_PORT` | Published loopback HTTP port (Compose default 8000) |
| `SRA_DATABASE_URL` | SQLAlchemy PostgreSQL URL using `postgresql+psycopg`; assembled by Compose |
| `SRA_JWT_SECRET` | JWT signing secret; at least 32 UTF-8 bytes |
| `SRA_DEVICE` | Retrieval device (default `cuda`) |
| `SRA_DATA_DIR` | Frozen artifact directory (native default `research/data`) |
| `HF_HOME` | Hugging Face model cache directory |
| `HF_HUB_OFFLINE` | Optional offline Hub mode when all required weights are cached |
| `SRA_TEST_DATABASE_URL` | Connection URL for PostgreSQL integration tests |

The local `.env` is used for Compose interpolation; native commands read
the process environment. A native PostgreSQL URL typically has the form
`postgresql+psycopg://sra:<password>@127.0.0.1:15433/sra`.
URL-encode special characters in credentials if necessary.

For native development, install uv and sync the locked environment:

```bash
uv sync --locked --dev
```

To use PostgreSQL natively, provision a database separately, set and export
`SRA_DATABASE_URL` and a stable `SRA_JWT_SECRET`, then run:

```bash
uv run --locked alembic upgrade head
uv run --locked python -m sra.db.import_corpus
uv run --locked python -m sra.db.create_user researcher
uv run --locked uvicorn sra.api:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

A compatible CUDA GPU is needed for the default runtime. A standalone
retrieval-only mode remains available for development and experiments when
`SRA_DATABASE_URL` is deliberately unset:

```bash
(
  unset SRA_DATABASE_URL SRA_JWT_SECRET
  SRA_DEVICE=cuda SRA_DATA_DIR=research/data \
    uv run --locked uvicorn sra.api:app \
      --host 127.0.0.1 --port 8000 --workers 1
)
```

In standalone mode, `/retrieve` does not require a token and does not persist
history. Database-dependent routes are unavailable. This is not the recommended
deployment for a multi-user application. Do not run a native API on the same
port as the Compose API.

### Set up and run checks

From the repository root:

```bash
uv sync --locked --dev
uv lock --check
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked mypy src research/spikes tests alembic
uv run --locked python -m pytest -q
```

The current lock pins CUDA-enabled PyTorch (cu134). The regression suite is
intended to run without downloading model weights or performing real GPU
inference. If `SRA_TEST_DATABASE_URL` is not configured, the PostgreSQL
integration tests are skipped.

For the full suite, create a dedicated disposable PostgreSQL instance, apply
the migrations, and import the frozen corpus before running pytest. Do not
point integration tests at a database containing valuable user data.

For example, after the test-only container has started:

```bash
docker run -d --rm --name sra-postgres-ci \
  -e POSTGRES_DB=sra_test \
  -e POSTGRES_USER=sra \
  -e POSTGRES_PASSWORD=sra_ci_password \
  -p 127.0.0.1:15435:5432 postgres:16
```

Wait until `docker exec sra-postgres-ci pg_isready -h 127.0.0.1 -U sra -d sra_test`
reports accepting connections, then:

```bash
(
  unset SRA_DATABASE_URL
  export SRA_TEST_DATABASE_URL="postgresql+psycopg://sra:sra_ci_password@127.0.0.1:15435/sra_test"

  SRA_DATABASE_URL="$SRA_TEST_DATABASE_URL" \
    uv run --locked alembic upgrade head &&
  SRA_DATABASE_URL="$SRA_TEST_DATABASE_URL" \
    uv run --locked python -m sra.db.import_corpus &&
  uv run --locked python -m pytest -q &&
  SRA_DATABASE_URL="$SRA_TEST_DATABASE_URL" \
    uv run --locked alembic check
)
docker stop sra-postgres-ci
```

The password above is a disposable test credential only. The GitHub Actions
[CI workflow](.github/workflows/ci.yml) configures a PostgreSQL 16 service with a
healthcheck and the analogous preparation and test sequence on Ubuntu. On
14 December 2026 the full local sequence passed 669 tests with no skips on a
clean PostgreSQL database, together with Ruff, strict mypy and Alembic check.
The updated workflow itself still requires confirmation on the GitHub
pull-request runner.

### Deployment validation

The Compose stack was validated on Windows / NVIDIA RTX 2070 SUPER:

- initial database setup applied all migrations through `c737fecbf757`;
- the importer verified 22 papers and 1,403 paragraphs with the frozen corpus ID;
- the GPU API started and served authenticated retrieval;
- administrator creation, authentication, real retrieval, stored history and
  stats worked through HTTP (including a null mean for empty history);
- the database and model cache are configured as separate named volumes.
  A normal stack shutdown preserves these volumes.

The validation used the frozen BGE models, unchanged document embeddings and a
separate persistent database volume. It is an engineering smoke test, not a
new model-quality or controlled latency benchmark.

### Local HTTP regression and image security

The following results apply to the earlier standalone retrieval deployment,
not to the new PostgreSQL/Compose stack or a fresh security scan of its image.

Measured on Windows 10 / RTX 2070 SUPER with Docker Desktop (WSL2),
3–6 December 2026. Five fixed questions (including one out-of-domain
question), one warmup per question, then five sequential measured repeats
per question, top-10 retrieval. Client-observed latency includes response
JSON decoding; p95 uses the nearest-rank convention.

| Environment | Mean (ms) | Median (ms) | P95 (ms) | Ranking consistency |
|---|---:|---:|---:|---:|
| Native CUDA | 121.88 | 117.82 | 146.04 | 25/25 |
| Initial Docker CUDA | 147.39 | 142.77 | 178.52 | 25/25 |
| Hardened Docker CUDA | 138.98 | 134.72 | 170.68 | 25/25 |

Pairwise comparison of the saved results found identical top-10 source IDs
and order in all 25 matched requests per environment pair, zero absolute score
difference across 250 scores per pair, and identical full reference hits
(including provenance) for the first measured repeat of all five questions.
This is a small regression/smoke benchmark, not a retrieval-quality evaluation,
concurrent load test or statistically controlled latency comparison.

Docker Scout scans on 5–6 December 2026 (Critical/High filter) reported
0 Critical and 24 High findings before dependency updates, and 0 Critical
and 16 High afterwards. All eight previously reported fixable findings
disappeared; the remaining six affected Debian source packages had no fixed
version reported at that time. A scan restricted to fixable Critical/High
findings returned zero. Other severities were not assessed by these scans.
Repeat the audit periodically; the result does not establish that the image
is vulnerability-free.

The hardened run was verified with UID/GID 1000, read-only root filesystem
and model cache, zero process capability masks, NoNewPrivs=1, and
Seccomp filter mode. The successful CUDA inference confirms compatibility
of these restrictions with the tested hardware and model cache.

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
| Runtime retrieval and FastAPI | Implemented and validated locally on CUDA, including Docker |
| PostgreSQL, migrations, history, authentication and RBAC | Implemented and tested |
| Docker Compose and persistent deployment | Implemented; clean initialization and HTTP smoke test verified |
| CI with PostgreSQL integration tests | Local sequence verified; GitHub runner confirmation pending |
| Alternative embedding/reranker comparison | Planned controlled research experiment |
| Independent benchmark and structure-aware retrieval | Planned research |
| Integrated ingestion and citation-aware ranking | Planned |
| Metric learning | Planned after suitable training and evaluation data |
| Evidence-grounded RAG | Planned |

The implemented runtime uses BM25, dense query encoding with validated document
embeddings, hybrid candidate union + CE, and FastAPI. It accepts new questions
and returns ranked evidence with provenance without using QA labels or cached
question rankings. The persistence-enabled deployment records owned searches
and administrative aggregate statistics; it still does not generate answers.
Ingestion and corpus updates remain separate integration tasks.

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
