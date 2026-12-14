
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y \
        --no-install-recommends \
        --only-upgrade \
        zlib1g \
        libpam0g \
        libpam-modules \
        libpam-modules-bin \
        libpam-runtime \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /bin/

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    SRA_DATA_DIR=/app/research/data \
    SRA_DEVICE=cuda \
    HF_HOME=/home/sra/.cache/huggingface

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CONCURRENT_DOWNLOADS=4 \
    UV_CONCURRENT_INSTALLS=2 \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src/ src/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

COPY alembic.ini ./
COPY alembic/ alembic/

COPY research/data/qa_pilot/source_paragraphs.jsonl \
     research/data/qa_pilot/source_paragraphs_research08_5b.jsonl \
     research/data/qa_pilot/source_paragraphs_depth1_batch01_v1.jsonl \
     research/data/qa_pilot/source_paragraphs_depth1_batch02_v1.jsonl \
     research/data/qa_pilot/

COPY research/data/retrieval/dense_corpus22_large_embeddings_v1.npz \
     research/data/retrieval/

RUN useradd --create-home sra \
    && mkdir -p "$HF_HOME" \
    && chown -R sra:sra /home/sra

USER sra

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]

CMD ["uvicorn", "sra.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
