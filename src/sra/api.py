"""HTTP API for scientific paragraph retrieval."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sra.corpus import SourceParagraph
from sra.frozen_corpus import load_frozen_dense_corpus
from sra.pipeline import RetrievalPipeline
from sra.retrieval import InvalidQueryError


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    question: str = Field(min_length=1, max_length=4096)
    top_k: int = Field(default=10, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("Question must not be blank")
        return question


class RetrievalHit(BaseModel):
    rank: int = Field(ge=1)
    score: float = Field(allow_inf_nan=False)
    paragraph: SourceParagraph


class RetrievalResponse(BaseModel):
    results: list[RetrievalHit]


def create_app(
    *,
    data_dir: Path | None = None,
    device: str | None = None,
) -> FastAPI:
    """Create the retrieval API without loading models at import time."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_data_dir = (
            data_dir
            if data_dir is not None
            else Path(os.environ.get("SRA_DATA_DIR", "research/data"))
        )
        resolved_device = (
            device if device is not None else os.environ.get("SRA_DEVICE", "cuda")
        )

        data = load_frozen_dense_corpus(resolved_data_dir)
        app.state.pipeline = RetrievalPipeline(data, device=resolved_device)
        app.state.inference_lock = Lock()

        try:
            yield
        finally:
            del app.state.pipeline
            del app.state.inference_lock

    app = FastAPI(
        title="Scientific Research Assistant",
        description="Scientific paragraph retrieval with source provenance.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if getattr(request.app.state, "pipeline", None) is None:
            raise HTTPException(
                status_code=503,
                detail="Retrieval pipeline is not initialized",
            )
        return {"status": "ok"}

    @app.post("/retrieve")
    def retrieve(
        payload: RetrievalRequest,
        request: Request,
    ) -> RetrievalResponse:
        pipeline: RetrievalPipeline | None = getattr(
            request.app.state, "pipeline", None
        )

        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Retrieval pipeline is not initialized",
            )

        try:
            with request.app.state.inference_lock:
                results = pipeline.search(
                    payload.question,
                    top_k=payload.top_k,
                )
        except InvalidQueryError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        return RetrievalResponse(
            results=[
                RetrievalHit(
                    rank=result.rank,
                    score=result.score,
                    paragraph=result.paragraph,
                )
                for result in results
            ]
        )

    return app


app = create_app()
