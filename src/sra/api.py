"""HTTP API for scientific paragraph retrieval."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TypedDict

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.engine import Engine
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import (
    TimeoutError as SQLAlchemyTimeoutError,
)

from sra import dense, frozen_corpus, reranking
from sra.auth_api import BearerCredentials, require_auth_context, require_current_user
from sra.auth_api import router as auth_router
from sra.corpus import SourceParagraph
from sra.corpus_api import router as corpus_router
from sra.db.history import (
    check_history_database,
    save_search_history,
)
from sra.db.session import create_db_engine
from sra.frozen_corpus import load_frozen_dense_corpus
from sra.history_api import router as history_router
from sra.pipeline import CANDIDATE_DEPTH, RetrievalPipeline
from sra.retrieval import InvalidQueryError
from sra.security import get_jwt_secret
from sra.stats_api import router as stats_router

logger = logging.getLogger("uvicorn.error.sra")


class CorpusInfo(TypedDict):
    papers: int
    paragraphs: int


class ModelInfo(TypedDict):
    name: str
    revision: str


class RetrievalInfo(TypedDict):
    candidate_depth_per_retriever: int
    dense_model: ModelInfo
    reranker: ModelInfo


class EmbeddingsInfo(TypedDict):
    filename: str
    sha256: str


class ServiceInfo(TypedDict):
    service_version: str
    device: str
    corpus: CorpusInfo
    retrieval: RetrievalInfo
    embeddings: EmbeddingsInfo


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
    database_url: str | None = None,
    jwt_secret: str | None = None,
) -> FastAPI:
    """Create the retrieval API without loading models at import time."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        started = perf_counter()

        resolved_data_dir = (
            data_dir
            if data_dir is not None
            else Path(os.environ.get("SRA_DATA_DIR", "research/data"))
        )

        resolved_device = (
            device if device is not None else os.environ.get("SRA_DEVICE", "cuda")
        )

        resolved_database_url = (
            database_url
            if database_url is not None
            else os.environ.get("SRA_DATABASE_URL")
        )

        corpus_id = frozen_corpus.frozen_corpus_id()

        with ExitStack() as resources:
            engine: Engine | None = None
            resolved_jwt_secret: str | None = None

            if resolved_database_url is not None:
                resolved_jwt_secret = get_jwt_secret(jwt_secret)

                engine = create_db_engine(resolved_database_url)
                resources.callback(engine.dispose)

                try:
                    check_history_database(engine, corpus_id)
                except SQLAlchemyError as exc:
                    logger.error(
                        "Database startup check failed error_type=%s",
                        type(exc).__name__,
                    )
                    raise RuntimeError(
                        "Search history database is unavailable"
                    ) from None

                logger.info("Search history persistence enabled")
            else:
                logger.info("Search history persistence disabled")

            data = load_frozen_dense_corpus(resolved_data_dir)

            pipeline = RetrievalPipeline(
                data,
                device=resolved_device,
            )

            info: ServiceInfo = {
                "service_version": app.version,
                "device": resolved_device,
                "corpus": {
                    "papers": len({paragraph.paper_id for paragraph in data.corpus}),
                    "paragraphs": len(data.corpus),
                },
                "retrieval": {
                    "candidate_depth_per_retriever": CANDIDATE_DEPTH,
                    "dense_model": {
                        "name": dense.MODEL_NAME,
                        "revision": dense.MODEL_REVISION,
                    },
                    "reranker": {
                        "name": reranking.MODEL_NAME,
                        "revision": reranking.MODEL_REVISION,
                    },
                },
                "embeddings": {
                    "filename": frozen_corpus.EMBEDDINGS_FILE,
                    "sha256": frozen_corpus.EMBEDDINGS_SHA256,
                },
            }

            app.state.pipeline = pipeline
            app.state.info = info
            app.state.inference_lock = Lock()
            app.state.db_engine = engine
            app.state.corpus_id = corpus_id
            app.state.jwt_secret = resolved_jwt_secret

            logger.info(
                "Retrieval ready device=%s papers=%d paragraphs=%d startup_ms=%.1f",
                resolved_device,
                info["corpus"]["papers"],
                info["corpus"]["paragraphs"],
                (perf_counter() - started) * 1000,
            )

            try:
                yield
            finally:
                del app.state.info
                del app.state.pipeline
                del app.state.inference_lock
                del app.state.db_engine
                del app.state.corpus_id
                del app.state.jwt_secret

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

    @app.get("/info", responses={503: {"description": "Pipeline unavailable"}})
    def service_info(request: Request) -> ServiceInfo:
        """Return the deployment metadata recorded during startup."""
        info: ServiceInfo | None = getattr(request.app.state, "info", None)
        if info is None:
            raise HTTPException(503, detail="Retrieval pipeline is not initialized")
        return info

    @app.post(
        "/retrieve",
        responses={
            401: {"description": "Authentication required in database mode"},
            503: {"description": "Pipeline, authentication or persistence unavailable"},
        },
    )
    def retrieve(
        payload: RetrievalRequest,
        request: Request,
        response: Response,
        credentials: BearerCredentials,
    ) -> RetrievalResponse:
        """Rank source paragraphs for an English scientific question.

        Each hit includes original LaTeX and source coordinates.
        The score is the cross-encoder relevance score.
        top_k limits the final response.

        PostgreSQL mode requires a Bearer token and returns X-SRA-Request-ID
        for the saved search. Standalone searches require no token.

        Invalid payloads, queries without searchable tokens and queries
        beyond the dense encoder token budget return HTTP 422.
        """

        pipeline: RetrievalPipeline | None = getattr(
            request.app.state, "pipeline", None
        )

        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Retrieval pipeline is not initialized",
            )

        user = None
        if (
            request.app.state.db_engine is not None
            or request.app.state.jwt_secret is not None
        ):
            user = require_current_user(require_auth_context(request), credentials)

        try:
            with request.app.state.inference_lock:
                started = perf_counter()

                results = pipeline.search(
                    payload.question,
                    top_k=payload.top_k,
                )

                inference_ms = (perf_counter() - started) * 1000

        except InvalidQueryError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        logger.info(
            "Retrieval results=%d inference_ms=%.1f",
            len(results),
            inference_ms,
        )

        retrieval_response = RetrievalResponse(
            results=[
                RetrievalHit(
                    rank=result.rank,
                    score=result.score,
                    paragraph=result.paragraph,
                )
                for result in results
            ]
        )

        if user is not None:
            engine: Engine = request.app.state.db_engine
            info: ServiceInfo = request.app.state.info
            corpus_id: str = request.app.state.corpus_id

            persistence_started = perf_counter()

            try:
                request_id = save_search_history(
                    engine,
                    user_id=user.id,
                    corpus_id=corpus_id,
                    question=payload.question,
                    top_k=payload.top_k,
                    pipeline_metadata=info,
                    inference_ms=inference_ms,
                    results=results,
                )

            except (
                OperationalError,
                InterfaceError,
                SQLAlchemyTimeoutError,
            ) as exc:
                logger.error(
                    "Search history database unavailable error_type=%s",
                    type(exc).__name__,
                )

                raise HTTPException(
                    status_code=503,
                    detail="Search history database is unavailable",
                ) from None

            except SQLAlchemyError as exc:
                logger.error(
                    "Search history persistence failed error_type=%s",
                    type(exc).__name__,
                )

                raise HTTPException(
                    status_code=500,
                    detail="Failed to save search history",
                ) from None

            persistence_ms = (perf_counter() - persistence_started) * 1000

            response.headers["X-SRA-Request-ID"] = str(request_id)

            logger.info(
                "Search history saved request_id=%s persistence_ms=%.1f",
                request_id,
                persistence_ms,
            )

        return retrieval_response

    app.include_router(corpus_router)
    app.include_router(auth_router)
    app.include_router(history_router)
    app.include_router(stats_router)

    return app


app = create_app()
