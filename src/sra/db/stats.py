"""Aggregate statistics for persisted retrieval history."""

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.db.models import SearchRequest, SearchResult, User


class SystemStats(BaseModel):
    """Aggregated statistics of the persisted service data."""

    registered_users: int = Field(ge=0)
    saved_requests: int = Field(ge=0)
    saved_results: int = Field(ge=0)
    mean_inference_ms: float | None = Field(ge=0)


def get_system_stats(engine: Engine) -> SystemStats:
    """Return global statistics without loading individual records."""

    users_count = select(func.count()).select_from(User).scalar_subquery()

    results_count = select(func.count()).select_from(SearchResult).scalar_subquery()

    statement = select(
        users_count,
        func.count(SearchRequest.id),
        results_count,
        func.avg(SearchRequest.inference_ms),
    ).select_from(SearchRequest)

    with Session(engine) as session:
        users, requests, results, mean = session.execute(statement).one()

    return SystemStats(
        registered_users=users,
        saved_requests=requests,
        saved_results=results,
        mean_inference_ms=float(mean) if mean is not None else None,
    )
