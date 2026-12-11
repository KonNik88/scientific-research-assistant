"""Authenticated endpoints for reading personal search history."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from sra.auth_api import AuthContext, CurrentUser
from sra.db.history import (
    HistoryDetail,
    HistorySummary,
    get_search_history,
    list_search_history,
)

logger = logging.getLogger("uvicorn.error.sra")

router = APIRouter(prefix="/history", tags=["Search history"])


@contextmanager
def _database_errors() -> Iterator[None]:
    """Translate database failures without exposing private data."""
    try:
        yield
    except (OperationalError, InterfaceError, SQLAlchemyTimeoutError) as exc:
        logger.error("History database unavailable error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="History database is unavailable",
        ) from None
    except SQLAlchemyError as exc:
        logger.error("History database query failed error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="History database query failed",
        ) from None


@router.get(
    "",
    responses={
        401: {"description": "Authentication required"},
        503: {"description": "History or authentication unavailable"},
    },
)
def history(
    user: CurrentUser,
    context: AuthContext,
    response: Response,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> list[HistorySummary]:
    """List the authenticated user's searches."""
    engine, _ = context
    response.headers["Cache-Control"] = "no-store"

    with _database_errors():
        return list_search_history(
            engine,
            user_id=user.id,
            limit=limit,
            offset=offset,
        )


@router.get(
    "/{request_id}",
    responses={
        401: {"description": "Authentication required"},
        404: {"description": "Search not found"},
        503: {"description": "History or authentication unavailable"},
    },
)
def history_detail(
    request_id: UUID,
    user: CurrentUser,
    context: AuthContext,
    response: Response,
) -> HistoryDetail:
    """Return one of the authenticated user's stored searches."""
    engine, _ = context

    with _database_errors():
        detail = get_search_history(engine, user_id=user.id, request_id=request_id)

    if detail is None:
        raise HTTPException(
            status_code=404,
            detail="Search not found",
            headers={"Cache-Control": "no-store"},
        )

    response.headers["Cache-Control"] = "no-store"
    return detail
