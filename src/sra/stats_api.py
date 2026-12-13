"""Administrative endpoints for global service statistics."""

import logging

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from sra.auth_api import AdminUser, AuthContext
from sra.db.stats import SystemStats, get_system_stats

logger = logging.getLogger("uvicorn.error.sra")

router = APIRouter(
    prefix="/stats",
    tags=["Administration"],
)


@router.get(
    "",
    responses={
        401: {"description": "Authentication required"},
        403: {"description": "Administrator privileges required"},
        500: {"description": "Statistics operation failed"},
        503: {"description": "Statistics or authentication unavailable"},
    },
)
def system_stats(
    user: AdminUser,
    context: AuthContext,
    response: Response,
) -> SystemStats:
    """Return aggregated statistics to an administrator."""
    engine, _ = context

    try:
        stats = get_system_stats(engine)

    except (
        OperationalError,
        InterfaceError,
        SQLAlchemyTimeoutError,
    ) as exc:
        logger.error(
            "Statistics database unavailable error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail="Statistics database is unavailable",
        ) from None

    except SQLAlchemyError as exc:
        logger.error(
            "Statistics database query failed error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Statistics operation failed",
        ) from None

    response.headers["Cache-Control"] = "no-store"

    return stats
