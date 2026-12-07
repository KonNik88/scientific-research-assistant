"""Database configuration and SQLAlchemy engine creation."""

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import ArgumentError


def get_database_url(database_url: str | None = None) -> URL:
    """Resolve and validate the PostgreSQL connection URL."""
    value = (
        database_url if database_url is not None else os.environ.get("SRA_DATABASE_URL")
    )

    if value is None or not value.strip():
        raise ValueError("SRA_DATABASE_URL is not configured")

    try:
        url = make_url(value)
    except (ArgumentError, ValueError):
        raise ValueError("Invalid SRA_DATABASE_URL") from None

    if url.drivername != "postgresql+psycopg":
        raise ValueError("SRA_DATABASE_URL must use the postgresql+psycopg driver")

    return url


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a synchronous PostgreSQL engine."""
    return create_engine(
        get_database_url(database_url),
        pool_pre_ping=True,
    )
