"""Relational representation of versioned scientific corpora."""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for persistence models."""


class CorpusSnapshot(Base):
    """Immutable identity of an ordered source corpus."""

    __tablename__ = "corpus_snapshots"

    __table_args__ = (
        CheckConstraint(
            "id ~ '^[0-9a-f]{64}$'",
            name="ck_corpus_snapshots_id_sha256",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    source_files: Mapped[list[dict[str, str]]] = mapped_column(
        JSONB,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class Paper(Base):
    """Versioned scientific publication within a corpus snapshot."""

    __tablename__ = "papers"

    __table_args__ = (
        CheckConstraint(
            "source_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_papers_source_sha256",
        ),
    )

    corpus_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_snapshots.id"),
        primary_key=True,
    )

    paper_id: Mapped[str] = mapped_column(
        Text,
        primary_key=True,
    )

    source_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    main_tex: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )


class Paragraph(Base):
    """Source paragraph with preserved scientific provenance."""

    __tablename__ = "paragraphs"

    __table_args__ = (
        ForeignKeyConstraint(
            ["corpus_id", "paper_id"],
            ["papers.corpus_id", "papers.paper_id"],
            name="fk_paragraphs_papers",
        ),
        UniqueConstraint(
            "corpus_id",
            "ordinal",
            name="uq_paragraphs_corpus_ordinal",
        ),
        CheckConstraint(
            "ordinal >= 0",
            name="ck_paragraphs_ordinal",
        ),
        CheckConstraint(
            "section_index >= 0",
            name="ck_paragraphs_section_index",
        ),
        CheckConstraint(
            "assembled_start >= 0 AND assembled_end > assembled_start",
            name="ck_paragraphs_assembled_offsets",
        ),
        CheckConstraint(
            "char_length(raw_latex) = assembled_end - assembled_start",
            name="ck_paragraphs_text_length",
        ),
        Index(
            "ix_paragraphs_corpus_paper",
            "corpus_id",
            "paper_id",
        ),
    )

    corpus_id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    source_id: Mapped[str] = mapped_column(
        Text,
        primary_key=True,
    )

    paper_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    ordinal: Mapped[int] = mapped_column(nullable=False)

    section_index: Mapped[int] = mapped_column(nullable=False)

    section_title_latex: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    assembled_start: Mapped[int] = mapped_column(nullable=False)

    assembled_end: Mapped[int] = mapped_column(nullable=False)

    source_spans: Mapped[list[dict[str, str | int]]] = mapped_column(
        JSONB,
        nullable=False,
    )

    raw_latex: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )


class User(Base):
    """Registered user of the research assistant."""

    __tablename__ = "users"

    __table_args__ = (
        CheckConstraint(
            "username ~ '^[a-z][a-z0-9_]{2,63}$'",
            name="ck_users_username_format",
        ),
        CheckConstraint(
            "role IN ('user', 'admin')",
            name="ck_users_role",
        ),
        UniqueConstraint(
            "username",
            name="uq_users_username",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid4,
    )

    username: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    password_hash: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        server_default=text("'user'"),
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("true"),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )


class SearchRequest(Base):
    """Persisted scientific retrieval request."""

    __tablename__ = "search_requests"

    __table_args__ = (
        UniqueConstraint(
            "id",
            "corpus_id",
            name="uq_search_requests_id_corpus",
        ),
        CheckConstraint(
            "char_length(question) BETWEEN 1 AND 4096",
            name="ck_search_requests_question_length",
        ),
        CheckConstraint(
            "top_k BETWEEN 1 AND 10",
            name="ck_search_requests_top_k",
        ),
        CheckConstraint(
            "inference_ms >= 0 AND inference_ms < 'Infinity'",
            name="ck_search_requests_inference_ms",
        ),
        Index(
            "ix_search_requests_created_at",
            "created_at",
        ),
        Index(
            "ix_search_requests_user_created_at_id",
            "user_id",
            "created_at",
            "id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid4,
    )

    user_id: Mapped[UUID | None] = mapped_column(
        Uuid,
        ForeignKey(
            "users.id",
            name="fk_search_requests_user_id",
            ondelete="RESTRICT",
        ),
        nullable=True,
    )

    corpus_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_snapshots.id"),
        nullable=False,
    )

    question: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    top_k: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    pipeline_metadata: Mapped[dict[str, object]] = mapped_column(
        JSONB,
        nullable=False,
    )

    inference_ms: Mapped[float] = mapped_column(
        Float(53),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class SearchResult(Base):
    """Ranked scientific paragraph returned by a retrieval request."""

    __tablename__ = "search_results"

    __table_args__ = (
        ForeignKeyConstraint(
            ["request_id", "corpus_id"],
            ["search_requests.id", "search_requests.corpus_id"],
            name="fk_search_results_requests",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["corpus_id", "source_id"],
            ["paragraphs.corpus_id", "paragraphs.source_id"],
            name="fk_search_results_paragraphs",
        ),
        UniqueConstraint(
            "request_id",
            "source_id",
            name="uq_search_results_request_source",
        ),
        CheckConstraint(
            "rank >= 1",
            name="ck_search_results_rank",
        ),
        CheckConstraint(
            "score > '-Infinity' AND score < 'Infinity'",
            name="ck_search_results_score",
        ),
        Index(
            "ix_search_results_corpus_source",
            "corpus_id",
            "source_id",
        ),
    )

    request_id: Mapped[UUID] = mapped_column(
        Uuid,
        primary_key=True,
    )

    rank: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    corpus_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    source_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    score: Mapped[float] = mapped_column(
        Float(53),
        nullable=False,
    )
