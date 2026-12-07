"""Relational representation of versioned scientific corpora."""

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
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
