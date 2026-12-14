"""Read-only access to versioned scientific corpus data."""

from pydantic import BaseModel
from sqlalchemy import and_, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sra.corpus import SourceParagraph, SourceSpan
from sra.db.models import Paper, Paragraph


class PaperSummary(BaseModel):
    corpus_id: str
    paper_id: str
    source_sha256: str
    main_tex: str
    paragraph_count: int


class ParagraphReference(BaseModel):
    source_id: str
    ordinal: int
    section_index: int
    section_title_latex: str


class PaperDetail(PaperSummary):
    paragraphs: list[ParagraphReference]


def list_papers(
    engine: Engine,
    corpus_id: str,
    *,
    limit: int = 50,
    offset: int = 0,
) -> list[PaperSummary]:
    """Return a paginated list of papers from a corpus snapshot."""

    statement = (
        select(
            Paper,
            func.count(Paragraph.source_id),
        )
        .outerjoin(
            Paragraph,
            and_(
                Paragraph.corpus_id == Paper.corpus_id,
                Paragraph.paper_id == Paper.paper_id,
            ),
        )
        .where(Paper.corpus_id == corpus_id)
        .group_by(
            Paper.corpus_id,
            Paper.paper_id,
            Paper.source_sha256,
            Paper.main_tex,
        )
        .order_by(Paper.paper_id)
        .limit(limit)
        .offset(offset)
    )

    with Session(engine) as session:
        rows = session.execute(statement).all()

        return [
            PaperSummary(
                corpus_id=paper.corpus_id,
                paper_id=paper.paper_id,
                source_sha256=paper.source_sha256,
                main_tex=paper.main_tex,
                paragraph_count=int(paragraph_count),
            )
            for paper, paragraph_count in rows
        ]


def get_paper(
    engine: Engine,
    corpus_id: str,
    paper_id: str,
) -> PaperDetail | None:
    """Return paper metadata and ordered paragraph references."""

    with Session(engine) as session:
        paper = session.get(
            Paper,
            (corpus_id, paper_id),
        )

        if paper is None:
            return None

        rows = session.execute(
            select(
                Paragraph.source_id,
                Paragraph.ordinal,
                Paragraph.section_index,
                Paragraph.section_title_latex,
            )
            .where(
                Paragraph.corpus_id == corpus_id,
                Paragraph.paper_id == paper_id,
            )
            .order_by(Paragraph.ordinal)
        ).all()

        paragraphs = [
            ParagraphReference(
                source_id=source_id,
                ordinal=ordinal,
                section_index=section_index,
                section_title_latex=section_title_latex,
            )
            for (
                source_id,
                ordinal,
                section_index,
                section_title_latex,
            ) in rows
        ]

        return PaperDetail(
            corpus_id=paper.corpus_id,
            paper_id=paper.paper_id,
            source_sha256=paper.source_sha256,
            main_tex=paper.main_tex,
            paragraph_count=len(paragraphs),
            paragraphs=paragraphs,
        )


def get_paragraph(
    engine: Engine,
    corpus_id: str,
    source_id: str,
) -> SourceParagraph | None:
    """Reconstruct the scientific paragraph with source provenance."""

    statement = (
        select(Paragraph, Paper)
        .select_from(Paragraph)
        .join(
            Paper,
            and_(
                Paragraph.corpus_id == Paper.corpus_id,
                Paragraph.paper_id == Paper.paper_id,
            ),
        )
        .where(
            Paragraph.corpus_id == corpus_id,
            Paragraph.source_id == source_id,
        )
    )

    with Session(engine) as session:
        row = session.execute(statement).one_or_none()

        if row is None:
            return None

        paragraph, paper = row

        return to_source_paragraph(paragraph, paper)


def to_source_paragraph(paragraph: Paragraph, paper: Paper) -> SourceParagraph:
    """Reconstruct original text and provenance from versioned corpus rows."""
    return SourceParagraph(
        source_id=paragraph.source_id,
        paper_id=paragraph.paper_id,
        source_sha256=paper.source_sha256,
        main_tex=paper.main_tex,
        section_index=paragraph.section_index,
        section_title_latex=paragraph.section_title_latex,
        assembled_start=paragraph.assembled_start,
        assembled_end=paragraph.assembled_end,
        source_spans=tuple(
            SourceSpan.model_validate(span) for span in paragraph.source_spans
        ),
        raw_latex=paragraph.raw_latex,
    )
