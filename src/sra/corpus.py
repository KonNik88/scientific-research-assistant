"""Load and validate prepared source paragraphs."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class SourceSpan(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
    )

    source_file: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_offset <= self.start_offset:
            raise ValueError("Invalid source span offsets")
        return self


class SourceParagraph(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
    )

    source_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    main_tex: str = Field(min_length=1)
    section_index: int = Field(ge=0)
    section_title_latex: str
    assembled_start: int = Field(ge=0)
    assembled_end: int = Field(gt=0)
    source_spans: tuple[SourceSpan, ...] = Field(min_length=1)
    raw_latex: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_coordinates(self) -> Self:
        if not self.raw_latex.strip():
            raise ValueError("Blank paragraph")

        length = len(self.raw_latex)

        if self.assembled_end - self.assembled_start != length:
            raise ValueError("Assembled offsets do not match paragraph length")

        span_length = sum(
            span.end_offset - span.start_offset for span in self.source_spans
        )

        if span_length != length:
            raise ValueError("Source spans do not match paragraph length")

        return self


def verify_sha256(path: Path, expected: str) -> None:
    """Verify a file against its trusted SHA-256 digest."""
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()

    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def load_corpus(
    paths: Sequence[Path],
) -> tuple[SourceParagraph, ...]:
    paragraphs: list[SourceParagraph] = []
    seen: set[str] = set()

    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue

                try:
                    paragraph = SourceParagraph.model_validate_json(line)
                except ValidationError as exc:
                    raise ValueError(
                        f"Invalid paragraph at {path}:{line_number}"
                    ) from exc

                if paragraph.source_id in seen:
                    raise ValueError(
                        f"Duplicate source_id at {path}:{line_number}: "
                        f"{paragraph.source_id}"
                    )

                seen.add(paragraph.source_id)
                paragraphs.append(paragraph)

    if not paragraphs:
        raise ValueError("Empty corpus")

    return tuple(paragraphs)
