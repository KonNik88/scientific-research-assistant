from pathlib import Path

import pytest

from sra.db.import_corpus import (
    _paper_metadata,
    _paragraph_record,
)
from sra.frozen_corpus import (
    frozen_corpus_id,
    load_frozen_corpus,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "research" / "data"


def test_collect_paper_metadata() -> None:
    corpus = load_frozen_corpus(DATA_DIR)

    papers = _paper_metadata(corpus)

    assert len(papers) == 22

    for paragraph in corpus:
        assert papers[paragraph.paper_id] == (
            paragraph.source_sha256,
            paragraph.main_tex,
        )


@pytest.mark.parametrize(
    "field",
    ["source_sha256", "main_tex"],
)
def test_conflicting_paper_metadata_is_rejected(
    field: str,
) -> None:
    paragraph = load_frozen_corpus(DATA_DIR)[0]

    changed = paragraph.model_copy(
        update={field: ("f" * 64 if field == "source_sha256" else "different.tex")}
    )

    with pytest.raises(
        ValueError,
        match="Conflicting paper metadata",
    ):
        _paper_metadata([paragraph, changed])


def test_paragraph_record_preserves_provenance() -> None:
    paragraph = load_frozen_corpus(DATA_DIR)[0]

    record = _paragraph_record(
        frozen_corpus_id(),
        0,
        paragraph,
    )

    assert record["corpus_id"] == frozen_corpus_id()
    assert record["ordinal"] == 0

    assert record["source_id"] == paragraph.source_id
    assert record["paper_id"] == paragraph.paper_id
    assert record["raw_latex"] == paragraph.raw_latex
    assert record["assembled_start"] == paragraph.assembled_start
    assert record["assembled_end"] == paragraph.assembled_end

    assert record["source_spans"] == [
        span.model_dump(mode="json") for span in paragraph.source_spans
    ]

    assert "source_sha256" not in record
    assert "main_tex" not in record
