from pathlib import Path

import pytest

from sra.frozen_corpus import (
    frozen_corpus_id,
    frozen_source_manifest,
    load_frozen_corpus,
    load_frozen_dense_corpus,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "research" / "data"

EXPECTED_CORPUS_ID = "8a3e4201351db68ea3431b86ada32e2fe4a410aab72db9ddb26706aa273a85e1"


def test_frozen_corpus_identity() -> None:
    manifest = frozen_source_manifest()

    assert len(manifest) == 4

    assert manifest[0]["path"] == ("qa_pilot/source_paragraphs.jsonl")

    assert frozen_corpus_id() == EXPECTED_CORPUS_ID


def test_frozen_corpus_matches_dense_corpus() -> None:
    corpus = load_frozen_corpus(DATA_DIR)
    dense = load_frozen_dense_corpus(DATA_DIR)

    assert len(corpus) == 1403

    assert len({paragraph.paper_id for paragraph in corpus}) == 22

    assert len({paragraph.source_id for paragraph in corpus}) == 1403

    assert corpus == dense.corpus


def test_changed_frozen_source_is_rejected(
    tmp_path: Path,
) -> None:
    artifact = frozen_source_manifest()[0]

    original = DATA_DIR / artifact["path"]
    modified = tmp_path / artifact["path"]

    modified.parent.mkdir(parents=True)

    modified.write_bytes(original.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_frozen_corpus(tmp_path)
