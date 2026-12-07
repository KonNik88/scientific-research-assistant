"""Trusted artifact identities for the frozen 22-paper research corpus."""

import hashlib
import json
from pathlib import Path

from sra.corpus import SourceParagraph, load_corpus, verify_sha256
from sra.dense import DenseCorpus, load_dense_corpus

SOURCE_FILES = (
    (
        "source_paragraphs.jsonl",
        "99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963",
    ),
    (
        "source_paragraphs_research08_5b.jsonl",
        "961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445",
    ),
    (
        "source_paragraphs_depth1_batch01_v1.jsonl",
        "bd128e341836956db0e545f3f0de95ff48adf2432474e701131d0e133fd8d757",
    ),
    (
        "source_paragraphs_depth1_batch02_v1.jsonl",
        "bac53ed3c6ed823c33b32b4851fd97b398754adce8fac1b2f5e166a7fe7a02d6",
    ),
)

EMBEDDINGS_FILE = "dense_corpus22_large_embeddings_v1.npz"

EMBEDDINGS_SHA256 = "4483929f6597f97969becb2f000048efac42e58a87ad162f62cfd1b64f1e2c3d"


def frozen_source_manifest() -> list[dict[str, str]]:
    """Return the ordered source artifact manifest."""
    return [
        {
            "path": f"qa_pilot/{name}",
            "sha256": sha256,
        }
        for name, sha256 in SOURCE_FILES
    ]


def frozen_corpus_id() -> str:
    """Return the deterministic identity of the frozen source corpus."""
    payload = json.dumps(
        frozen_source_manifest(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def _source_paths(data_dir: Path) -> list[tuple[Path, str]]:
    return [
        (data_dir / artifact["path"], artifact["sha256"])
        for artifact in frozen_source_manifest()
    ]


def load_frozen_corpus(
    data_dir: Path,
) -> tuple[SourceParagraph, ...]:
    """Load verified source paragraphs without loading embeddings."""
    sources = _source_paths(data_dir)

    for path, expected_sha256 in sources:
        verify_sha256(path, expected_sha256)

    return load_corpus([path for path, _ in sources])


def load_frozen_dense_corpus(data_dir: Path) -> DenseCorpus:
    return load_dense_corpus(
        source_files=_source_paths(data_dir),
        embeddings_path=data_dir / "retrieval" / EMBEDDINGS_FILE,
        embeddings_sha256=EMBEDDINGS_SHA256,
    )
