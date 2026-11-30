"""Trusted artifact identities for the frozen 22-paper research corpus."""

from pathlib import Path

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


def load_frozen_dense_corpus(data_dir: Path) -> DenseCorpus:
    return load_dense_corpus(
        source_files=[
            (data_dir / "qa_pilot" / name, sha256) for name, sha256 in SOURCE_FILES
        ],
        embeddings_path=data_dir / "retrieval" / EMBEDDINGS_FILE,
        embeddings_sha256=EMBEDDINGS_SHA256,
    )
