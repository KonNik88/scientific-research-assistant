import json
from pathlib import Path

import pytest

from sra.corpus import load_corpus
from sra.retrieval import BM25Retriever

DATA_DIR = Path(__file__).resolve().parents[1] / "research" / "data"

SOURCE_FILES = (
    "source_paragraphs.jsonl",
    "source_paragraphs_research08_5b.jsonl",
    "source_paragraphs_depth1_batch01_v1.jsonl",
    "source_paragraphs_depth1_batch02_v1.jsonl",
)


def test_runtime_matches_stop_stem_baseline() -> None:
    qa_dir = DATA_DIR / "qa_pilot"

    corpus = load_corpus([qa_dir / filename for filename in SOURCE_FILES])

    retriever = BM25Retriever(corpus)

    qa_path = qa_dir / "qa_combined_candidates_v2.jsonl"
    baseline_path = DATA_DIR / "retrieval" / "bm25_preprocessing_corpus22_v1.jsonl"

    queries = [
        json.loads(line)
        for line in qa_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    expected = {
        record["qa_id"]: record
        for line in baseline_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
    }

    assert len(corpus) == 1403
    assert len(queries) == len(expected) == 35
    assert {qa["qa_id"] for qa in queries} == set(expected)

    for qa in queries:
        reference = expected[qa["qa_id"]]

        assert reference["known_evidence_source_id"] == qa["source_id"]

        results = retriever.search(
            qa["question"],
            top_k=len(corpus),
        )

        known = next(
            result
            for result in results
            if result.paragraph.source_id == qa["source_id"]
        )

        stop_stem = reference["results"]["stop_stem"]

        assert known.rank == stop_stem["rank"], qa["qa_id"]
        assert known.score == pytest.approx(
            stop_stem["score"],
            rel=1e-12,
            abs=1e-10,
        ), qa["qa_id"]
