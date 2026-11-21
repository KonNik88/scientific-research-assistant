import json
import sys
from pathlib import Path

import pytest

from research.spikes import bm25_baseline
from research.spikes.bm25_baseline import (
    ranked_indices,
    reciprocal_rank_at_k,
    tokenize,
)


def test_tokenize_latex() -> None:
    text = r"\textit{RNN Encoder--Decoder} and $\sigma_i$"

    assert tokenize(text) == [
        "textit",
        "rnn",
        "encoder",
        "decoder",
        "and",
        "sigma_i",
    ]


def test_ranking_breaks_ties_by_source_id() -> None:
    scores = [2.0, 2.0, 0.0]
    source_ids = ["paper_b", "paper_a", "paper_c"]

    assert ranked_indices(scores, source_ids) == [1, 0, 2]


def test_reciprocal_rank_at_10() -> None:
    assert reciprocal_rank_at_k(1, 10) == 1.0
    assert reciprocal_rank_at_k(2, 10) == 0.5
    assert reciprocal_rank_at_k(10, 10) == 0.1
    assert reciprocal_rank_at_k(11, 10) == 0.0
    assert reciprocal_rank_at_k(0, 10) == 0.0


def test_main_source_file_selection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    filenames = [
        "source_paragraphs.jsonl",
        "source_paragraphs_research08_5b.jsonl",
        "source_paragraphs_depth1_batch01_v1.jsonl",
    ]

    for index, filename in enumerate(filenames):
        record = {
            "source_id": f"paper_{index}:paragraph:0-10",
            "paper_id": f"paper_{index}",
            "source_sha256": "a" * 64,
            "raw_latex": f"neural network example {index}",
        }
        (tmp_path / filename).write_text(
            json.dumps(record) + "\n",
            encoding="utf-8",
        )

    qa = {
        "qa_id": "qa_1",
        "source_id": "paper_0:paragraph:0-10",
        "question": "neural network",
        "verification_status": "pending",
    }
    (tmp_path / bm25_baseline.QA_FILE).write_text(
        json.dumps(qa) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(bm25_baseline, "DATA_DIR", tmp_path)

    # Default CLI: original two source files.
    monkeypatch.setattr(sys, "argv", ["bm25_baseline"])
    bm25_baseline.main()

    assert "Corpus: 2 | Queries: 1" in capsys.readouterr().out

    # Explicit CLI: all three selected source files.
    output = tmp_path / "scaled_results.jsonl"
    argv = ["bm25_baseline"]

    for filename in filenames:
        argv.extend(["--source-file", filename])

    argv.extend(["--output", str(output)])
    monkeypatch.setattr(sys, "argv", argv)

    bm25_baseline.main()

    assert "Corpus: 3 | Queries: 1" in capsys.readouterr().out

    result = json.loads(output.read_text(encoding="utf-8").strip())

    assert result["known_evidence_source_id"] == qa["source_id"]
    assert len(result["top_10"]) == 3
