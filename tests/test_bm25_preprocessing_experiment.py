import json
import sys
from pathlib import Path

import pytest

from research.spikes import bm25_preprocessing_experiment as experiment
from research.spikes.bm25_baseline import QA_FILE, SOURCE_FILES
from research.spikes.bm25_preprocessing_experiment import preprocess


def test_baseline_preserves_original_tokenization() -> None:
    text = "The proposed sequences"

    assert preprocess(text, "baseline") == [
        "the",
        "proposed",
        "sequences",
    ]


def test_stop_words_preserve_scientific_terms() -> None:
    text = "the input and output must have the same length"

    assert preprocess(text, "stop") == [
        "input",
        "output",
        "must",
        "have",
        "same",
        "length",
    ]

    assert preprocess("not never without", "stop") == [
        "not",
        "never",
        "without",
    ]


def test_combined_preprocessing_and_identifiers() -> None:
    text = "Proposed sequences and sigma_i"

    assert preprocess(text, "stop_stem") == [
        "propos",
        "sequenc",
        "sigma_i",
    ]

    assert preprocess("the and", "stop_stem") == []


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown preprocessing mode"):
        preprocess("example", "unknown")


@pytest.mark.parametrize("explicit_sources", [False, True])
def test_main_input_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    explicit_sources: bool,
) -> None:
    data_dir = tmp_path / "qa_pilot"
    data_dir.mkdir()

    retrieval_dir = tmp_path / "retrieval"
    retrieval_dir.mkdir()

    monkeypatch.setattr(experiment, "DATA_DIR", data_dir)

    filenames = (
        ("custom_a.jsonl", "custom_b.jsonl") if explicit_sources else SOURCE_FILES
    )

    documents = [
        {"source_id": "doc_1", "raw_latex": "quasar astronomy"},
        {"source_id": "doc_2", "raw_latex": "neural network"},
        {"source_id": "doc_3", "raw_latex": "machine translation"},
        {"source_id": "doc_4", "raw_latex": "language model"},
    ]

    for index, filename in enumerate(filenames):
        records = documents[index * 2 : index * 2 + 2]
        (data_dir / filename).write_text(
            "".join(json.dumps(row) + "\n" for row in records),
            encoding="utf-8",
        )

    qa = {
        "qa_id": "qa_1",
        "source_id": "doc_1",
        "question": "quasar",
    }
    (data_dir / QA_FILE).write_text(
        json.dumps(qa) + "\n",
        encoding="utf-8",
    )

    baseline_file = retrieval_dir / (
        "custom_baseline.jsonl" if explicit_sources else "bm25_baseline_v1.jsonl"
    )
    baseline_file.write_text(
        json.dumps(
            {
                "qa_id": "qa_1",
                "known_evidence_rank": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    output = tmp_path / "results.jsonl"
    argv = ["experiment", "--output", str(output)]

    if explicit_sources:
        for filename in filenames:
            argv.extend(["--source-file", filename])

        argv.extend(["--baseline-file", str(baseline_file)])

    monkeypatch.setattr(sys, "argv", argv)

    experiment.main()

    result = json.loads(output.read_text(encoding="utf-8"))

    assert result["qa_id"] == "qa_1"
    assert result["known_evidence_source_id"] == "doc_1"
    assert set(result["results"]) == set(experiment.MODES)
    assert all(item["rank"] == 1 for item in result["results"].values())
