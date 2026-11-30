import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from research.spikes import dense_baseline, dense_large_diagnostic
from research.spikes.bm25_baseline import QA_FILE, SOURCE_FILES, load_jsonl


@pytest.mark.parametrize(
    ("source_files", "expected_count"),
    [
        ((), 482),
        (
            (
                "source_paragraphs.jsonl",
                "source_paragraphs_research08_5b.jsonl",
                "source_paragraphs_depth1_batch01_v1.jsonl",
                "source_paragraphs_depth1_batch02_v1.jsonl",
            ),
            1403,
        ),
    ],
)
def test_source_file_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source_files: tuple[str, ...],
    expected_count: int,
) -> None:
    loaded: list[tuple[str, int]] = []
    original_load = load_jsonl

    def tracked_load(path: Path) -> list[dict[str, Any]]:
        records = original_load(path)
        loaded.append((path.name, len(records)))
        return records

    def stop_before_model(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Model loading disabled in test")

    monkeypatch.setattr(dense_baseline, "load_jsonl", tracked_load)
    monkeypatch.setattr(
        dense_baseline,
        "SentenceTransformer",
        stop_before_model,
    )

    argv = [
        "dense_baseline",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "results.jsonl"),
        "--embeddings-output",
        str(tmp_path / "embeddings.npz"),
    ]

    for filename in source_files:
        argv.extend(["--source-file", filename])

    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(RuntimeError, match="Model loading disabled"):
        dense_baseline.main()

    expected_files = [
        *(source_files or SOURCE_FILES),
        QA_FILE,
    ]

    assert [name for name, _ in loaded] == expected_files
    assert sum(count for _, count in loaded[:-1]) == expected_count
    assert loaded[-1][1] == 35


def test_historical_diagnostic_checks_only_used_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[str] = []

    def tracked_hash(path: Path) -> str:
        checked.append(path.name)
        return dense_baseline.EXPECTED_SHA256[path.name]

    def stop_before_loading(path: Path) -> list[dict[str, Any]]:
        raise RuntimeError("Data loading disabled in test")

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        dense_large_diagnostic,
        "sha256_file",
        tracked_hash,
    )
    monkeypatch.setattr(
        dense_large_diagnostic,
        "load_jsonl",
        stop_before_loading,
    )

    with pytest.raises(RuntimeError, match="Data loading disabled"):
        dense_large_diagnostic.main()

    assert checked == [*SOURCE_FILES, QA_FILE]
