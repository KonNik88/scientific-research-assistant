import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from research.spikes import dense_baseline, dense_large_diagnostic
from research.spikes.bm25_baseline import DATA_DIR, QA_FILE, SOURCE_FILES, load_jsonl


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


@pytest.mark.parametrize("model_key", ["small", "large", "qwen"])
def test_model_specific_query_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_key: str,
) -> None:
    model_name, revision, dimension, batch_size, query_prefix = (
        dense_baseline.MODEL_SPECS[model_key]
    )

    model = Mock()
    model.prompts = {"query": dense_baseline.QWEN_QUERY_PREFIX}
    model.get_embedding_dimension.return_value = dimension

    def fake_tokenizer(
        texts: list[str],
        **kwargs: object,
    ) -> dict[str, list[list[int]]]:
        return {"input_ids": [[1] for _ in texts]}

    def fake_encode(
        texts: list[str],
        **kwargs: object,
    ) -> NDArray[np.float32]:
        embeddings = np.zeros(
            (len(texts), dimension),
            dtype=np.float32,
        )
        embeddings[:, 0] = 1.0
        return embeddings

    model.tokenizer.side_effect = fake_tokenizer
    model.encode.side_effect = fake_encode

    model_loader = Mock(return_value=model)

    monkeypatch.setattr(
        dense_baseline,
        "SentenceTransformer",
        model_loader,
    )

    output = tmp_path / "results.jsonl"
    embeddings_output = tmp_path / "embeddings.npz"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dense_baseline",
            "--model",
            model_key,
            "--device",
            "cpu",
            "--output",
            str(output),
            "--embeddings-output",
            str(embeddings_output),
        ],
    )

    dense_baseline.main()

    qa = load_jsonl(DATA_DIR / QA_FILE)
    raw_queries = [row["question"] for row in qa]

    assert model.encode.call_count == 2

    document_call, query_call = model.encode.call_args_list

    assert document_call.kwargs["prompt"] == ""
    assert query_call.kwargs["batch_size"] == batch_size

    if model_key == "qwen":
        model_loader.assert_called_once_with(
            model_name,
            revision=revision,
            device="cpu",
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float32},
        )

        assert query_call.args[0] == raw_queries
        assert query_call.kwargs["prompt_name"] == "query"
        assert query_call.kwargs["prompt"] is None

    else:
        model_loader.assert_called_once_with(
            model_name,
            revision=revision,
            device="cpu",
        )

        assert query_call.args[0] == [
            query_prefix + question for question in raw_queries
        ]
        assert query_call.kwargs["prompt_name"] is None
        assert query_call.kwargs["prompt"] == ""

    with np.load(embeddings_output, allow_pickle=False) as saved:
        assert saved["query_prefix"].item() == query_prefix
        assert saved["model_name"].item() == model_name
        assert saved["model_revision"].item() == revision
