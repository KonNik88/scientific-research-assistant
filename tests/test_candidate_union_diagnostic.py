import sys
from pathlib import Path

import pytest

from research.spikes import candidate_union_diagnostic as diagnostic


def test_ordered_union_preserves_first_occurrence() -> None:
    orders = {"bm25": ["b", "a", "c"], "large": ["a", "d", "e"]}

    assert diagnostic.ordered_union(orders, ("bm25", "large"), 2) == [
        "b",
        "a",
        "d",
    ]


@pytest.mark.parametrize(
    ("expanded", "include_qwen"),
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_main_reproduces_saved_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    expanded: bool,
    include_qwen: bool,
) -> None:
    output = tmp_path / "candidates.jsonl"
    argv = ["candidate_union_diagnostic", "--output", str(output)]
    filename = "candidate_union_v1.jsonl"

    if expanded:
        for source_file in (
            "source_paragraphs.jsonl",
            "source_paragraphs_research08_5b.jsonl",
            "source_paragraphs_depth1_batch01_v1.jsonl",
            "source_paragraphs_depth1_batch02_v1.jsonl",
        ):
            argv.extend(["--source-file", source_file])
        argv.extend(
            [
                "--bm25-file",
                "bm25_preprocessing_corpus22_v1.jsonl",
                "--small-file",
                "dense_corpus22_small_v1.jsonl",
                "--large-file",
                "dense_corpus22_large_v1.jsonl",
            ]
        )

        if include_qwen:
            argv.extend(
                [
                    "--qwen-file",
                    "dense_corpus22_qwen_v1.jsonl",
                ]
            )
            filename = "candidate_union_corpus22_qwen_v1.jsonl"
        else:
            argv.append("--include-top20")
            filename = "candidate_union_corpus22_v1.jsonl"

    monkeypatch.setattr(sys, "argv", argv)
    diagnostic.main()

    assert output.read_bytes() == (diagnostic.RETRIEVAL_DIR / filename).read_bytes()
