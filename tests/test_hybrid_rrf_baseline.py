import sys
from pathlib import Path

import pytest

from research.spikes import hybrid_rrf_baseline
from research.spikes.hybrid_rrf_baseline import rrf_ranked_ids


def test_rrf_identical_rankings() -> None:
    ranking = ["doc_a", "doc_b", "doc_c"]

    fused, scores = rrf_ranked_ids(ranking, ranking, k=60)

    assert fused == ranking
    assert scores["doc_a"] == pytest.approx(2 / 61)
    assert scores["doc_b"] == pytest.approx(2 / 62)
    assert scores["doc_c"] == pytest.approx(2 / 63)


def test_rrf_combines_rankings() -> None:
    lexical = ["doc_a", "doc_b", "doc_c"]
    dense = ["doc_c", "doc_b", "doc_a"]

    fused, scores = rrf_ranked_ids(lexical, dense, k=60)

    assert scores["doc_a"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["doc_c"] == pytest.approx(scores["doc_a"])
    assert scores["doc_b"] == pytest.approx(2 / 62)

    assert fused == ["doc_a", "doc_c", "doc_b"]


@pytest.mark.parametrize(
    ("lexical", "dense", "k"),
    [
        (["a", "b"], ["a"], 60),
        (["a", "b"], ["a", "c"], 60),
        (["a", "a"], ["a", "b"], 60),
        (["a"], ["a"], 0),
        (["a"], ["a"], -1),
    ],
)
def test_rrf_rejects_invalid_rankings(
    lexical: list[str],
    dense: list[str],
    k: int,
) -> None:
    with pytest.raises(ValueError):
        rrf_ranked_ids(lexical, dense, k=k)


@pytest.mark.parametrize("model", ["historical", "small", "large"])
def test_main_reproduces_saved_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: str,
) -> None:
    output = tmp_path / "results.jsonl"
    argv = ["hybrid_rrf_baseline", "--output", str(output)]

    if model == "historical":
        filename = "hybrid_rrf_v1.jsonl"
    else:
        source_files = (
            "source_paragraphs.jsonl",
            "source_paragraphs_research08_5b.jsonl",
            "source_paragraphs_depth1_batch01_v1.jsonl",
            "source_paragraphs_depth1_batch02_v1.jsonl",
        )

        for filename in source_files:
            argv.extend(["--source-file", filename])

        argv.extend(
            [
                "--bm25-file",
                "bm25_preprocessing_corpus22_v1.jsonl",
                "--dense-file",
                f"dense_corpus22_{model}_v1.jsonl",
            ]
        )

        filename = f"hybrid_rrf_corpus22_{model}_v1.jsonl"

    monkeypatch.setattr(sys, "argv", argv)

    hybrid_rrf_baseline.main()

    expected = hybrid_rrf_baseline.RETRIEVAL_DIR / filename

    assert output.read_bytes() == expected.read_bytes()
