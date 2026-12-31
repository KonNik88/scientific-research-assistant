import math
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from sentence_transformers import CrossEncoder

from research.spikes import cross_encoder_rerank_diagnostic as diagnostic
from research.spikes.bm25_baseline import load_jsonl
from sra.reranking import BATCH_SIZE, MAX_LENGTH


def test_rank_by_score_uses_source_id_to_break_ties() -> None:
    scores = {"a": 0.5, "b": 0.5, "c": 1.0}

    assert diagnostic.rank_by_score(["b", "a", "c"], scores) == ["c", "a", "b"]


def test_rank_or_none() -> None:
    assert diagnostic.rank_or_none(["a", "b"], "b") == 2
    assert diagnostic.rank_or_none(["a", "b"], "c") is None


def test_qwen_pair_lengths_counts_nonpadding_tokens() -> None:
    model = Mock()
    model.preprocess.side_effect = [
        {"attention_mask": torch.tensor([[0] * 510 + [1] * 90, [1] * 600])},
        {"attention_mask": torch.tensor([[0] * 422 + [1] * 90, [1] * 512])},
    ]

    pairs = [("q1", "d1"), ("q2", "d2")]

    assert diagnostic.qwen_pair_lengths(cast(CrossEncoder, model), pairs) == [90, 600]

    assert model.preprocess.call_count == 2


def test_qwen_pair_lengths_rejects_invalid_limit() -> None:
    model = Mock()
    model.preprocess.side_effect = [
        {"attention_mask": torch.ones(1, 600, dtype=torch.long)},
        {"attention_mask": torch.ones(1, 600, dtype=torch.long)},
    ]

    with pytest.raises(
        ValueError,
        match="Unexpected Qwen preprocessing lengths",
    ):
        diagnostic.qwen_pair_lengths(
            cast(CrossEncoder, model),
            [("q", "d")],
        )


@pytest.mark.parametrize(
    ("result_file", "expected_pairs", "expected_truncated"),
    [
        ("cross_encoder_corpus22_v1.jsonl", 1275, 12),
        ("cross_encoder_corpus22_bge_comparison_v1.jsonl", 646, 5),
        ("cross_encoder_corpus22_qwen_comparison_v1.jsonl", 646, 6),
    ],
)
def test_saved_rankings_match_candidate_pools_and_scores(
    result_file: str,
    expected_pairs: int,
    expected_truncated: int,
) -> None:
    root = diagnostic.RETRIEVAL_DIR

    is_comparison = result_file != "cross_encoder_corpus22_v1.jsonl"
    is_qwen = result_file == "cross_encoder_corpus22_qwen_comparison_v1.jsonl"

    if is_comparison:
        candidate_file = diagnostic.MODEL_COMPARISON_CANDIDATE_FILE
        arms = diagnostic.MODEL_COMPARISON_ARMS
    else:
        candidate_file = "candidate_union_corpus22_v1.jsonl"
        arms = diagnostic.EXPANDED_ARMS

    candidates = load_jsonl(root / candidate_file)
    results = load_jsonl(root / result_file)
    candidates_by_qa = {row["qa_id"]: row for row in candidates}
    results_by_qa = {row["qa_id"]: row for row in results}

    assert len(candidates) == len(candidates_by_qa) == 35
    assert len(results) == len(results_by_qa) == 35
    assert candidates_by_qa.keys() == results_by_qa.keys()

    total_pairs = 0
    total_truncated = 0
    for qa_id, row in results_by_qa.items():
        candidate = candidates_by_qa[qa_id]
        evidence = row["known_evidence_source_id"]
        assert evidence == candidate["known_evidence_source_id"]
        pools = candidate["candidate_source_ids_by_k"]
        scores = {item["source_id"]: item["score"] for item in row["candidate_scores"]}
        assert len(scores) == len(row["candidate_scores"])
        assert all(math.isfinite(score) for score in scores.values())
        expected_scored_ids = {
            source_id
            for method, depth, rerank in arms.values()
            if rerank
            for source_id in pools[method][str(depth)]
        }

        assert set(scores) == expected_scored_ids
        total_pairs += len(scores)

        truncated = row["truncated_source_ids"]
        assert len(truncated) == len(set(truncated))
        assert set(truncated) <= set(scores)
        assert evidence not in truncated
        total_truncated += len(truncated)

        assert set(row["arms"]) == set(arms)
        for name, (method, depth, rerank) in arms.items():
            ids = pools[method][str(depth)]
            assert len(ids) == len(set(ids))
            expected = (
                sorted(ids, key=lambda sid: (-scores[sid], sid)) if rerank else ids
            )
            arm = row["arms"][name]
            assert arm["ranked_source_ids"] == expected
            assert arm["known_evidence_rank"] == (
                expected.index(evidence) + 1 if evidence in expected else None
            )

        if is_qwen:
            assert row["model_name"] == diagnostic.QWEN_MODEL_NAME
            assert row["model_revision"] == diagnostic.QWEN_MODEL_REVISION
            assert row["query_instruction"] == diagnostic.QWEN_QUERY_PROMPT
            assert row["max_pair_length"] == MAX_LENGTH
            assert row["batch_size"] == BATCH_SIZE
            assert row["parameter_dtype"] == "float32"
            assert row["score_type"] == "yes_minus_no_logit"

        if is_comparison:
            assert row["candidate_file"] == candidate_file
            assert (
                row["candidate_sha256"] == diagnostic.CANDIDATE_HASHES[candidate_file]
            )
        else:
            for method in ("bm25", "bm25_small", "bm25_large"):
                narrow = row["arms"][f"{method}_10_reranked"]["ranked_source_ids"]
                wide = row["arms"][f"{method}_20_reranked"]["ranked_source_ids"]
                narrow_set = set(narrow)
                assert narrow_set <= set(wide)
                assert [sid for sid in wide if sid in narrow_set] == narrow

    assert total_pairs == expected_pairs
    assert total_truncated == expected_truncated
