import pytest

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
