"""Lexical preprocessing and deterministic ranking."""

from __future__ import annotations

import re
from collections.abc import Sequence

import snowballstemmer  # type: ignore[import-untyped]

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")

STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "with",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "that",
        "this",
        "these",
        "those",
    }
)

STEMMER = snowballstemmer.stemmer("english")
MODES = ("baseline", "stop", "stem", "stop_stem")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def preprocess(text: str, mode: str) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    tokens = tokenize(text)

    if mode in ("stop", "stop_stem"):
        tokens = [token for token in tokens if token not in STOP_WORDS]

    if mode in ("stem", "stop_stem"):
        tokens = [
            STEMMER.stemWord(token) if token.isalpha() else token for token in tokens
        ]

    return tokens


def ranked_indices(
    scores: Sequence[float],
    source_ids: Sequence[str],
) -> list[int]:
    return sorted(
        range(len(source_ids)),
        key=lambda index: (-float(scores[index]), source_ids[index]),
    )
