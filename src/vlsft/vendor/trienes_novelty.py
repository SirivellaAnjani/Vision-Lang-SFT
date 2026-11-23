# Vendored from Trienes et al., "Guidance in Radiology Report Summarization" (INLG 2023).
# Source: https://github.com/jantrienes/inlg2023-radsum
#         guidedsum/evaluation.py @ 1432116a0db624492a19c6b253834ca9590ad704
#         (clean, novel_ngrams, novelty) and guidedsum/mimic/base.py
#         (preprocess: whitespace, sent_tokenize, spaCy tokens).
# Licence: MIT (repository LICENSE at that commit).
# Changes (2026-11-23, track m1-data, D-040 / D-174):
#   - nltk.ngrams replaced by an equivalent sliding window (same tuples), so the counting runs
#     without NLTK; type hints added; behaviour otherwise unchanged.
#   - preprocess takes the sentence splitter and the tokenizer as arguments (no global spaCy load).
"""Trienes et al.'s novel n-gram functions, as published (used for the calibration row, K6)."""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Iterable


def clean(s: str) -> str:
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s\s+", " ", s)
    s = s.lower()
    return s


def ngrams(tokens: list[str], n: int) -> Iterable[tuple[str, ...]]:
    return zip(*(tokens[i:] for i in range(n)), strict=False)


def novel_ngrams(a: str, b: str, n: int = 2) -> tuple[int, int]:
    """Count number of n-grams in b but not in a."""
    a, b = clean(a), clean(b)
    a_set = set(ngrams(a.split(), n=n))
    b_set = set(ngrams(b.split(), n=n))
    novel = len(b_set - a_set)
    total = len(b_set)
    return novel, total


def novelty(a: str, b: str, n: int) -> float:
    """Fraction of n-grams in b but not in a. If there are no n-grams in b, this is novelty=0."""
    novel, total = novel_ngrams(a, b, n=n)
    if total == 0:
        return 0
    return novel / total


def preprocess(
    text: str,
    sent_tokenize: Callable[[str], list[str]],
    tokenize: Callable[[str], list[str]],
) -> list[list[str]]:
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return [tokenize(sent) for sent in sent_tokenize(text)]
