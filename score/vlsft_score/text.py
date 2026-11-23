"""Text forms for scoring (M5 spec §3.2; D-091, D-104, D-172 C3).

- ``normalize_ws`` (D-104 items 1-2): strip, then collapse every run of whitespace to one space.
  It runs on every output and every reference (C3) before both forms.
- ``strip_xxxx`` (D-091 item 1): delete each substring ``XXXX``, re-attach ``.,;:``, collapse
  whitespace. Text with no ``XXXX`` comes back unchanged. M1 keeps its own copy for copy measures
  (``vlsft.data.text``, D-174); both suites assert ``tests/fixtures/text_rules.json``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

FORMS = ("stripped", "raw")
TEXT_RULES_VERSION = "normalize_ws_v1+strip_xxxx_v1"
XXXX = "XXXX"
_WS = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:])")


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def strip_xxxx(text: str) -> str:
    if XXXX not in text:
        return text
    out = text.replace(XXXX, "")
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    return _WS.sub(" ", out).strip()


def scored_text(text: str, form: str) -> str:
    """The exact string a scorer sees in ``form``: normalise first, then strip (D-104 item 2)."""
    if form not in FORMS:
        raise ValueError(f"unknown scoring form {form!r}; known {FORMS}")
    norm = normalize_ws(text)
    return strip_xxxx(norm) if form == "stripped" else norm


def level0_identical(a: str, b: str) -> bool:
    """D-104 item 2: two texts are "unchanged" when their ``normalize_ws`` strings are equal."""
    return normalize_ws(a) == normalize_ws(b)


def word_count(text: str) -> int:
    return len(text.split())


def too_short_threshold(references: Sequence[str], quantile: float) -> float:
    """D-080 item 4: the ``quantile`` of reference word counts (NumPy's default linear method)."""
    if not references:
        raise ValueError("no reference texts to set the too-short threshold from")
    counts = np.array([word_count(r) for r in references], dtype=float)
    return float(np.quantile(counts, quantile))


def is_too_short(text: str, threshold: float) -> bool:
    return word_count(text) < threshold
