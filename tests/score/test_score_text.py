"""T-TEXT-1-6 (M5 spec §3.2, §6; D-091, D-104, C3). Strip cases come from M1's shared fixture
``tests/fixtures/text_rules.json`` (D-174), read by path and never copied."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _score_helpers import text_rules
from hypothesis import given
from hypothesis import strategies as st
from vlsft_score import text

from vlsft.data import text as m1_text

RULES = text_rules()


@pytest.mark.parametrize(("raw", "expected"), RULES["model_input_text"])
def test_normalize_ws_matches_shared_fixture(raw: str, expected: str) -> None:
    assert text.normalize_ws(raw) == expected


def test_normalize_ws_examples() -> None:  # T-TEXT-1
    assert text.normalize_ws("  a\t b\n\nc ") == "a b c"
    assert text.normalize_ws("") == ""
    assert text.normalize_ws(" \n\t ") == ""


@pytest.mark.parametrize(("raw", "expected"), RULES["strip_xxxx"])
def test_strip_xxxx_matches_shared_fixture(raw: str, expected: str) -> None:  # T-TEXT-2/3/4
    assert text.strip_xxxx(raw) == expected


def test_text_without_xxxx_is_unchanged() -> None:  # T-TEXT-3
    for s in ("No acute disease .", "Heart size normal. Lungs clear.", "XXX", "XX and XX ."):
        assert text.strip_xxxx(s) == s


def test_substring_rule_on_longer_runs() -> None:  # T-TEXT-4 (8 X's: not in the shared fixture)
    assert text.strip_xxxx("XXXXXXXX") == ""
    assert text.strip_xxxx("aXXXXXXXXb") == "ab"
    assert text.strip_xxxx("XXXXX") == "X"


def test_strip_runs_after_normalise() -> None:  # T-TEXT-5
    raw = "Midline  sternotomy\n XXXX ."
    assert text.scored_text(raw, "raw") == "Midline sternotomy XXXX ."
    assert text.scored_text(raw, "stripped") == "Midline sternotomy."
    with pytest.raises(ValueError, match="form"):
        text.scored_text(raw, "lower")


def test_c3_reference_and_output_level0_identical_in_both_forms() -> None:  # T-TEXT-6
    ref, out = "Heart  size normal.  No XXXX .", "Heart size normal. No XXXX ."
    for form in text.FORMS:
        assert text.scored_text(ref, form) == text.scored_text(out, form)
    assert text.level0_identical(ref, out)
    assert not text.level0_identical("Heart normal.", "heart normal.")


_ALPHABET = st.sampled_from(["X", "XX", "XXXX", "a", "b", " ", "  ", ".", ",", ";", ":", "\n"])


@given(st.lists(_ALPHABET, max_size=30).map("".join))
def test_strip_agrees_with_m1_copy_on_normalised_text(s: str) -> None:
    """D-172 keeps M5's own copy; it must agree with M1's on normalised text (no drift)."""
    t = text.normalize_ws(s)
    assert text.strip_xxxx(t) == m1_text.strip_xxxx(t)
    assert text.normalize_ws(s) == m1_text.model_input_text(s)


def test_word_counts_and_too_short_threshold() -> None:  # D-080 item 4
    assert text.word_count("") == 0
    assert text.word_count("  one two\nthree ") == 3
    refs = ["a"] + ["a b c d"] * 99
    thr = text.too_short_threshold(refs, 0.01)
    assert math.isclose(thr, float(np.quantile([1] + [4] * 99, 0.01)))
    assert text.is_too_short("", thr)
    assert not text.is_too_short("a b c d", thr)
    with pytest.raises(ValueError, match="reference"):
        text.too_short_threshold([], 0.01)


def test_rules_version_is_recorded() -> None:
    assert text.TEXT_RULES_VERSION == "normalize_ws_v1+strip_xxxx_v1"
