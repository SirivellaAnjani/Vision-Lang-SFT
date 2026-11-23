"""M1 spec §2.3 (labels) and §2.4 (named normalisers); D-037, D-091, D-102, D-104, D-174."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlsft.data import labels, text

RULES = json.loads(
    (Path(__file__).parent / "fixtures" / "text_rules.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(("raw", "want"), RULES["model_input_text"])
def test_model_input_text_is_whitespace_only(raw: str, want: str) -> None:
    assert text.model_input_text(raw) == want


@pytest.mark.parametrize(("raw", "want"), RULES["group_key_text"])
def test_group_key_replaces_non_word_characters_with_a_space(raw: str, want: str) -> None:
    assert text.group_key_text(raw) == want


@pytest.mark.parametrize(("raw", "want"), RULES["strip_xxxx"])
def test_strip_xxxx_matches_the_shared_fixture(raw: str, want: str) -> None:
    assert text.strip_xxxx(raw) == want


def test_model_input_keeps_case_punctuation_and_xxxx() -> None:
    s = "No XXXX. Heart: Normal; lungs, clear."
    assert text.model_input_text(s) == s


def test_text_without_xxxx_is_unchanged_by_the_strip() -> None:
    s = "No acute disease ."  # D-091: unmasked text with " ." stays as it is
    assert text.strip_xxxx(s) == s


def test_distinct_output_key_is_its_own_function_with_the_group_rule() -> None:
    assert text.distinct_output_key is not text.group_key_text
    s = "No acute cardiopulmonary XXXX."
    assert text.distinct_output_key(s) == text.group_key_text(s) == "no acute cardiopulmonary xxxx"


def test_group_key_differs_from_trienes_deletion() -> None:
    # §4.8: "bilaterally.There" must not glue into one word.
    assert text.group_key_text("bilaterally.There") != "bilaterallythere"


def test_is_empty_text() -> None:
    assert text.is_empty_text(None)
    assert text.is_empty_text("  \n\t ")
    assert not text.is_empty_text(" a ")


# ----- labels (§2.3) -----


@pytest.mark.parametrize(
    ("impression", "normal"),
    [
        ("No acute cardiopulmonary abnormality.", True),
        ("NO ACUTE DISEASE", True),
        ("Normal chest x-XXXX.", True),
        ("No active disease.", True),
        ("Negative for acute abnormality.", True),
        ("No evidence of active disease.", True),
        ("Cardiomegaly with mild edema.", False),
        ("No acuteness", False),  # word boundary
        # 12 words: normal; 13 words: abnormal (D-174 §4.1)
        ("No acute disease one two three four five six seven eight nine", True),
        ("No acute disease one two three four five six seven eight nine ten", False),
    ],
)
def test_narrow_label(impression: str, normal: bool) -> None:
    assert labels.is_normal(impression) is normal


def test_label_word_count_is_whitespace_split() -> None:
    twelve = "no acute " + " ".join(["w"] * 10)
    assert len(twelve.split()) == 12
    assert labels.is_normal(twelve)


@pytest.mark.parametrize(
    ("impression", "mesh", "stratum"),
    [
        ("Cardiomegaly.", "Cardiomegaly/mild", "abnormal_ref"),
        ("No acute disease.", "Calcified Granuloma/lung", "no_acute_coded"),
        ("No acute disease.", "normal", "clean_normal"),
        ("No acute disease.", " normal ", "clean_normal"),
        ("No acute disease.", "No Indexing", "unknown"),
        ("Cardiomegaly.", "No Indexing", "unknown"),
    ],
)
def test_mesh_stratum(impression: str, mesh: str, stratum: str) -> None:
    assert labels.mesh_stratum(impression, mesh) == stratum
