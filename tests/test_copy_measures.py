"""M1 spec §2.11: F9 copy measures (D-040, D-174 §4.6, §4.11), with an injected tokenizer."""

from __future__ import annotations

import math
import re

import pytest

from vlsft import copy_measures as CM
from vlsft.vendor import trienes_novelty as T
from vlsft.vendor.summeval_fragments import Fragments


def simple_tokenize(text: str) -> list[list[str]]:
    """Sentences on '. ', tokens split on spaces and punctuation (a stand-in for spaCy)."""
    sents = [s for s in re.split(r"(?<=\.)\s+", text.strip()) if s]
    return [re.findall(r"\w+|[^\w\s]", s) for s in sents]


def test_trienes_functions_as_published() -> None:
    assert T.clean("Heart: Normal,  size.") == "heart normal size"
    assert T.novel_ngrams("a b c", "a b d", n=2) == (1, 2)
    assert T.novelty("a b c", "a", n=2) == 0  # no bigrams -> 0 (their convention)
    assert T.novelty("a b c", "c d", n=1) == 0.5


def test_novel_types_vs_tokens_and_nan_for_short_outputs() -> None:
    c = CM.case_measures("lungs are clear heart normal", "lungs clear lungs clear", simple_tokenize)
    assert c.novel_1 == 0.0
    # bigram types {lungs clear, clear lungs}: "lungs clear" and "clear lungs" both novel
    assert c.novel_2 == 100.0
    short = CM.case_measures("lungs are clear", "clear", simple_tokenize)
    assert short.novel_1 == 0.0 and math.isnan(short.novel_2)
    assert short.n_tokens == 1


def test_empty_output_is_nan_for_every_copy_measure() -> None:
    """D-180: a 0-token output gives NaN for coverage, density and compression too (not 0)."""
    for output in ("", "XXXX.", "  ,  "):
        c = CM.case_measures("lungs are clear", output, simple_tokenize)
        assert c.n_tokens == 0
        for v in (c.novel_1, c.novel_2, c.coverage, c.density, c.compression):
            assert math.isnan(v)
    # the guard keys on the output only: empty findings with a real output stay defined
    c = CM.case_measures("XXXX.", "lungs clear", simple_tokenize)
    assert c.coverage == 0 and c.density == 0 and not math.isnan(c.compression)
    mean, n_nan = CM.arm_means([0.5, CM.case_measures("a", "", simple_tokenize).coverage])
    assert mean == 0.5 and n_nan == 1


def test_types_and_tokens_differ_with_repetition() -> None:
    c = CM.case_measures("a b", "a a c", simple_tokenize)
    assert c.novel_1 == pytest.approx(50.0)  # types {a, c}: c novel
    assert c.novel_1_tokens == pytest.approx(100 / 3)  # tokens a, a, c: one novel


def test_xxxx_is_removed_with_the_strip_rule() -> None:
    c = CM.case_measures("no XXXX of effusion", "No XXXX of effusion.", simple_tokenize)
    toks, _ = CM.tokens("No XXXX of effusion.", simple_tokenize)
    assert "xxxx" not in toks and toks == ["no", "of", "effusion"]
    assert c.novel_1 == 0.0
    kept, _ = CM.tokens("No XXXX.", simple_tokenize, remove_xxxx=False)
    assert "xxxx" in kept


def test_grusky_fragments_on_a_worked_example() -> None:
    f = Fragments(["a", "b", "c", "x"], ["a", "b", "c", "d", "x"])
    assert f.coverage() == pytest.approx(4 / 4)  # fragments "a b c" and "x"
    assert f.density() == pytest.approx((9 + 1) / 4)
    assert f.compression() == pytest.approx(5 / 4)
    empty = Fragments([], ["a"])
    assert empty.coverage() == 0 and empty.density() == 0


def test_sentence_count_column() -> None:
    c = CM.case_measures("a b c", "Lungs clear. Heart normal.", simple_tokenize)
    assert c.n_sents == 2


def test_calibration_filter_and_row() -> None:
    assert CM.in_trienes_cohort("one two three four five six seven eight nine ten", "a b")
    assert not CM.in_trienes_cohort("too short findings", "a b")
    assert not CM.in_trienes_cohort("one two three four five six seven eight nine ten", "a")
    pairs = [
        (
            "lungs are clear and the heart is normal in size today",
            "lungs clear",
        ),
        ("short", "no acute disease"),  # filtered out
    ]
    row = CM.calibration_row(pairs, simple_tokenize)
    assert row["n"] == 1 and row["target_novel_2"] == 86.8
    assert row["novel_1"] == 0.0 and row["novel_2"] == 100.0  # "lungs clear" not adjacent in source


def test_arm_means_skip_nan() -> None:
    assert CM.arm_means([1.0, math.nan, 3.0]) == (2.0, 1)


def test_missing_punkt_raises_without_downloading(tmp_path) -> None:
    pytest.importorskip("nltk")
    pytest.importorskip("spacy")
    with pytest.raises(CM.CopyMeasureError, match="punkt_tab"):
        CM.trienes_tokenizer(tmp_path)


@pytest.mark.train_env
def test_real_tokenizer_matches_blank_english() -> None:
    """spaCy's model tokenizer equals ``spacy.blank("en")`` at the pin (D-174 §4.4, P0 check)."""
    spacy = pytest.importorskip("spacy")
    nlp = spacy.load("en_core_web_sm")
    blank = spacy.blank("en")
    for s in ["5-mm nodule at T12-L1.", "No acute disease.", "Heart size normal; lungs clear."]:
        assert [t.text for t in nlp.tokenizer(s)] == [t.text for t in blank.tokenizer(s)]


def test_verify_punkt_checks_zip_hash_and_extracted_files(tmp_path) -> None:
    import hashlib
    import zipfile

    z = tmp_path / CM.PUNKT_ZIP
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("punkt_tab/english/sentence_starters.txt", "a\n")
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    with zipfile.ZipFile(z) as zf:
        zf.extractall(tmp_path / "tokenizers")
    CM.verify_punkt(tmp_path, sha)
    with pytest.raises(CM.CopyMeasureError, match="pinned"):
        CM.verify_punkt(tmp_path, "0" * 64)
    (tmp_path / "tokenizers" / "punkt_tab" / "english" / "sentence_starters.txt").write_text("b\n")
    with pytest.raises(CM.CopyMeasureError, match="differs"):
        CM.verify_punkt(tmp_path, sha)


@pytest.mark.train_env
def test_real_pipeline_on_iu_like_text(hf_assets) -> None:
    """The fetched punkt_tab + en_core_web_sm: fixed sentence splits and tokens (S4 MJ-3)."""
    pytest.importorskip("spacy")
    pytest.importorskip("nltk")
    tok = CM.trienes_tokenizer(hf_assets("nltk-punkt_tab-4f15a3d8"))
    sents = tok("Heart size normal. Lungs are clear. A 5-mm nodule at T12-L1.")
    assert len(sents) == 3
    assert sents[0] == ["Heart", "size", "normal", "."]
    toks, n = CM.tokens("A 5-mm nodule. No XXXX of effusion.", tok)
    assert n == 2 and "xxxx" not in toks and "nodule" in toks
