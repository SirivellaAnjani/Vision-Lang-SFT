"""T-GREEN-1, 3-10 and the core half of T-BATCH-1 (M5 spec §3.3, §6; D-077, D-080, C1, C2).

The five judge texts are RadEval's committed ones (tests/score/fixtures/radeval_green_test.json,
copied from commit d412dc2). ``_radeval_green_oracle`` is RadEval's own parser, copied (MIT), so
the equality guarantee is checked here as well as on the server (T-RE-8).
"""

from __future__ import annotations

import math
import re

import _radeval_green_oracle as oracle
import numpy as np
import pytest
from _score_helpers import INSIG, LETTER_LABELS, MATCHED, SIG, judge_text, load_fixture
from hypothesis import given, settings
from hypothesis import strategies as st
from vlsft_score import green_parse as gp
from vlsft_score import green_run

FIX = load_fixture("radeval_green_test.json")
TEXTS = FIX["judge_texts"]
PATTERNS = gp.DEFAULT_NONE_PATTERNS


def parse(text: str, patterns=PATTERNS) -> gp.GreenParse:
    return gp.parse_judge_text(text, patterns)


# ---------------------------------------------------------------- T-GREEN-1 (committed texts)


def test_oracle_reproduces_the_hand_reading() -> None:
    """Guards the by-hand counts against RadEval's own parser before ours is trusted."""
    hand = FIX["by_hand"]
    for i, t in enumerate(TEXTS):
        assert oracle.parse_error_counts(t, SIG)[1] == hand["sig"][i]
        assert oracle.parse_error_counts(t, INSIG)[1] == hand["insig"][i]
        assert oracle.parse_error_counts(t, MATCHED)[0] == hand["matched"][i]
        assert math.isclose(oracle.compute_green(t), hand["score"][i])


@pytest.mark.parametrize("i", range(5))
def test_committed_texts_parse_to_radevals_counts(i: int) -> None:
    hand = FIX["by_hand"]
    p = parse(TEXTS[i])
    assert p.sig.status == p.insig.status == p.matched.status == "ok"
    assert p.sig.sub_counts == tuple(hand["sig"][i])
    assert p.insig.sub_counts == tuple(hand["insig"][i])
    cols = p.columns()
    assert cols["green_sig_count"] == sum(hand["sig"][i])
    assert cols["green_insig_count"] == 0
    assert cols["green_total_count"] == sum(hand["sig"][i])
    assert cols["green_matched"] == hand["matched"][i]
    assert math.isclose(cols["green_score"], hand["score"][i])
    for letter, n in zip("abcdef", hand["sig"][i], strict=True):
        assert cols[f"green_sig_{letter}"] == n


def test_committed_mean_and_std() -> None:
    scores = [parse(t).columns()["green_score"] for t in TEXTS]
    assert math.isclose(float(np.mean(scores)), FIX["expected_mean"], rel_tol=FIX["epsilon"])
    assert math.isclose(float(np.std(scores)), FIX["expected_std"], rel_tol=FIX["epsilon"])


# ------------------------------------------------------- equality guarantee (laptop half, C2)

_LINE = st.sampled_from(
    [*(f"{lab}: {{n}}." for lab in LETTER_LABELS), "({k}) Numbered line: {n}.", "Note: x."]
)


@st.composite
def mutated_section(draw: st.DrawFn) -> str:
    lines = [f"{lab}: {draw(st.integers(0, 3))}." for lab in LETTER_LABELS]
    ops = draw(st.lists(st.integers(0, 7), max_size=4))
    for op in ops:
        j = draw(st.integers(0, max(len(lines) - 1, 0))) if lines else 0
        if op == 0 and lines:
            del lines[j]
        elif op == 1 and lines:
            lines.insert(j, lines[j])
        elif op == 2:
            lines.insert(j, "")
        elif op == 3 and lines:
            lines[j] = lines[j].replace(": ", ": two ", 1).replace(".", "", 1)
        elif op == 4:
            lines = [f"({k}) Numbered: {draw(st.integers(0, 3))}." for k in range(1, 7)]
        elif op == 5:
            lines.insert(
                0,
                draw(
                    st.sampled_from(
                        [
                            "None.",
                            "None",
                            "none.",
                            "No errors.",
                            "No clinically significant errors found.",
                            "None of the above.",
                            "Normal.",
                            "Note: x.",
                            "no errors",
                        ]
                    )
                ),
            )
        elif op == 6 and lines:
            lines[j] = "see " + lines[j]
        elif op == 7:
            lines = lines[:j]
    return "\n".join(lines)


@settings(max_examples=500, deadline=None)
@given(
    mutated_section(),
    mutated_section(),
    st.sampled_from(
        [
            "0.",
            "2. A; B.",
            "None.",
            "None",
            "No matched findings.",
            "No matched findings noted.",
            "Findings: 1.",
            "",
            "1",
        ]
    ),
)
def test_values_equal_radevals_whenever_returned(sig: str, insig: str, matched: str) -> None:
    t = judge_text(sig_body=sig, insig_body=insig, matched_body=matched)
    p = parse(t)
    if p.sig.value is not None:
        assert p.sig.value == oracle.parse_error_counts(t, SIG)[0]
        assert list(p.sig.sub_counts) == oracle.parse_error_counts(t, SIG)[1]
    if p.insig.value is not None:
        assert p.insig.value == oracle.parse_error_counts(t, INSIG)[0]
    if p.matched.value is not None:
        assert p.matched.value == oracle.parse_error_counts(t, MATCHED)[0]
    score = p.columns()["green_score"]
    if not math.isnan(score):
        assert math.isclose(score, oracle.compute_green(t))


# --------------------------------------------------------------- T-GREEN-3 (failure cases)


def _sig_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if re.match(r"^\([a-f]\) ", ln)][:6]


def test_section_cut_after_b_by_blank_line_is_missing() -> None:
    t = TEXTS[1]
    b_line = _sig_lines(t)[1]
    cut = t.replace(b_line + "\n", b_line + "\n\n", 1)
    assert parse(cut).sig.status == "parse_failure"


def test_section_cut_after_c_at_end_of_text_is_missing() -> None:
    t = TEXTS[1]
    c_line = _sig_lines(t)[2]
    cut = t[: t.index(c_line) + len(c_line)]
    p = parse(cut)
    assert p.sig.status == p.insig.status == p.matched.status == "parse_failure"
    assert oracle.parse_error_counts(cut, SIG)[0] == 5  # RadEval's partial count, (a)-(c) only


def test_sparse_nonzero_categories_ok_and_equal_radeval() -> None:
    """D-283 strict_template_v2: 1..5 sparse lines with valid next header match RadEval."""
    t = TEXTS[1]
    d_line = _sig_lines(t)[3]
    assert d_line.endswith(": 0.")
    sparse5 = t.replace(d_line + "\n", "", 1)
    p5 = parse(sparse5)
    assert p5.sig.status == "ok"
    assert p5.sig.value == oracle.parse_error_counts(sparse5, SIG)[0]
    assert list(p5.sig.sub_counts) == oracle.parse_error_counts(sparse5, SIG)[1]

    # Realistic P2 judge text: 1 nonzero sig line, None. insig, 1. matched
    real_p2 = (
        f"[{SIG}]:\n"
        "(b) Missing a finding present in the reference: 1. Small left pleural effusion.\n\n"
        f"[{INSIG}]:\n"
        "None.\n\n"
        f"[{MATCHED}]:\n"
        "1. Normal cardiomediastinal silhouette."
    )
    p = parse(real_p2)
    assert p.sig.status == "ok" and p.sig.value == 1
    assert p.sig.sub_counts == (0, 1, 0, 0, 0, 0)
    assert set(p.sig.sentences.keys()) == set("abcdef")
    assert p.sig.sentences["b"] == ("Small left pleural effusion",)
    assert p.sig.sentences["a"] == ()
    assert p.insig.status == "no_errors" and p.insig.value == 0
    assert p.matched.status == "ok" and p.matched.value == 1
    assert p.sig.value == oracle.parse_error_counts(real_p2, SIG)[0]
    assert list(p.sig.sub_counts) == oracle.parse_error_counts(real_p2, SIG)[1]
    assert math.isclose(p.columns()["green_score"], oracle.compute_green(real_p2))

    # Sparse numeric fallback (2 of 6 lines)
    sparse_num = judge_text(sig_body="(2) Missing: 1.\n(5) Location: 2.", matched=1)
    pn = parse(sparse_num)
    assert pn.sig.status == "ok" and pn.sig.value == 3
    assert pn.sig.sub_counts == (0, 1, 0, 0, 2, 0)
    assert list(pn.sig.sub_counts) == oracle.parse_error_counts(sparse_num, SIG)[1]


@pytest.mark.parametrize(
    "edit",
    [
        lambda t, d: t.replace(d, d + "\n" + d, 1),  # duplicated letter
        lambda t, d: t.replace(d, d.replace(": 0.", ": none."), 1),  # unreadable count
        lambda t, _d: t.replace(f"[{SIG}]", "[Significant Errors]", 1),  # header missing
        lambda t, d: t.replace(d, "see " + d, 1),  # a marker not at the start of a line
        lambda t, d: t.replace(d, d + "\nExtra stray prose line.", 1),  # stray prose line
        lambda t, _d: t.replace(f"[{INSIG}]", "[Other Section]", 1),  # next header wrong
        lambda t, d: t.replace(
            d, "(d) False: 1. (e) Misclassification: 2.", 1
        ),  # same-line double counted marker
    ],
    ids=[
        "duplicate",
        "unreadable",
        "no_header",
        "mid_line_marker",
        "stray_line",
        "wrong_next_header",
        "same_line_double_marker",
    ],
)
def test_sig_failure_cases_are_missing(edit) -> None:
    t = TEXTS[1]
    d_line = _sig_lines(t)[3]
    assert d_line.endswith(": 0.")
    p = parse(edit(t, d_line))
    assert p.sig.status == "parse_failure"
    assert p.sig.value is None
    assert math.isnan(p.columns()["green_sig_count"])


def test_clinical_parenthetical_and_timestamp_not_blocked_by_double_marker_guard() -> None:
    line = "(a) Grade (1) pulmonary edema: 1. Noted at 10:00."
    p = parse(judge_text(sig_body=line, matched=1))
    assert p.sig.status == "ok" and p.sig.value == 1
    assert p.sig.sub_counts == (1, 0, 0, 0, 0, 0)


def test_numeric_fallback_counts_only_without_lettered_lines() -> None:
    nums = "\n".join(f"({k}) Numbered: {k % 2}." for k in range(1, 7))
    p = parse(judge_text(sig_body=nums, matched=1))
    assert p.sig.status == "ok" and p.sig.value == 3
    mixed = "(a) False report of a finding in the candidate: 1.\n" + nums
    assert parse(judge_text(sig_body=mixed, matched=1)).sig.status == "parse_failure"


# ------------------------------------------------------------------ T-GREEN-4 ("none" cases)


@pytest.mark.parametrize(
    ("sig_body", "insig_body", "matched_body"),
    [
        ("No clinically significant errors.", "No clinically insignificant errors.", "2. A; B"),
        ("None.", "None.", "None."),
        ("None", "none.", "None"),
        (
            "No clinically significant errors found.",
            "No clinically insignificant errors were identified.",
            "No matched findings noted.",
        ),
    ],
)
def test_explicit_none_sentence_is_zero(sig_body: str, insig_body: str, matched_body: str) -> None:
    t = judge_text(sig_body=sig_body, insig_body=insig_body, matched_body=matched_body)
    p = parse(t)
    assert p.sig.status == "no_errors" and p.sig.value == 0
    assert p.insig.status == "no_errors" and p.insig.value == 0
    assert p.columns()["green_sig_a"] == 0
    if matched_body.startswith("2."):
        assert p.columns()["green_score"] == 1.0
    else:
        assert p.matched.status == "no_errors" and p.matched.value == 0
        assert p.columns()["green_score"] == 0.0


@pytest.mark.parametrize(
    "body",
    [
        "Note: the reports agree.",
        "Normal study.",
        "None of the findings match.",
        "None.\nActually, missed pneumothorax.",
        "None.\n\n(a) False report of a finding in the candidate: 2.",
        "No clinically significant errors.\n" + "\n".join(f"{x}: 0." for x in LETTER_LABELS),
    ],
    ids=[
        "note",
        "normal",
        "none_of",
        "none_multiline_prose",
        "none_blank_line_split_marker",
        "no_then_counts",
    ],
)
def test_bodies_that_only_look_like_none_are_missing(body: str) -> None:
    assert parse(judge_text(sig_body=body, matched=1)).sig.status == "parse_failure"
    assert parse(judge_text(insig_body=body, matched=1)).insig.status == "parse_failure"


def test_matched_multiline_none_and_insig_missing_next_header_fail() -> None:
    assert parse(judge_text(matched_body="None.\nExtra stray text.")).matched.status == (
        "parse_failure"
    )
    cut_insig = f"[{SIG}]:\nNone.\n\n[{INSIG}]:\nNone."
    p = parse(cut_insig)
    assert p.sig.status == "no_errors"
    assert p.insig.status == "parse_failure" and p.matched.status == "parse_failure"


def test_none_pattern_is_configurable() -> None:
    t = judge_text(sig_body="No clinically significant errors.", matched=1)
    strict = {"errors": r"^\s*Zzz", "matched": r"^\s*Zzz"}
    assert parse(t, strict).sig.status == "parse_failure"


# ----------------------------------------------------------------- T-GREEN-5 (matched section)


@pytest.mark.parametrize(
    ("body", "status", "value"),
    [
        ("1. Small left effusion.", "ok", 1),
        ("0.", "ok", 0),
        ("No matched findings.", "no_errors", 0),
        ("Small left effusion.", "parse_failure", None),
        ("", "parse_failure", None),
        ("Normal heart.", "parse_failure", None),
    ],
)
def test_matched_findings(body: str, status: str, value: int | None) -> None:
    p = parse(judge_text(matched_body=body))
    assert p.matched.status == status
    assert p.matched.value == value


# ------------------------------------------------------ T-GREEN-6/7 (missingness, insig counts)


def test_per_column_missingness() -> None:
    bad = "Unparseable error text without markers."
    sig_fail = parse(judge_text(sig_body=bad, matched=2)).columns()
    assert math.isnan(sig_fail["green_sig_count"])
    assert math.isnan(sig_fail["green_total_count"])
    assert math.isnan(sig_fail["green_score"])
    assert sig_fail["green_insig_count"] == 0 and sig_fail["green_matched"] == 2
    assert sig_fail["green_sig_status"] == "parse_failure"

    insig_fail = parse(judge_text(insig_body=bad, matched=2)).columns()
    assert math.isnan(insig_fail["green_insig_count"])
    assert math.isnan(insig_fail["green_total_count"])
    assert insig_fail["green_sig_count"] == 0 and insig_fail["green_score"] == 1.0

    m_fail = parse(judge_text(matched_body="Findings.")).columns()
    assert math.isnan(m_fail["green_matched"]) and math.isnan(m_fail["green_score"])
    assert m_fail["green_sig_count"] == 0 and m_fail["green_total_count"] == 0


def test_insignificant_counts_and_total() -> None:
    cols = parse(judge_text(sig=(1, 0, 0, 0, 0, 0), insig=(0, 2, 0, 0, 1, 0), matched=1)).columns()
    assert cols["green_insig_count"] == 3
    assert cols["green_total_count"] == 4
    assert cols["green_insig_b"] == 2
    assert cols["green_score"] == 0.5


# ------------------------------------------------------------------ T-GREEN-8 (error sentences)


def test_error_sentences() -> None:
    sent = gp.error_sentences(TEXTS[0])
    assert sent["sig"]["a"] == ["Low lung volumes", "Mild interstitial pulmonary edema"]
    assert sent["sig"]["c"] == []
    assert sent["insig"]["a"] == []
    colon = judge_text(
        sig_body="\n".join(
            [f"{LETTER_LABELS[0]}: 1. Called at 10:50am."] + [f"{x}: 0." for x in LETTER_LABELS[1:]]
        ),
        matched=0,
    )
    assert gp.error_sentences(colon)["sig"]["a"] == ["Called at 10:50am"]


def test_error_sentences_empty_for_failed_section() -> None:
    sent = gp.error_sentences(judge_text(sig_body="garbled", matched=0))
    assert all(v == [] for v in sent["sig"].values())


# ------------------------------------------------------------------ T-GREEN-9 (the re-run)


class FakeJudge:
    """Returns queued texts per (reference, output); records every call's batch."""

    def __init__(self, script: dict[tuple[str, str], list[str]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[list[tuple[str, str]]] = []

    def __call__(self, pairs: list[tuple[str, str]]) -> list[gp.JudgeOutput]:
        self.calls.append(list(pairs))
        return [gp.JudgeOutput(self.script[p].pop(0), 100, 300) for p in pairs]


GOOD = judge_text(sig=(1, 0, 0, 0, 0, 0), insig=(0, 1, 0, 0, 0, 0), matched=1)
SIG_BAD = judge_text(sig_body="garbled", insig=(0, 2, 0, 0, 0, 0), matched=1)
MATCHED_BAD = judge_text(sig=(2, 0, 0, 0, 0, 0), matched_body="Findings.")


def test_rerun_replaces_only_failed_sections() -> None:
    judge = FakeJudge({("r", "ok"): [GOOD], ("r", "bad"): [SIG_BAD, GOOD]})
    res = gp.judge_with_rerun([("r", "ok"), ("r", "bad")], judge, PATTERNS)
    assert judge.calls == [[("r", "ok"), ("r", "bad")], [("r", "bad")]]
    final = res[1]
    assert final.rerun_sections == ("sig",)
    assert final.texts == (SIG_BAD, GOOD)
    cols = final.parse.columns()
    assert cols["green_sig_count"] == 1  # from the re-run
    assert cols["green_insig_count"] == 2  # the first judgement's valid section is kept
    assert res[0].rerun_sections == () and res[0].texts == (GOOD,)


def test_rerun_never_redraws_a_valid_primary() -> None:
    judge = FakeJudge({("r", "m"): [MATCHED_BAD, GOOD]})
    final = gp.judge_with_rerun([("r", "m")], judge, PATTERNS)[0]
    cols = final.parse.columns()
    assert final.rerun_sections == ("matched",)
    assert cols["green_sig_count"] == 2  # first judgement's primary, not the re-run's 1
    assert cols["green_matched"] == 1
    assert math.isclose(cols["green_score"], 1 / 3)


def test_failure_twice_is_missing_never_zero() -> None:
    judge = FakeJudge({("r", "x"): [SIG_BAD, SIG_BAD]})
    cols = gp.judge_with_rerun([("r", "x")], judge, PATTERNS)[0].parse.columns()
    assert math.isnan(cols["green_sig_count"])
    assert math.isnan(cols["green_score"])
    assert cols["green_sig_status"] == "parse_failure"


def test_reparse_of_kept_texts_is_deterministic() -> None:
    """The cache keeps texts; re-parsing (first, re-run) gives the same merged result."""
    p = gp.merge_parses((SIG_BAD, GOOD), PATTERNS)
    assert p.columns()["green_sig_count"] == 1
    assert gp.merge_parses((GOOD,), PATTERNS).columns()["green_sig_count"] == 1


# ----------------------------------------------------------------- T-GREEN-10 (near the cap)


def test_judge_near_cap() -> None:
    assert gp.judge_near_cap(2000, 40, batch_size=1, margin=8) is True
    assert gp.judge_near_cap(1000, 300, batch_size=1, margin=8) is False
    assert gp.judge_near_cap(2000, 40, batch_size=8, margin=8) is None


# -------------------------------------------------------- T-BATCH-1 (core half: our wrapper)


class FakeGreen:
    """Mimics RadEval's single-device loop: reads ``self.batch_size`` at call time."""

    def __init__(self) -> None:
        self.batch_size = 8
        self.generate_calls: list[int] = []

    def __call__(self, refs: list[str], hyps: list[str]):
        n = len(refs)
        for i in range(0, n, self.batch_size):
            self.generate_calls.append(len(refs[i : i + self.batch_size]))
        texts = [f"judge {r} | {h}" for r, h in zip(refs, hyps, strict=True)]
        return 0.0, 0.0, [0.0] * n, {"green_analysis": texts}


def test_wrapper_sets_batch_size_before_the_call() -> None:
    fake = FakeGreen()
    texts = green_run.judge_texts(fake, ["a", "b", "c"], ["x", "y", "z"], batch_size=1)
    assert fake.generate_calls == [1, 1, 1]
    assert texts == ["judge a | x", "judge b | y", "judge c | z"]
