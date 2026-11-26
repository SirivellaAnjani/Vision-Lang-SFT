"""D-154 gate-prediction arithmetic (vlsft.refpool; track m6 step 3)."""

from __future__ import annotations

import pytest

from vlsft import refpool
from vlsft.train import load_cfg

RATE, ALPHA, DELTA = 0.10, 0.05, 0.01


def test_z_is_holm_step_one() -> None:
    assert refpool.gate_z(ALPHA) == pytest.approx(2.128, abs=5e-4)


@pytest.mark.parametrize(("n", "c"), [(590, 0.136), (958, 0.126)])
def test_break_even_matches_d147_and_d154(n: int, c: float) -> None:
    # D-147 consequences: ROUGE-L needs a per-case drop of about 0.136 at N 590; D-154: 0.126 at 958
    assert refpool.break_even(n, DELTA, RATE, refpool.gate_z(ALPHA)) == pytest.approx(c, abs=5e-4)


def test_drops_follow_lcs_arithmetic() -> None:
    assert refpool.drop("laterality_swap", 5) == pytest.approx(1 / 5)
    assert refpool.drop("false_positive", 5) == pytest.approx(1 / 9)  # "no" deleted
    assert refpool.drop("false_negative", 5) == pytest.approx(1 / 11)  # "no" inserted
    # every drop is a degradation (D-164): positive
    assert all(refpool.drop(k, 4) > 0 for k in refpool.TYPES)
    with pytest.raises(ValueError):
        refpool.drop("false_positive", 1)


def test_rouge_len_counts_scored_tokens() -> None:
    assert refpool.rouge_len("No acute cardiopulmonary abnormality.") == 4
    assert refpool.rouge_len("  Left  base XXXX opacity , stable. ") == 4  # XXXX stripped
    assert refpool.rouge_len("T11-T12 changes") == 3  # t11, t12, changes


def test_c_bar_needs_every_pool() -> None:
    assert (
        refpool.c_bar({"laterality_swap": [4], "false_positive": [4], "false_negative": []}) is None
    )
    cb = refpool.c_bar({k: [4] for k in refpool.TYPES})
    assert cb == pytest.approx((1 / 4 + 1 / 7 + 1 / 9) / 3)


def test_long_impressions_drop_rouge_from_the_trigger_others_always_count() -> None:
    cfg = load_cfg("A1")
    long = refpool.predictions_from_cfg(cfg, {k: [12, 15, 20] for k in refpool.TYPES}, 962)
    assert long["rougeL_f1"]["verdict"] == "fail" and long["rougeL_f1"]["counts"] is False
    assert long["green_sig_count"]["counts"] and long["radgraph_partial"]["counts"]
    short = refpool.predictions_from_cfg(cfg, {k: [2, 3] for k in refpool.TYPES}, 962)
    assert short["rougeL_f1"]["verdict"] == "pass" and short["rougeL_f1"]["counts"] is True


def test_unpredictable_rouge_counts() -> None:
    out = refpool.predictions_from_cfg(load_cfg("A1"), None, 962)
    assert out["rougeL_f1"] == {
        "verdict": "cannot_predict",
        "counts": True,
        "reason": out["rougeL_f1"]["reason"],
    }
