"""T-CXB-1-3 (M5 spec §3.4, §6; B48). The committed report dicts come from RadEval's
tests/test_f1chexbert.py @ d412dc2; the label rows that reproduce them are [inferred] (fixture)."""

from __future__ import annotations

import numpy as np
import pytest
from _score_helpers import load_fixture
from vlsft_score import chexbert_f1 as cx

FIX = load_fixture("radeval_f1chexbert.json")
REFS = FIX["labels_inferred"]["refs"]
HYPS = FIX["labels_inferred"]["hyps"]


def test_target_names_and_top5() -> None:  # T-CXB-3
    assert len(cx.TARGET_NAMES) == 14 and cx.TARGET_NAMES[-1] == "No Finding"
    assert cx.TOP5_IDX == (1, 4, 5, 7, 9)
    assert [cx.TARGET_NAMES[i] for i in cx.TOP5_IDX] == list(cx.TOP5)


def flat(report: dict) -> dict[str, float]:
    return {f"{k}|{m}": float(v) for k, d in report.items() for m, v in d.items()}


def test_report_all_labels_equals_committed_dict() -> None:  # T-CXB-1
    got = cx.classification_report(REFS, HYPS, cx.TARGET_NAMES)
    want = FIX["expected"]["report_all"]
    assert flat(got) == pytest.approx(flat(want), rel=1e-12, abs=1e-15)
    assert list(got) == list(want)


def test_report_top5_equals_committed_dict() -> None:
    r5 = [[r[i] for i in cx.TOP5_IDX] for r in REFS]
    h5 = [[h[i] for i in cx.TOP5_IDX] for h in HYPS]
    got = cx.classification_report(r5, h5, cx.TOP5)
    want = FIX["expected"]["report_top5"]
    assert flat(got) == pytest.approx(flat(want), rel=1e-12, abs=1e-15)


def test_exact_match_accuracy_top5() -> None:
    acc, per_case = cx.top5_exact_match(REFS, HYPS)
    assert acc == FIX["expected"]["accuracy"]
    assert per_case == FIX["expected"]["pe_accuracy"]


def test_corpus_f1_keys() -> None:
    out = cx.corpus_f1(REFS, HYPS)
    assert out == {
        "chexbert_micro_f1_all": pytest.approx(0.36363636363636365),
        "chexbert_macro_f1_all": pytest.approx(0.11904761904761904),
        "chexbert_micro_f1_top5": pytest.approx(1 / 3),
        "chexbert_macro_f1_top5": pytest.approx(0.2),
    }


def test_per_case_agreement_matches_the_29_regression_arithmetic() -> None:  # T-CXB-2
    """RadEval's #29 regression test table (default_rng(0)), rebuilt exactly."""
    rng = np.random.default_rng(0)
    refs = [f"ref{i}" for i in range(6)]
    hyps = [f"hyp{i}" for i in range(6)]
    table = {r: rng.integers(0, 2, size=14).tolist() for r in refs}
    table.update({h: rng.integers(0, 2, size=14).tolist() for h in hyps})
    table[hyps[3]] = list(table[refs[3]])
    ref_mat = np.array([table[r] for r in refs])
    hyp_mat = np.array([table[h] for h in hyps])

    acc_all, acc_top5 = cx.per_case_agreement(ref_mat.tolist(), hyp_mat.tolist())
    np.testing.assert_allclose(acc_all, (ref_mat == hyp_mat).mean(axis=1))
    np.testing.assert_allclose(
        acc_top5, (ref_mat[:, list(cx.TOP5_IDX)] == hyp_mat[:, list(cx.TOP5_IDX)]).mean(axis=1)
    )
    assert acc_all[3] == acc_top5[3] == 1.0
    assert all(isinstance(x, float) for x in acc_all + acc_top5)


def test_bad_label_rows_raise() -> None:
    with pytest.raises(ValueError, match="14"):
        cx.corpus_f1([[0] * 13], [[0] * 13])
    with pytest.raises(ValueError, match="binary"):
        cx.corpus_f1([[2] + [0] * 13], [[0] * 14])
