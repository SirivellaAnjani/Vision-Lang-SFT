"""D-180 items 2-5: copy-measure bounds and label, hand-worked."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import copy_bounds as Cb

NAN = np.nan


def _arm(cov, dens, comp, ntok):
    return {
        "coverage": np.array(cov, float),
        "density": np.array(dens, float),
        "compression": np.array(comp, float),
        "n_tokens": np.array(ntok, float),
    }


def test_no_empty_output_gives_no_bounds() -> None:
    a = _arm([[0.8, 0.6]], [[2.0, 1.0]], [[3.0, 2.0]], [[5, 4]])
    b = _arm([[0.5, 0.5]], [[1.0, 1.0]], [[2.0, 2.0]], [[6, 6]])
    r = Cb.compare(a, b, gap_points=2)
    assert r["main"]["coverage"]["difference"] == pytest.approx((0.3 + 0.1) / 2)
    assert r["bounds"] is None and r["label"] is None


def test_bounds_and_label_when_empties_occur() -> None:
    # 2 cases x 2 seeds; arm b's case 2 seed 2 is empty (0 tokens, NaN measures)
    a = _arm([[0.6, 0.6], [0.6, 0.6]], [[1, 1], [1, 1]], [[2, 2], [2, 2]], [[5, 5], [5, 5]])
    b = _arm([[0.5, 0.5], [0.5, NAN]], [[1, 1], [1, NAN]], [[2, 2], [2, NAN]], [[5, 5], [5, 0]])
    r = Cb.compare(a, b, gap_points=2)
    # main: 3 defined pairs, each 0.6 - 0.5 = 0.1
    assert r["main"]["coverage"] == {
        "difference": pytest.approx(0.1),
        "n_pairs": 3,
        "retained_a": 4,
        "retained_b": 3,
    }
    # bounds over 4 pairs: b's empty at 1 -> (0.1 * 3 + (0.6 - 1)) / 4 = -0.025;
    #                      b's empty at 0 -> (0.1 * 3 + 0.6) / 4 = 0.225
    assert r["bounds"]["coverage_difference"] == pytest.approx([-0.025, 0.225])
    assert r["bounds"]["density_difference_empties_0"] == pytest.approx((0 * 3 + 1) / 4)
    # zero-token rates 0% vs 25%: a 25-point gap > 2; bounds also cross 0
    assert r["label"] == "sensitive to empty outputs"
    assert r["label_reasons"] == {"zero_token_rate_gap": True, "coverage_bounds_cross_0": True}


def test_five_empty_sets() -> None:
    outs = np.array([["", "  "], ["XXXX", "Normal."]], dtype=object)
    ntok = np.array([[0, 0], [0, 1]])
    short = np.array([[True, True], [True, False]], dtype=object)
    strip = np.array([[True, True], [True, False]], dtype=object)
    s = Cb.empty_sets(outs, ntok, short, strip)
    assert s == {
        "n_outputs": 4,
        "raw_empty_string": 1,
        "empty_after_normalize_ws": 2,
        "zero_copy_tokens": 3,
        "too_short": 3,
        "empty_in_stripped_form": 3,
    }
