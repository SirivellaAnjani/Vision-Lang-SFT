"""D-240 C-2: the malformed flag and the c_M / c_W split, hand-worked."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import malformed as Mf
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import NO_IMAGE
from vlsft.analysis.typei import family_indices


def test_flag_parts() -> None:
    cases = make_cases([0, 1, 2, 3, 4])
    t = make_table(
        cases,
        [1000],
        {
            NO_IMAGE: {
                "output_empty": np.array([[True], [False], [False], [False], [False]]),
                "too_short": np.array([[True], [True], [False], [False], [False]]),
                "green_sig_count": 0.0,
            }
        },
        outputs={
            NO_IMAGE: np.array(
                [["XXXX"], ["ok"], ["Normal chest."], ["Нет"], ["fine"]], dtype=object
            )
        },
        gen_fields={NO_IMAGE: {"hit_cap": np.array([[False], [False], [False], [False], [True]])}},
    )
    f = Mf.malformed(t, NO_IMAGE)
    # empty after strip; too short; well formed; non-English (Cyrillic); cap-hit
    assert f["malformed"][:, 0].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0]
    assert f["non_english"][:, 0].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]
    c = Mf.counts(f, [1000])["1000"]
    assert (c["n_rows"], c["malformed"], c["empty"], c["cap_hit"]) == (5, 4, 1, 1)


def test_contribution_hand_values() -> None:
    delta = np.array([[1, 1], [2, 2], [1, 1], [0, 0]], dtype=float)  # seed means 1, 2, 1, 0
    mal = np.array([[0, 0], [1, 0], [0, 0], [0, np.nan]], dtype=float)  # case 2 malformed once
    idx = family_indices(np.random.default_rng(0), 4, 1000)
    r = Mf.contribution(delta, mal, np.arange(4), idx, significant_models=True)
    # y = 1/4; c_M = 2/4 = 0.5; c_W = (1 + 1 + 0)/4 = 0.5; mean Delta = 1; same sign -> 50%
    assert (r["y"], r["c_M"], r["c_W"], r["mean_delta"]) == pytest.approx((0.25, 0.5, 0.5, 1.0))
    assert r["percentage_c_M"] == pytest.approx(50.0)
    assert r["sentence"].startswith("of the mean Δ of 1, 0.5 comes from the 25.0% of cases")
    r2 = Mf.contribution(delta, mal, np.arange(4), idx, significant_models=False)
    assert r2["percentage_c_M"] is None  # only when "these models" superiority is significant


def test_well_formed_mask_and_retention() -> None:
    a = np.array([[0, 0], [1, 0], [0, np.nan]], dtype=float)
    b = np.array([[0, 0], [0, 0], [0, 1]], dtype=float)
    assert Mf.well_formed_mask(a, b).tolist() == [True, False, False]
    cases = make_cases([0, 1, 2])
    t = make_table(
        cases,
        [1000],
        {
            NO_IMAGE: {
                "green_sig_count": np.array([[np.nan], [np.nan], [1.0]]),
                "output_empty": np.array([[True], [False], [False]]),
                "too_short": np.array([[False], [False], [False]]),
            }
        },
    )
    r = Mf.retention(t, "green_sig_count", [NO_IMAGE])["A1/no_image/None"]
    assert (r["empty_output"], r["other"], r["cases_with_any_missing"]) == (1, 1, 2)
