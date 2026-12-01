"""MoM procedure leg (D-126, D-136) and D-127 labels, on hand-worked inputs."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from vlsft.analysis import labels as L
from vlsft.stats import mom
from vlsft.stats.errors import StatsError

D = np.array([[1, 3], [2, 2], [0, 2], [1, 1]], dtype=float)
# Row means 2, 2, 1, 1; grand 1.5; column means 1, 2 -> seed piece var([1, 2]) / 2 = 0.25.
# Two-way residuals are +-0.5 everywhere, sum of squares 2.


def test_type_i_singletons_hand_values_and_d136_equals_d126_term() -> None:
    m = mom.mom_type_i(D, np.arange(4))
    assert m.estimate == pytest.approx(1.5)
    assert m.case_piece == pytest.approx(4 / 3 * 1 / 16)  # (G/(G-1)) * sum (rm - 1.5)^2 / C^2
    assert m.seed_piece == pytest.approx(0.25)
    # D-136 with singleton groups equals D-126's residual-MS term: MSE/(C*S) = (2/3)/8 = 1/12.
    assert m.overlap == pytest.approx(1 / 12)
    assert m.var == pytest.approx(0.25) and not m.floor_fired
    den = (1 / 12) ** 2 / 3 + 0.25**2 / 1 + (1 / 12) ** 2 / 3
    assert m.df == pytest.approx(0.25**2 / den)
    assert m.seed_means == (1.0, 2.0)
    assert m.sigma2_seed == pytest.approx(0.5 - (2 / 3) / 4)  # D-231 item 3: S_m^2 - MSE/C


def test_type_i_groups_change_case_piece_and_overlap() -> None:
    m = mom.mom_type_i(D, np.array([7, 7, 9, 9]))
    # group sums of (rm - 1.5): +1, -1 -> (2/1) * 2 / 16 = 0.25; residuals cancel inside each
    # (group, seed) cell, so the D-136 overlap is 0.
    assert m.case_piece == pytest.approx(0.25)
    assert m.overlap == pytest.approx(0.0)
    assert m.var == pytest.approx(0.5)
    assert m.df == pytest.approx(0.5**2 / (0.25**2 / 1 + 0.25**2 / 1))
    assert m.n_groups == 2


def test_type_i_floor_fires_when_seed_piece_is_below_overlap() -> None:
    d = np.array([[0, 2], [2, 0], [3, 5], [5, 3]], dtype=float)
    m = mom.mom_type_i(d, np.arange(4))
    # seed means equal (2.5, 2.5): seed piece 0; overlap = (8/3)/8 = 1/3; case piece = 4/3*9/16.
    assert m.seed_piece == 0.0
    assert m.overlap == pytest.approx(1 / 3)
    assert m.floor_fired and m.var == pytest.approx(0.75)


def test_type_ii_hand_values() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=float)
    b = np.zeros((2, 2))
    m = mom.mom_type_ii(a, b, np.array([0, 1]))
    # per-case differences 1.5, 3.5 (mean 2.5): case piece 2 * ((-1)^2 + 1^2) / 4 = 1.0;
    # seed means of a: 2, 3 -> var 0.5; b: 0; residuals of a are all 0 -> V = 1 + 0.5/2.
    assert m.estimate == pytest.approx(2.5)
    assert m.case_piece == pytest.approx(1.0)
    assert m.var == pytest.approx(1.25)
    assert m.seed_means == (2.0, 3.0)


def test_p_interval_and_tost_match_scipy() -> None:
    m = mom.mom_type_i(D, np.array([7, 7, 9, 9]))  # estimate 1.5, se sqrt(0.5), df 2
    t = 1.5 / np.sqrt(0.5)
    assert mom.p_value(m) == pytest.approx(2 * sps.t.sf(t, 2.0))
    lo, hi = mom.interval(m, 0.90)
    assert hi - 1.5 == pytest.approx(sps.t.ppf(0.95, 2.0) * np.sqrt(0.5))
    assert lo == pytest.approx(3.0 - hi)
    p = mom.tost_p(m, 2.0)
    assert p == pytest.approx(sps.t.cdf((1.5 - 2.0) / np.sqrt(0.5), 2.0))
    assert mom.tost_p(m, 0.1) > 0.9  # far outside +-0.1


def test_mom_refuses_missing_and_single_group() -> None:
    with pytest.raises(StatsError, match="complete-case"):
        mom.mom_type_i(np.array([[1, np.nan], [2, 2]]), np.arange(2))
    with pytest.raises(StatsError, match="2 D-037 groups"):
        mom.mom_type_i(D, np.zeros(4))


def test_identical_is_whitespace_only_and_missing_is_nan() -> None:
    a = np.array([["No  acute\ndisease.", "A"], [None, "b"]], dtype=object)
    b = np.array([[" No acute disease. ", "a"], ["x", "b"]], dtype=object)
    same = L.identical(a, b)
    assert same[0].tolist() == [1.0, 0.0]  # case differs ("A" vs "a"): D-104 is whitespace-only
    assert np.isnan(same[1, 0]) and same[1, 1] == 1.0


def test_per_seed_labels_rules() -> None:
    delta = np.array([[0.1, -0.1, 0.05, 0.3, np.nan]])
    same = np.array([[0.0, 0.0, 0.0, 1.0, 0.0]])
    got = L.per_seed_labels(delta, same, eps=0.05).tolist()[0]
    # helped; hurt; |0.05| <= eps -> no change; identical text wins over Delta; missing -> no vote
    assert got == [L.HELPED, L.HURT, L.NO_CHANGE, L.NO_CHANGE, None]


@pytest.mark.parametrize(
    ("row", "k", "no_opp", "want"),
    [
        (["helped"] * 3 + ["no_change", "hurt"], 3, False, L.HELPED),
        (["helped"] * 2 + ["hurt"] * 2 + ["no_change"], 3, False, L.MIXED),
        (["helped", "helped", None, None, None], 3, False, L.MISSING),  # 2 actual votes only
        (["helped"] * 3 + [None, None], 3, False, L.HELPED),  # missing seeds cast no vote
        (["no_change"] * 5, 3, False, L.NO_CHANGE),
        (["helped"] * 3 + ["no_change", "hurt"], 4, False, L.MIXED),  # >= 4/5 sensitivity
        (["helped"] * 3 + ["no_change", "hurt"], 3, True, L.MIXED),  # an opposite seed
        (["helped"] * 3 + ["no_change"] * 2, 3, True, L.HELPED),
    ],
)
def test_consensus(row, k, no_opp, want) -> None:
    assert L.consensus(np.array([row], dtype=object), k, no_opposite=no_opp)[0] == want


def test_table_counts() -> None:
    cons = np.array([L.HELPED, L.NO_CHANGE, L.MISSING], dtype=object)
    same = np.array([[0, 1], [1, 1], [np.nan, 1]], dtype=float)
    t = L.table_counts(cons, same)
    assert (t["helped"], t["no_change"], t["missing"], t["mixed"]) == (1, 1, 1, 0)
    assert t["identical_all_seeds"] == 1 and t["changed_any_seed"] == 1


def test_helped_hurt_test_exact_small() -> None:
    cons = np.array([L.HELPED] * 3, dtype=object)
    r = L.helped_hurt_test(
        cons, np.array([0, 1, 2]), np.random.default_rng(0), n_resamples=100, batch=100
    )
    # 3 groups, each net +1: 2^3 = 8 sign patterns, |sum| = 3 in 2 of them -> p = 0.25, exact.
    assert r["p"] == pytest.approx(0.25) and r["exact"] and r["net"] == 3


def test_mcnemar_midp_hand_values() -> None:
    assert L.mcnemar_midp(0, 3) == pytest.approx(2 * (1 / 8 - 1 / 16))
    assert L.mcnemar_midp(2, 2) == pytest.approx(1.0)
    assert L.mcnemar_midp(0, 0) == 1.0
    cons_a = L.binary_consensus(np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, np.nan]]))
    assert cons_a.tolist() == [True, False]
