"""M2 resampling engine and intervals against SciPy and hand cases (spec §2.1, §2.2)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.stats as st

from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import (
    percentile_interval,
    studentized_interval,
    tost_p_percentile,
    tost_p_studentized,
)
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices


def _ours(num, den, clusters, B, seed, level=0.95):
    sums = cluster_sums(num, den, clusters)
    idx = draw_indices(np.random.default_rng(seed), sums.n_clusters, B)
    draws = bootstrap_draws(sums, idx)
    return draws, percentile_interval(draws.rstar[:, 0], level)


def test_singleton_clusters_match_scipy_percentile():
    """I-R2, I-R4, I-I1, I-I9: same seed -> same interval as SciPy's method='percentile'."""
    d = np.random.default_rng(0).normal(0.01, 0.05, 300)
    _, ours = _ours(d, None, np.arange(300), 2000, 123)
    res = st.bootstrap(
        (d,),
        lambda x, axis: x.mean(axis=axis),
        paired=True,
        vectorized=True,
        method="percentile",
        n_resamples=2000,
        confidence_level=0.95,
        rng=np.random.default_rng(123),
    )
    assert ours[0] == pytest.approx(res.confidence_interval.low, abs=1e-12)
    assert ours[1] == pytest.approx(res.confidence_interval.high, abs=1e-12)


def test_multi_case_clusters_match_scipy_on_cluster_sums():
    """I-R1: ratio of sums over drawn clusters equals SciPy's paired bootstrap on (S, N)."""
    g = np.random.default_rng(1)
    sizes = g.integers(1, 6, 40)
    clusters = np.repeat(np.arange(40), sizes)
    d = g.normal(0.02, 0.05, clusters.size)
    _, ours = _ours(d, None, clusters, 3000, 7)
    S = np.bincount(clusters, weights=d)
    N = np.bincount(clusters).astype(float)
    res = st.bootstrap(
        (S, N),
        lambda s, n, axis: s.sum(axis=axis) / n.sum(axis=axis),
        paired=True,
        vectorized=True,
        method="percentile",
        n_resamples=3000,
        confidence_level=0.95,
        rng=np.random.default_rng(7),
    )
    assert ours[0] == pytest.approx(res.confidence_interval.low, abs=1e-12)
    assert ours[1] == pytest.approx(res.confidence_interval.high, abs=1e-12)


def test_cluster_ratio_of_sums_hand_case():
    """I-R1: 3 clusters; known draws give known ratios (not a mean of cluster means)."""
    num = np.array([1.0, 3.0, 2.0, 10.0])  # clusters a,a,b,c
    sums = cluster_sums(num, None, ["a", "a", "b", "c"])
    idx = np.array([[0, 1, 2], [0, 0, 2]])  # a,b,c ; a,a,c
    draws = bootstrap_draws(sums, idx)
    assert draws.m_hat[0] == pytest.approx(16 / 4)
    assert draws.rstar[0, 0] == pytest.approx(16 / 4)
    assert draws.rstar[1, 0] == pytest.approx((4 + 4 + 10) / 5)


def test_missing_values_drop_case_for_that_metric_only():
    """I-R3: NaN removes the case from its metric; the other metric and the indices are kept."""
    m1 = np.array([1.0, np.nan, 3.0, 5.0])
    m2 = np.array([1.0, 2.0, 3.0, 4.0])
    sums = cluster_sums(np.column_stack([m1, m2]), None, [0, 1, 2, 3])
    assert list(sums.n_complete) == [3, 4]
    idx = draw_indices(np.random.default_rng(3), 4, 1000)
    draws = bootstrap_draws(sums, idx)
    assert draws.m_hat[0] == pytest.approx(3.0)
    assert draws.m_hat[1] == pytest.approx(2.5)
    full = bootstrap_draws(cluster_sums(m2, None, [0, 1, 2, 3]), idx)
    np.testing.assert_allclose(draws.rstar[:, 1], full.rstar[:, 0])


def test_zero_denominator_resamples_are_counted():
    """I-R5: a resample that draws only the all-missing cluster is counted, not set to 0."""
    sums = cluster_sums(np.array([np.nan, 1.0]), None, [0, 1])
    draws = bootstrap_draws(sums, np.array([[0, 0], [0, 1]]))
    assert draws.zero_den[0] == 1
    assert np.isnan(draws.rstar[0, 0])
    assert draws.rstar[1, 0] == pytest.approx(1.0)


def test_input_validation():
    """I-R6."""
    with pytest.raises(StatsError):
        cluster_sums(np.ones(3), None, [0, 1])
    with pytest.raises(StatsError):
        draw_indices(np.random.default_rng(0), 5, 10)  # B < 1,000
    with pytest.raises(TypeError):
        draw_indices(42, 5, 1000)  # an int is not a Generator (D-158)
    with pytest.raises(TypeError):
        draw_indices(None, 5, 1000)


def test_studentized_hand_case_and_zero_se_drop():
    """I-I2, I-I3, I-I4: three singleton values, three hand-made draws."""
    sums = cluster_sums(np.array([1.0, 2.0, 3.0]), None, [0, 1, 2])
    draws = bootstrap_draws(sums, np.array([[0, 1, 2], [0, 0, 1], [2, 2, 2]]))
    assert draws.se_hat[0] == pytest.approx(np.sqrt(2 / 9))
    assert draws.sestar[0, 0] == pytest.approx(np.sqrt(2 / 9))
    assert draws.sestar[1, 0] == pytest.approx(np.sqrt((1 / 9 + 1 / 9 + 4 / 9) / 9))
    assert draws.sestar[2, 0] == 0.0
    res = studentized_interval(
        draws.m_hat[0], draws.se_hat[0], draws.rstar[:, 0], draws.sestar[:, 0], 0.5
    )
    assert res.n_dropped == 1
    se = np.sqrt(2 / 9)
    t = np.array([0.0, (4 / 3 - 2) / np.sqrt(6 / 81)])
    q_lo, q_hi = np.quantile(t, [0.25, 0.75])
    assert res.low == pytest.approx(2 - q_hi * se)
    assert res.high == pytest.approx(2 - q_lo * se)


def test_se_scale_invariance():
    """I-I3: a constant factor on every SE leaves the studentized CI and TOST p unchanged."""
    g = np.random.default_rng(5)
    d = g.normal(0.01, 0.05, 120)
    draws = bootstrap_draws(cluster_sums(d, None, np.arange(120)), draw_indices(g, 120, 2000))
    m, s, ms, ss = draws.m_hat[0], draws.se_hat[0], draws.rstar[:, 0], draws.sestar[:, 0]
    a = studentized_interval(m, s, ms, ss, 0.9)
    b = studentized_interval(m, 1.7 * s, ms, 1.7 * ss, 0.9)
    assert (a.low, a.high) == pytest.approx((b.low, b.high))
    assert tost_p_studentized(m, s, ms, ss, 0.02) == pytest.approx(
        tost_p_studentized(m, 1.7 * s, ms, 1.7 * ss, 0.02)
    )


@pytest.mark.parametrize("shift", [-0.03, -0.01, 0.0, 0.004, 0.012, 0.03])
@pytest.mark.parametrize("alpha", [0.05, 0.025, 0.05 / 3])
def test_tost_duality(shift, alpha):
    """I-I6-I-I8: p < alpha  <=>  the (1 - 2 alpha) interval lies inside (-delta, +delta)."""
    g = np.random.default_rng(11)
    d = g.normal(shift, 0.06, 400)
    draws = bootstrap_draws(cluster_sums(d, None, np.arange(400)), draw_indices(g, 400, 4000))
    m, s, ms, ss = draws.m_hat[0], draws.se_hat[0], draws.rstar[:, 0], draws.sestar[:, 0]
    delta = 0.01
    lo, hi = percentile_interval(ms, 1 - 2 * alpha)
    p = tost_p_percentile(ms, delta)
    if min(abs(lo + delta), abs(hi - delta)) > 2e-4:  # away from interpolation boundaries
        assert (p < alpha) == (lo > -delta and hi < delta)
    si = studentized_interval(m, s, ms, ss, 1 - 2 * alpha)
    ps = tost_p_studentized(m, s, ms, ss, delta)
    if min(abs(si.low + delta), abs(si.high - delta)) > 2e-4:
        assert (ps < alpha) == (si.low > -delta and si.high < delta)


def test_level_and_delta_validation():
    with pytest.raises(StatsError):
        percentile_interval(np.ones(5), 1.5)
    with pytest.raises(StatsError):
        tost_p_percentile(np.ones(5), 0.0)
    with pytest.raises(StatsError):
        studentized_interval(0.0, 0.0, np.ones(3), np.ones(3), 0.9)  # degenerate -> caller's job
