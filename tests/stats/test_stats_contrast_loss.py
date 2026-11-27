"""M2 paired contrast (the F8 row) and loss contrasts (spec §2.5, §2.6)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.stats.contrast import DEGENERATE_VERDICT, paired_contrast, paired_intervals
from vlsft.stats.errors import StatsError
from vlsft.stats.loss import loss_differences, token_loss

METRICS = ("rougeL_f1", "radgraph_partial", "green_sig_count")
MARGINS = {"rougeL_f1": 0.01, "radgraph_partial": 0.01, "green_sig_count": 0.05}


def _data(n=300, seed=0, shift=0.0):
    g = np.random.default_rng(seed)
    a = {m: g.uniform(0, 1, n) for m in METRICS}
    b = {m: a[m] - g.normal(shift, 0.02, n) * (g.uniform(size=n) < 0.5) for m in METRICS}
    clusters = np.repeat(np.arange(n // 3), 3)
    return a, b, clusters


def _run(a, b, clusters, **kw):
    args = {
        "clusters": clusters,
        "margins": MARGINS,
        "alpha": 0.05,
        "ci_level": 0.95,
        "ci_method": "percentile",
        "tost_methods": ("studentized", "percentile"),
        "n_boot": 2000,
        "n_perm": 10000,
        "perm_batch": 10000,
        "rng_boot": np.random.default_rng(1),
        "rng_perm": np.random.default_rng(2),
    }
    args.update(kw)
    return paired_contrast(a, b, **args)


def test_row_contents_and_direction():
    """I-C1, I-C4, I-C5: delta = a - b; tie rate on unrounded scores; settings recorded."""
    a, b, cl = _data()
    res = _run(a, b, cl)
    for m in METRICS:
        row = res.rows[m]
        d = np.asarray(a[m]) - np.asarray(b[m])
        assert row.mean_delta == pytest.approx(d.mean())
        assert row.tie_rate == pytest.approx(np.mean(d == 0))
        assert row.ci[0] < row.mean_delta < row.ci[1]
        assert row.n_boot == 2000 and row.n_perm == 10000
        assert row.tost_verdict in {
            "equivalent",
            "undetermined_method_disagreement",
            "not_shown_equivalent",
            "not_tested_holm_stopped",
            "untrusted_not_rejected",
        }


def test_superiority_uses_permutation_p_with_holm():
    """I-C2, I-C3: a clear shift is rejected by the permutation p under Holm over 3."""
    a, b, cl = _data(shift=0.05)
    res = _run(a, b, cl)
    assert all(res.rows[m].superiority_rejected for m in METRICS)
    assert res.rows["rougeL_f1"].p_perm < 0.05 / 3


def test_explicit_methods_required():
    """I-I9: only the decided methods, passed explicitly."""
    a, b, cl = _data()
    with pytest.raises(StatsError):
        _run(a, b, cl, ci_method="bca")
    with pytest.raises(StatsError):
        _run(a, b, cl, tost_methods=("percentile",))


def test_identical_delta_is_degenerate_undetermined():
    """I-I5 / D-209 (C+): delta = c in every complete case -> verdict degenerate_undetermined,
    both TOST p := 1, intervals [c, c]; sign-flip p = 1 when c = 0; other metrics unaffected."""
    a, b, cl = _data()
    base = _run(a, b, cl)
    b = dict(b)
    b["rougeL_f1"] = np.asarray(a["rougeL_f1"]).copy()
    res = _run(a, b, cl)
    row = res.rows["rougeL_f1"]
    assert row.degenerate and row.tost_verdict == DEGENERATE_VERDICT
    assert row.tost_p == {"studentized": 1.0, "percentile": 1.0}
    assert row.tost_interval == {"studentized": (0.0, 0.0), "percentile": (0.0, 0.0)}
    assert row.p_perm == 1.0 and not row.superiority_rejected
    assert "all" in row.degenerate_note and "D-209" in row.degenerate_note
    for m in METRICS:
        if m != "rougeL_f1":
            assert not res.rows[m].degenerate
            assert res.rows[m].tost_p == base.rows[m].tost_p


def test_untrusted_metric_not_rejected():
    """I-H7 through the contrast API."""
    a, b, cl = _data(shift=0.05)
    res = _run(a, b, cl, trusted={"green_sig_count": False})
    assert not res.rows["green_sig_count"].superiority_rejected


def test_same_seed_same_result():
    a, b, cl = _data()
    r1, r2 = _run(a, b, cl), _run(a, b, cl)
    assert r1.rows["radgraph_partial"].ci == r2.rows["radgraph_partial"].ci
    assert r1.rows["radgraph_partial"].p_perm == r2.rows["radgraph_partial"].p_perm


def test_paired_intervals_generic():
    a, b, cl = _data()
    out = paired_intervals(
        a, b, clusters=cl, n_resamples=2000, level=0.95, rng=np.random.default_rng(0)
    )
    assert out["rougeL_f1"].mean_delta == pytest.approx(np.mean(a["rougeL_f1"] - b["rougeL_f1"]))


def test_token_loss_is_ratio_of_sums():
    """I-L1."""
    nll = np.array([2.0, 10.0])
    tok = np.array([1, 9])
    assert token_loss(nll, tok) == pytest.approx(12 / 10)
    assert token_loss(nll, tok) != pytest.approx(np.mean(nll / tok))
    with pytest.raises(StatsError):
        token_loss(np.array([1.0, np.nan]), tok)
    with pytest.raises(StatsError):
        token_loss(nll, np.array([1, 0]))


def test_loss_differences_shared_draws():
    """I-L2, I-L3: point = L(x) - L(y); every pair uses the same drawn clusters."""
    g = np.random.default_rng(3)
    tok = g.integers(5, 40, 200)
    series = {
        lr: (g.gamma(2.0, 0.5 + 0.1 * i, 200) * tok, tok) for i, lr in enumerate((5e-5, 1e-4, 2e-4))
    }
    out = loss_differences(
        series,
        [(5e-5, 1e-4), (1e-4, 2e-4), (5e-5, 2e-4)],
        clusters=np.arange(200),
        n_resamples=2000,
        level=0.95,
        rng=np.random.default_rng(1),
    )
    d = out[(5e-5, 1e-4)]
    assert d.point == pytest.approx(token_loss(*series[5e-5]) - token_loss(*series[1e-4]))
    assert d.low < d.point < d.high
    # shared draws: the resampled differences are additive across pairs
    np.testing.assert_allclose(
        out[(5e-5, 1e-4)].draws + out[(1e-4, 2e-4)].draws, out[(5e-5, 2e-4)].draws
    )
