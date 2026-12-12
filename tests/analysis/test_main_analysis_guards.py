"""Regression tests for single-cluster guards, D-102/D-118 subgroups, and D-255 clean pairs."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from vlsft.analysis import agreement as AGR
from vlsft.analysis import main as M
from vlsft.analysis import views as V
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import BT, IMAGE, NO_IMAGE
from vlsft.analysis.typei import family_indices
from vlsft.stats.errors import StatsError
from vlsft.stats.permutation import group_sign_flip

SEEDS = [1000, 2000, 3000, 4000, 5000]


def test_group_sign_flip_rejects_single_group_with_stats_error() -> None:
    with pytest.raises(StatsError, match="at least 2 groups"):
        group_sign_flip(np.array([0.42]), 25, 1000, np.random.default_rng(0), batch=500)


def test_paired_test_rejects_single_active_group_with_stats_error() -> None:
    # 20 cases in group 0 (like big_group=True), 10 NaN cases in groups 1..10
    dbar = np.array([0.05] * 20 + [np.nan] * 10, dtype=float)
    groups = np.array([0] * 20 + list(range(1, 11)), dtype=np.int64)
    idx = family_indices(np.random.default_rng(1), 11, 1000)
    with pytest.raises(StatsError, match="at least 2 active groups"):
        V.paired_test(dbar, groups, idx, np.random.default_rng(2), 1000, batch=500)


def test_group_boot_and_flip_handles_single_cluster_cleanly() -> None:
    vals = np.array([0.1, 0.2, 0.15, 0.05, 0.12], dtype=float)
    groups = np.zeros(5, dtype=np.int64)
    res = M._group_boot_and_flip(
        vals,
        groups,
        n_boot=1000,
        n_perm=1000,
        perm_batch=500,
        rng_boot=np.random.default_rng(1),
        rng_perm=np.random.default_rng(2),
    )
    assert res["insufficient_groups"] is True
    assert res["n"] == 5 and res["n_groups"] == 1
    assert res["ci95"] is None and res["p"] is None


def test_agreement_no_runtime_warning_on_all_nan_case() -> None:
    n = 12
    deltas = {
        "rougeL_f1": np.full((n, 5), 0.05, dtype=float),
        "radgraph_partial": np.full((n, 5), 0.04, dtype=float),
        "green_sig_count": np.full((n, 5), 1.0, dtype=float),
    }
    deltas["green_sig_count"][0, :] = np.nan  # persistent parse failure in all 5 seeds
    same = np.zeros((n, 5), dtype=float)
    idx = family_indices(np.random.default_rng(0), n, 1000)
    eps = dict.fromkeys(deltas, 0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = AGR.agreement(deltas, same, eps, np.arange(n), idx)
    empty_warns = [w for w in caught if "Mean of empty slice" in str(w.message)]
    assert not empty_warns
    assert out["spearman_changed_cases"]["rougeL_f1|green_sig_count"]["n"] == n - 1


def test_subgroup_analysis_handles_single_cluster_big_group_and_d102_d118() -> None:
    # Build 80 cases:
    # - 0..24: 25 normal cases ALL in group 0 (big_group=True, dup_stratum="multi", clean_normal)
    # - 25..36: 12 normal multi cases in 6 groups (big_group=False, clean_normal)
    # - 37..49: 13 normal singleton cases (no_acute_coded)
    # - 50..59: 10 normal singleton cases (unknown = D-102 untested bin)
    # - 60..69: 10 abnormal multi cases in 5 groups (D-118 counts only)
    # - 70..79: 10 abnormal singleton cases (abnormal_ref)
    n = 80
    groups = (
        [0] * 25
        + [1 + (i // 2) for i in range(12)]
        + [100 + i for i in range(13)]
        + [200 + i for i in range(10)]
        + [300 + (i // 2) for i in range(10)]
        + [400 + i for i in range(10)]
    )
    label_normal = [True] * 60 + [False] * 20
    big_group = [True] * 25 + [False] * 55
    dup_stratum = ["multi"] * 37 + ["singleton"] * 23 + ["multi"] * 10 + ["singleton"] * 10
    mesh_stratum = (
        ["clean_normal"] * 37 + ["no_acute_coded"] * 13 + ["unknown"] * 10 + ["abnormal_ref"] * 20
    )
    cases = make_cases(
        groups,
        label_normal=label_normal,
        mesh_stratum=mesh_stratum,
        dup_stratum=dup_stratum,
        big_group=big_group,
    )
    rng = np.random.default_rng(7)
    base = rng.uniform(0.3, 0.7, (n, 5))
    t = make_table(
        cases,
        SEEDS,
        {
            IMAGE: {
                "rougeL_f1": base + 0.02,
                "radgraph_partial": base + 0.01,
                "green_sig_count": np.ones((n, 5)),
            },
            NO_IMAGE: {
                "rougeL_f1": base,
                "radgraph_partial": base,
                "green_sig_count": np.ones((n, 5)) * 1.1,
            },
            BT: {
                "rougeL_f1": base + 0.019,
                "radgraph_partial": base + 0.011,
                "green_sig_count": np.ones((n, 5)) * 1.0,
            },
        },
    )
    idx = family_indices(np.random.default_rng(3), cases.n_groups, 1000)
    out = M._subgroup_analysis(t, idx, idx, np.random.default_rng(4), n_perm=1000, perm_batch=500)
    ti_tested = out["type_i"]["tested_bh_q10"]
    ti_desc = out["type_i"]["descriptive_untested"]
    # Single-cluster big_group, D-102 unknown, and D-118 abnormal_multi stay outside BH
    assert "big_group=True" not in ti_tested
    assert "mesh_stratum=unknown" not in ti_tested
    assert "abnormal_multi" not in ti_tested
    assert ti_desc["big_group=True"]["n_cases"] == 25
    assert ti_desc["big_group=True"]["n_groups"] == 1
    assert ti_desc["mesh_stratum=unknown"]["n_cases"] == 10
    assert ti_desc["abnormal_multi"]["n_cases"] == 10
    # Valid multi-group strata are tested with BH q=0.10
    for key in (
        "label_normal=True",
        "label_normal=False",
        "mesh_stratum=clean_normal",
        "mesh_stratum=no_acute_coded",
        "mesh_stratum=abnormal_ref",
        "normal_multi",
        "normal_singleton",
        "normal_multi_no_big_group",
        "no_big_group",
    ):
        assert key in ti_tested
        assert "bh_adjusted" in ti_tested[key]["rougeL_f1"]
