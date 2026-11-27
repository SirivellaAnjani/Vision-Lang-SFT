"""M2 config wrappers: keys read from the config, seeds only via vlsft.seeds.stream (D-158)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import leaf, minimal_arm, minimal_base
from vlsft.config import MissingValueError, load_config
from vlsft.seeds import USE_INDEX, SeedError
from vlsft.stats import params
from vlsft.stats.errors import StatsError

N = 120
TOK = np.random.default_rng(3).integers(5, 30, N)


def _base():
    base = minimal_base()
    base["analysis"] = {
        "alpha": leaf(0.05),
        "margins": {"primary": leaf({"m1": 0.01, "m2": 0.01})},
    }
    base["stats"] = {
        "ci_method": leaf("percentile"),
        "ci_level": leaf(0.95),
        "bootstrap_resamples": leaf(2000),
        "tost_methods": leaf(["studentized", "percentile"]),
        "resample_unit": leaf("duplicate_group"),
        "permutation_resamples": leaf(10000),
        "identical_delta_verdict": leaf(params.IDENTICAL_DELTA_RULE),
    }
    base["lrcheck"] = {
        "grid": leaf([5.0e-5, 1.0e-4, 2.0e-4]),
        "default_lr": leaf(1.0e-4),
        "edge_values": leaf({"above": 4.0e-4, "below": 2.5e-5}),
        "compare_resamples": leaf(2000),
        "compare_ci_level": leaf(0.95),
        "resample_unit": leaf("duplicate_group"),
        "no_learning_epoch": leaf(1),
        "step_down_flag": leaf("rising_ma"),
        "step_down_max": leaf(2),
        # Ask 2 (D-201-D-205): the rules the code implements
        **{k.split(".")[1]: leaf(v) for k, v in params.IMPLEMENTED_GAP_RULES.items()},
    }
    base["ceiling_hit"] = {
        "resamples": leaf(2000),
        "ci_level": leaf(0.95),
        "comparator_epoch": leaf("final_minus_1"),
        "resample_unit": leaf("case"),
    }
    base["shadow"] = {
        "patience": leaf([1, 2, 4]),
        "threshold": leaf(0.0),
        "monitor_metrics": leaf("???", "open"),
        "monitor_resamples": leaf("???", "open"),
        "loss_gap_resamples": leaf("???", "open"),
        "ci_level": leaf("???", "open"),
        "monitor_resample_unit": leaf("???", "open"),
    }
    return base


@pytest.fixture
def cfg(write_cfg):
    return load_config(*write_cfg(_base(), minimal_arm()), stage="pilot", pilot=True)


def _lr_runs():
    from vlsft.stats.lrcheck import LRRun

    g = np.random.default_rng(1)
    base = g.gamma(4.0, 0.25, N)
    runs = []
    for lr, level in ((5e-5, 1.2), (1e-4, 1.1), (2e-4, 0.8)):
        curve = [level + 0.3, level, level + 0.05]
        nll = np.stack([base * c * TOK for c in curve])
        runs.append(
            LRRun(
                lr=lr,
                epochs=(0.5, 1.0, 1.5),
                nll=nll,
                tok=np.stack([TOK] * 3),
                step0_loss=5.0,
                flags=frozenset(),
            )
        )
    return runs


def test_lr_check_wrapper_reads_keys_and_named_stream(cfg):
    groups = np.repeat(np.arange(N // 4), 4)
    d = params.lr_check(
        cfg,
        _lr_runs(),
        seed_gap=None,
        extended_by_this_arm=False,
        group_ids=groups,
        case_ids=np.arange(N),
    )
    assert d.chosen_lr == 2e-4
    assert cfg.seed_uses == {"bootstrap": {"lr_check"}}
    assert "lrcheck.resample_unit" in cfg.keys_read
    assert set(d.report_only) == set(d.comparisons)  # D-163: case interval beside the group one


def test_lr_check_wrapper_is_reproducible(cfg, write_cfg):
    cfg2 = load_config(*write_cfg(_base(), minimal_arm()), stage="pilot", pilot=True)
    groups = np.repeat(np.arange(N // 4), 4)
    a = params.lr_check(
        cfg,
        _lr_runs(),
        seed_gap=None,
        extended_by_this_arm=False,
        group_ids=groups,
        case_ids=np.arange(N),
    )
    b = params.lr_check(
        cfg2,
        _lr_runs(),
        seed_gap=None,
        extended_by_this_arm=False,
        group_ids=groups,
        case_ids=np.arange(N),
    )
    assert a.comparisons == b.comparisons


def test_final_contrast_wrapper_streams(cfg):
    g = np.random.default_rng(0)
    a = {"m1": g.uniform(size=N), "m2": g.uniform(size=N)}
    b = {m: v - g.normal(0, 0.02, N) for m, v in a.items()}
    res = params.final_contrast(cfg, a, b, group_ids=np.repeat(np.arange(N // 3), 3))
    assert cfg.seed_uses == {
        "bootstrap": {"final_intervals"},
        "permutation": {"sign_flip_confirmatory"},
    }
    assert set(res.rows) == {"m1", "m2"}


def test_shadow_wrapper_waits_on_p2_and_g7(cfg):
    """The shadow use is in code/ main (5f1a6a0) but not in this branch; its settings are ???."""
    expected = MissingValueError if "shadow_check" in USE_INDEX["bootstrap"] else SeedError
    with pytest.raises(expected):
        params.shadow_check(
            cfg,
            curve=[1.0, 0.9, 1.1],
            monitor={},
            val_losses={},
            group_ids=np.arange(N),
            case_ids=np.arange(N),
        )


def test_gap_rules_must_be_the_implemented_ones(cfg, write_cfg):
    """Ask 2: a gap key naming another rule than the code applies refuses (D-201-D-205)."""
    params.check_gap_rules(cfg)
    base = _base()
    base["lrcheck"]["single_survivor"] = leaf("take_and_extend")
    other = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    with pytest.raises(StatsError, match="implements"):
        params.check_gap_rules(other)
