"""Regression tests for the M2 S4 review findings (research/code_reviews/M2.md)."""

from __future__ import annotations

import numpy as np
import pytest
from test_stats_params import _base, _lr_runs

from conftest import leaf, minimal_arm
from vlsft import seeds
from vlsft.config import load_config
from vlsft.stats import params
from vlsft.stats.ceiling import CeilingRun, ceiling_hit
from vlsft.stats.contrast import paired_contrast
from vlsft.stats.errors import StatsError
from vlsft.stats.lrcheck import LRRun, choose_lr
from vlsft.stats.multiplicity import holm_tost

N = 240
GRID = (5e-5, 1e-4, 2e-4)
EDGES = {"above": 4e-4, "below": 2.5e-5}
TOK = np.random.default_rng(99).integers(5, 30, N)


def _contrast(a, b, clusters, **kw):
    args = {
        "clusters": clusters,
        "margins": dict.fromkeys(a, 0.01),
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


# --- F-2 / F-8: degenerate data judged on the cases


@pytest.mark.parametrize("seed", range(30))
def test_constant_nonzero_delta_in_multi_case_groups_is_degenerate(seed):
    """F-2 with D-209 (C+): a - b == 0.1 up to float rounding in every case -> degenerate."""
    g = np.random.default_rng(seed)
    sizes = g.integers(1, 7, 50)
    cl = np.repeat(np.arange(50), sizes)
    b = g.uniform(size=cl.size)
    row = _contrast({"m": b + 0.1}, {"m": b}, cl).rows["m"]
    assert row.degenerate and row.tost_verdict == "degenerate_undetermined"
    assert row.tost_p == {"studentized": 1.0, "percentile": 1.0}
    assert row.mean_delta == pytest.approx(0.1)


def test_equal_group_means_with_different_cases_is_a_clear_error():
    """F-8: groups {0, 2}, {1}, {1, 1}: equal cluster means, cases differ."""
    a = np.array([0.0, 2.0, 1.0, 1.0, 1.0])
    with pytest.raises(StatsError, match="group means"):
        _contrast({"m": a}, {"m": np.zeros(5)}, [0, 0, 1, 2, 2])


# --- F-3, F-4, F-6, F-14, F-15: LR rule


def _run(lr, level, *, flags=(), noise_seed=None, sd=0.0, epoch1=None):
    g = np.random.default_rng(1 if noise_seed is None else noise_seed)
    base = g.gamma(4.0, 0.25, N) + sd * g.normal(size=N)
    base = np.clip(base, 1e-3, None) * level / np.average(np.clip(base, 1e-3, None), weights=TOK)
    curve = [1.3, 1.0 if epoch1 is None else epoch1 / level, 1.05]
    nll = np.stack([base * c * TOK for c in curve])
    return LRRun(
        lr=lr,
        epochs=(0.5, 1.0, 1.5),
        nll=nll,
        tok=np.stack([TOK] * 3),
        step0_loss=5.0,
        flags=frozenset(flags),
    )


def _choose(runs, **kw):
    args = {
        "default_lr": 1e-4,
        "edge_values": EDGES,
        "original_grid": GRID,
        "seed_gap": None,
        "clusters": np.arange(N),
        "report_clusters": None,
        "n_resamples": 2000,
        "level": 0.95,
        "rng": np.random.default_rng(0),
        "no_learning_epoch": 1.0,
        "step_down_flag": "rising_ma",
        "step_down_max": 2,
        "extended_by_this_arm": False,
    }
    args.update(kw)
    return choose_lr(runs, **args)


def test_independent_noise_no_winner_and_winner():
    """F-4: per-LR noise drawn independently, so intervals straddle 0 when levels are close."""
    close = [_run(lr, 1.0 + 0.001 * i, noise_seed=10 + i, sd=0.5) for i, lr in enumerate(GRID)]
    d = _choose(close)
    assert d.reason == "default"
    lo, hi = d.comparisons[(5e-5, 1e-4)][1:3]
    assert lo < 0 < hi
    far = [
        _run(lr, lvl, noise_seed=10 + i, sd=0.5)
        for i, (lr, lvl) in enumerate(zip(GRID, (1.3, 1.2, 0.8), strict=True))
    ]
    assert _choose(far).chosen_lr == 2e-4


def test_edge_extension_lost_but_original_still_clearly_best():
    """F-3: rule 6 takes 2e-4 on the extended grid; a note records that the extension lost."""
    runs = [_run(5e-5, 1.3), _run(1e-4, 1.2), _run(2e-4, 0.8), _run(4e-4, 1.0)]
    d = _choose(runs, extended_by_this_arm=True)
    assert d.chosen_lr == 2e-4 and d.reason == "rule6_winner" and d.extend_edge is None
    assert any("edge extension lost" in n for n in d.notes)


def test_chain_ending_flagged_keeps_the_default_by_rule_t():
    """F-6 superseded by D-204: a chain ending flagged with nothing lower keeps the default."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4)
    flagged = {2.5e-5, 5e-5, 1e-4}
    runs = [_run(lr, 1.0, flags=("rising_ma",) if lr in flagged else ()) for lr in lrs]
    d = _choose(runs)
    assert (d.chosen_lr, d.reason) == (1e-4, "default")


def test_nan_curve_vetoed_as_nan_inf():
    """F-14."""
    runs = [_run(5e-5, 1.0), _run(1e-4, 1.0), _run(2e-4, 1.0, epoch1=float("nan"))]
    assert _choose(runs).vetoed == {2e-4: "nan_inf"}


def test_epochs_must_be_positive():
    """F-15: step 0 is passed separately."""
    r = _run(1e-4, 1.0)
    bad = LRRun(
        lr=1e-4, epochs=(0.0, 1.0, 1.5), nll=r.nll, tok=r.tok, step0_loss=5.0, flags=frozenset()
    )
    with pytest.raises(StatsError):
        _choose([_run(5e-5, 1.0), bad, _run(2e-4, 1.0)])


# --- F-5: D-163's unit mapping


def test_unit_mapping_lr_group_d111_case(write_cfg, monkeypatch):
    cfg = load_config(*write_cfg(_base(), minimal_arm()), stage="pilot", pilot=True)
    seen = {}

    def spy_lr(_runs, **kw):
        seen["lr"] = (kw["clusters"], kw["report_clusters"])
        raise RuntimeError("stop")

    def spy_ceiling(_runs, **kw):
        seen["ceiling"] = (kw["clusters"], kw["report_clusters"])
        raise RuntimeError("stop")

    monkeypatch.setattr(params, "choose_lr", spy_lr)
    monkeypatch.setattr(params, "ceiling_hit", spy_ceiling)
    groups, cases = np.repeat(np.arange(30), 4), np.arange(120)
    with pytest.raises(RuntimeError):
        params.lr_check(
            cfg,
            _lr_runs(),
            seed_gap=None,
            extended_by_this_arm=False,
            group_ids=groups,
            case_ids=cases,
        )
    with pytest.raises(RuntimeError):
        params.ceiling_check(cfg, {}, ceiling_epoch=5.0, group_ids=groups, case_ids=cases)
    assert seen["lr"][0] is groups and seen["lr"][1] is cases  # D-163 item 3
    assert seen["ceiling"][0] is cases and seen["ceiling"][1] is groups  # D-163 item 4


# --- F-7: untrusted after trusted on ties


def test_untrusted_tie_does_not_mislabel_trusted():
    fam = [
        {"studentized": 0.001, "percentile": 0.001},
        {"studentized": 0.001, "percentile": 0.001},  # untrusted -> key 1.0
        {"studentized": 1.0, "percentile": 1.0},  # trusted, key 1.0
    ]
    v = holm_tost(fam, 0.05, method="holm", trusted=[True, False, True])
    assert v[2].verdict == "not_shown_equivalent"
    assert v[1].verdict == "untrusted_not_rejected"


# --- F-9, F-12: provenance, borderline flag, trusted typo


def test_provenance_and_borderline(write_cfg):
    cfg = load_config(*write_cfg(_base(), minimal_arm()), stage="pilot", pilot=True)
    g = np.random.default_rng(0)
    a = {"m1": g.uniform(size=120), "m2": g.uniform(size=120)}
    b = {m: v - g.normal(0, 0.02, 120) for m, v in a.items()}
    res = params.final_contrast(cfg, a, b, group_ids=np.repeat(np.arange(40), 3))
    assert res.provenance["seed_uses"] == {
        "bootstrap": "final_intervals",
        "permutation": "sign_flip_confirmatory",
    }
    assert res.provenance["scipy"] == "1.17.1"
    assert isinstance(res.rows["m1"].p_perm_borderline, bool)


def test_trusted_typo_raises():
    g = np.random.default_rng(0)
    a = {"m": g.uniform(size=60)}
    with pytest.raises(StatsError, match="unknown metrics"):
        _contrast(a, {"m": a["m"] - 0.01 * g.normal(size=60)}, np.arange(60), trusted={"mm": False})


# --- F-13: NaN in a ceiling curve


def test_ceiling_nan_curve_raises():
    tok = np.stack([TOK[:50]] * 4)
    nll = np.ones((4, 50)) * tok
    nll[1, 0] = np.nan
    run = CeilingRun(epochs=(3.5, 4.0, 4.5, 5.0), nll=nll, tok=tok)
    ok = CeilingRun(epochs=(3.5, 4.0, 4.5, 5.0), nll=np.ones((4, 50)) * tok, tok=tok)
    with pytest.raises(StatsError, match="non-finite"):
        ceiling_hit(
            {9000: run, 8000: ok},
            ceiling_epoch=5.0,
            comparator_offset=1.0,
            clusters=np.arange(50),
            report_clusters=None,
            n_resamples=2000,
            level=0.95,
            rng=np.random.default_rng(0),
        )


# --- F-1: the shadow wrapper works end to end once P2 and G7 land


def test_shadow_wrapper_end_to_end(write_cfg, monkeypatch):
    base = _base()
    base["shadow"].update(
        monitor_metrics=leaf(["rougeL_f1"], "candidate"),
        monitor_resamples=leaf(10000, "candidate"),
        loss_gap_resamples=leaf(2000, "candidate"),
        ci_level=leaf(0.95, "candidate"),
        monitor_resample_unit=leaf("case", "candidate"),
    )
    uses = {p: dict(u) for p, u in seeds.USE_INDEX.items()}
    uses["bootstrap"].setdefault("shadow_check", 4)  # P2, applied in code/ main (5f1a6a0)
    monkeypatch.setattr(seeds, "USE_INDEX", uses)
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    g = np.random.default_rng(3)
    curve = [2.0, 1.5, 1.6, 1.7, 1.8, 1.4]
    monitor = {i: {"rougeL_f1": g.uniform(size=64)} for i in range(6)}
    tok = g.integers(5, 30, N)
    val = {i: (g.gamma(2.0, 0.5, N) * tok, tok) for i in range(6)}
    out = params.shadow_check(
        cfg,
        curve=curve,
        monitor=monitor,
        val_losses=val,
        group_ids=np.repeat(np.arange(N // 4), 4),
        case_ids=np.arange(N),
    )
    assert set(out["comparisons"]) == {1, 2}
    gap = out["comparisons"][1]["val_loss_gap"]
    assert set(gap) == {"decider", "report_only"}
