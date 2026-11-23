"""M2 LR-check comparison rule (spec §2.7; guide §4; D-057, D-067, D-087, D-098, D-163)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.stats.errors import LRCheckBug, NeedsDecision
from vlsft.stats.lrcheck import LRRun, choose_lr

GRID = (5e-5, 1e-4, 2e-4)
EDGES = {"above": 4e-4, "below": 2.5e-5}
N = 240
EPOCHS = (0.5, 1.0, 1.5, 2.0)
TOK = np.random.default_rng(99).integers(5, 30, N)


def _run(lr, level, *, flags=(), step0=5.0, epoch1=None, noise=0.0, seed=0):
    """A run whose per-case NLL gives token-averaged loss ~ `level` at its best checkpoint."""
    g = np.random.default_rng(seed)
    base = g.gamma(4.0, level / 4.0, N) + noise * g.normal(size=N)
    curve = [level + 0.3, level if epoch1 is None else epoch1, level + 0.05, level + 0.1]
    nll = np.stack([np.clip(base * c / level, 1e-6, None) * TOK for c in curve])
    tok = np.stack([TOK] * len(curve))
    return LRRun(lr=lr, epochs=EPOCHS, nll=nll, tok=tok, step0_loss=step0, flags=frozenset(flags))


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


def _same(level=1.0):
    """Three LRs with the same per-case losses (no value clearly better)."""
    return [_run(lr, level, seed=1) for lr in GRID]


def test_clear_winner_takes_it_and_extends_edge():
    runs = [_run(5e-5, 1.2, seed=1), _run(1e-4, 1.1, seed=1), _run(2e-4, 0.8, seed=1)]
    d = _choose(runs)
    assert d.chosen_lr == 2e-4 and d.reason == "rule6_winner"
    assert d.extend_edge == 4e-4  # I-LR9


def test_no_clear_winner_keeps_default():
    d = _choose(_same())
    assert d.chosen_lr == 1e-4 and d.reason == "default"
    assert d.extend_edge is None
    assert any("case noise only" in n for n in d.notes)  # I-LR6 without seed gap


def test_best_checkpoint_ties_go_to_earlier():
    """I-LR2: two checkpoints with equal loss -> the earlier one."""
    r = _run(1e-4, 1.0, seed=1)
    nll = r.nll.copy()
    nll[2] = nll[1]
    r2 = LRRun(lr=r.lr, epochs=r.epochs, nll=nll, tok=r.tok, step0_loss=r.step0_loss, flags=r.flags)
    d = _choose([_run(5e-5, 1.0, seed=1), r2, _run(2e-4, 1.0, seed=1)])
    assert d.best[1e-4][0] == 1.0


def test_nan_veto_and_no_learning_veto():
    """I-LR3."""
    runs = [
        _run(5e-5, 1.0, seed=1, epoch1=6.0),  # epoch-1 loss not below step 0 (5.0)
        _run(1e-4, 1.0, seed=1),
        _run(2e-4, 1.0, seed=1),
    ]
    assert _choose(runs).vetoed == {5e-5: "no_learning"}
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1),
        _run(2e-4, 0.5, seed=1, flags=("nan_inf",)),
    ]
    d = _choose(runs)
    assert d.vetoed == {2e-4: "nan_inf"}
    assert d.chosen_lr == 1e-4


def test_all_vetoed_is_a_bug():
    runs = [_run(lr, 1.0, seed=1, flags=("nan_inf",)) for lr in GRID]
    with pytest.raises(LRCheckBug):
        _choose(runs)


def test_flags_never_veto():
    """I-LR4."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("clip_gt_50", "spike")),
        _run(1e-4, 1.0, seed=1),
        _run(2e-4, 1.0, seed=1),
    ]
    assert _choose(runs).vetoed == {}


def test_seed_gap_blocks_a_win():
    """I-LR6: interval below 0 but the gap is not larger than the seed gap."""
    runs = [_run(5e-5, 1.2, seed=1), _run(1e-4, 1.1, seed=1), _run(2e-4, 1.0, seed=1)]
    d = _choose(runs, seed_gap=0.5)
    assert d.chosen_lr == 1e-4 and d.reason == "default"


def test_flagged_rule6_winner_stays():
    """I-LR8, D-098 literal (spec §4.3): a rule-6 winner is clearly better than the next lower."""
    runs = [
        _run(5e-5, 1.2, seed=1),
        _run(1e-4, 1.1, seed=1),
        _run(2e-4, 0.8, seed=1, flags=("rising_ma",)),
    ]
    d = _choose(runs)
    assert d.chosen_lr == 2e-4
    assert d.step_downs == []


def test_flagged_default_steps_down():
    """I-LR8: a flagged default moves to 5e-5 unless clearly better than it."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1, flags=("rising_ma",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert d.chosen_lr == 5e-5 and d.reason == "step_down"
    assert d.extend_edge is None


def test_flagged_default_clearly_better_than_lower_stays():
    runs = [
        _run(5e-5, 1.3, seed=1),
        _run(1e-4, 1.0, seed=1, flags=("rising_ma",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert d.chosen_lr == 1e-4


def test_flagged_default_no_lower_value_kept():
    """Literal D-098 at step 0: no lower value -> the flagged LR is kept and noted."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("nan_inf",)),
        _run(1e-4, 1.0, seed=1, flags=("rising_ma",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert d.chosen_lr == 1e-4
    assert any("flagged LR kept" in n for n in d.notes)


def test_flagged_chain_ending_flagged_needs_decision():
    """G4a: after a step, the chain ends on a flagged value with no lower value."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("rising_ma",)),
        _run(1e-4, 1.0, seed=1, flags=("rising_ma",)),
        _run(2e-4, 1.0, seed=1),
    ]
    with pytest.raises(NeedsDecision) as e:
        _choose(runs)
    assert e.value.key == "lrcheck.step_down_no_unflagged_lower"


def test_extended_grid_two_step_cap_needs_decision():
    """G4b on a 5-value grid (extension run in every arm): two flagged steps, cap reached."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4)
    flags = {5e-5: ("rising_ma",), 1e-4: ("rising_ma",)}
    runs = [_run(lr, 1.0, seed=1, flags=flags.get(lr, ())) for lr in lrs]
    runs[0] = _run(2.5e-5, 1.0, seed=1, flags=("rising_ma",))
    with pytest.raises(NeedsDecision) as e:
        _choose(runs)
    assert e.value.key in {
        "lrcheck.step_down_no_unflagged_lower",
        "lrcheck.step_down_extended_grid",
    }


def test_flagged_default_two_steps_on_extended_grid():
    """Spec §4.3 caveat: two step-downs are possible on an extended grid."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4)
    flags = {5e-5: ("rising_ma",), 1e-4: ("rising_ma",)}
    runs = [_run(lr, 1.0, seed=1, flags=flags.get(lr, ())) for lr in lrs]
    d = _choose(runs)
    assert d.chosen_lr == 2.5e-5
    assert len(d.step_downs) == 2


def test_vetoed_default_without_winner_needs_decision():
    """G1."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
    ]
    with pytest.raises(NeedsDecision) as e:
        _choose(runs)
    assert e.value.key == "lrcheck.vetoed_default"


def test_single_survivor_needs_decision_and_never_extends():
    """G2 / I-LR9: no extend_edge without a comparison."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("nan_inf",)),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
    ]
    with pytest.raises(NeedsDecision) as e:
        _choose(runs)
    assert e.value.key == "lrcheck.single_survivor"


def test_edge_value_wins_again_is_a_limitation():
    runs = [
        _run(5e-5, 1.3, seed=1),
        _run(1e-4, 1.2, seed=1),
        _run(2e-4, 1.0, seed=1),
        _run(4e-4, 0.7, seed=1),
    ]
    d = _choose(runs, extended_by_this_arm=True)
    assert d.chosen_lr == 4e-4 and d.extend_edge is None
    assert any("limitation" in n for n in d.notes)


def test_edge_value_loses_needs_decision():
    """G3: this arm's edge win was extended and no value is clearly best now."""
    runs = [
        _run(5e-5, 1.2, seed=1),
        _run(1e-4, 1.1, seed=1),
        _run(2e-4, 1.0, seed=1),
        _run(4e-4, 1.0, seed=1),
    ]
    with pytest.raises(NeedsDecision) as e:
        _choose(runs, extended_by_this_arm=True)
    assert e.value.key == "lrcheck.edge_value_loses"


def test_extended_by_other_arm_falls_back_to_default():
    """Literal guide §4 item 6 when the extension came from the other arm."""
    runs = [_run(lr, 1.0, seed=1) for lr in (5e-5, 1e-4, 2e-4, 4e-4)]
    d = _choose(runs, extended_by_this_arm=False)
    assert d.chosen_lr == 1e-4 and d.extend_edge is None


def test_report_only_unit_is_computed():
    """D-163: the other unit's intervals are printed beside the decider's."""
    runs = [_run(5e-5, 1.2, seed=1), _run(1e-4, 1.1, seed=1), _run(2e-4, 0.8, seed=1)]
    d = _choose(runs, clusters=np.repeat(np.arange(N // 4), 4), report_clusters=np.arange(N))
    assert set(d.report_only) == set(d.comparisons)


def test_inputs_carry_no_scores():
    """I-LR10: the run record has no RadEval or image-effect field."""
    assert set(LRRun.__dataclass_fields__) == {"lr", "epochs", "nll", "tok", "step0_loss", "flags"}
