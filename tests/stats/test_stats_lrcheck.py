"""M2 LR-check comparison rule (spec §2.7; guide §4; D-057, D-067, D-087, D-098, D-163; Ask 2
D-201-D-205)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.stats.errors import LRCheckBug, LRCheckStop, StatsError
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


def test_flagged_default_chain_ending_flagged_keeps_default():
    """D-204 rule (T): stepped from the default to a flagged 5e-5 with nothing lower -> the
    default (a guide rule 6 choice) is kept."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("rising_ma",)),
        _run(1e-4, 1.0, seed=1, flags=("rising_ma",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert d.chosen_lr == 1e-4 and d.reason == "default"
    assert any("rule T" in n and "rule 6 choice" in n for n in d.notes)


def test_extended_grid_every_lower_value_flagged_keeps_default():
    """D-204 on a 5-value grid: two flagged steps reach a flagged bottom -> back to the default."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4)
    flagged = {2.5e-5, 5e-5, 1e-4}
    runs = [_run(lr, 1.0, seed=1, flags=("rising_ma",) if lr in flagged else ()) for lr in lrs]
    d = _choose(runs)
    assert d.chosen_lr == 1e-4 and d.reason == "default"


def test_cap_hit_with_an_unflagged_value_below_uses_rule_t():
    """D-204 (G4b): the cap ends on a flagged value while an unflagged one lies lower -> rule (T)
    (a default goes back to the default)."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4)
    flagged = {5e-5, 1e-4}
    runs = [_run(lr, 1.0, seed=1, flags=("rising_ma",) if lr in flagged else ()) for lr in lrs]
    d = _choose(runs, step_down_max=1)
    assert (d.chosen_lr, d.reason) == (1e-4, "default")
    assert d.step_downs == [(1e-4, 5e-5)] and any("rule T" in n for n in d.notes)


def test_gap_pick_steps_to_the_lowest_flagged_value():
    """D-204 rule (T): a G1 pick (no rule 6 backing) moves to the lowest flagged value reached."""
    lrs = (2.5e-5, 5e-5, 1e-4, 2e-4)
    runs = [
        _run(2.5e-5, 1.0, seed=1, flags=("rising_ma",)),
        _run(5e-5, 1.0, seed=1, flags=("rising_ma",)),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
    ]
    assert [r.lr for r in runs] == list(lrs)
    d = _choose(runs)
    assert d.original_choice == (5e-5, "g1_next_lower")
    assert d.chosen_lr == 2.5e-5 and d.reason == "step_down"
    assert any("gap-rule pick" in n for n in d.notes)


def test_kept_clear_winner_with_a_flagged_value_below_stays():
    """D-204 rule (T): a clear winner (5e-5, kept after its own extension) is not moved to an
    equally flagged 2.5e-5."""
    runs = [
        _run(2.5e-5, 0.8, seed=1, flags=("rising_ma",)),
        _run(5e-5, 0.8, seed=1, flags=("rising_ma",)),
        _run(1e-4, 1.1, seed=1),
        _run(2e-4, 1.2, seed=1),
    ]
    d = _choose(runs, extended_by_this_arm=True)
    assert d.original_choice == (5e-5, "rule6_winner")
    assert d.chosen_lr == 5e-5 and d.reason == "rule6_winner"
    assert d.extend_edge is None  # 2.5e-5 already ran


def test_vetoed_default_nan_takes_the_next_lower_value():
    """D-201: NaN/inf veto of 1e-4, nothing clearly better -> 5e-5, never an edge extension."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert (d.chosen_lr, d.reason, d.extend_edge) == (5e-5, "g1_next_lower", None)
    assert any("G1 rule" in n for n in d.notes)


def test_seed8000_veto_counts_as_nan_for_g1():
    """D-205: a seed-8000 NaN veto passed in as an extra veto takes 1e-4 out like a NaN."""
    d = _choose(_same(), extra_vetoes={1e-4: "nan_inf_seed8000"})
    assert d.vetoed == {1e-4: "nan_inf_seed8000"}
    assert (d.chosen_lr, d.reason) == (5e-5, "g1_next_lower")


def test_no_learning_between_learning_values_stops_even_with_a_winner():
    """D-201: the bug signature stops the check before rule 6, whatever else won."""
    runs = [
        _run(5e-5, 1.2, seed=1),
        _run(1e-4, 1.0, seed=1, epoch1=6.0),
        _run(2e-4, 0.6, seed=1),
    ]
    with pytest.raises(LRCheckStop) as e:
        _choose(runs)
    assert e.value.lr == 1e-4


def test_reproduced_no_learning_veto_picks_lowest_loss_tie_lower():
    """D-201 exit 3: the re-run failed again, no fault found -> lowest val loss (tie -> lower)."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1, epoch1=6.0),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs, no_learning_reproduced=[1e-4])
    assert (d.chosen_lr, d.reason) == (5e-5, "g1_argmin")
    assert any("reproduced" in n for n in d.notes)
    with pytest.raises(StatsError, match="without a no-learning veto"):
        _choose(runs, no_learning_reproduced=[2e-4])
    edge = [_run(5e-5, 1.0, seed=1, epoch1=6.0), _run(1e-4, 1.0, seed=1), _run(2e-4, 1.0, seed=1)]
    with pytest.raises(StatsError, match="never hit D-201's stop"):
        _choose(edge, no_learning_reproduced=[5e-5])  # a plain edge veto: no re-run exit


def test_reproduced_veto_on_a_longer_grid_takes_the_lowest_loss_not_the_default():
    """D-201 exit 3, literal: 2e-4 reproduced no-learning on a 4-value grid, nothing clearly
    better -> the lowest-val-loss survivor, not the default."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1),
        _run(2e-4, 1.0, seed=1, epoch1=6.0),
        _run(4e-4, 1.0, seed=2),
    ]
    with pytest.raises(LRCheckStop):
        _choose(runs)
    d = _choose(runs, no_learning_reproduced=[2e-4])
    assert d.original_choice[1] == "g1_argmin"
    assert d.original_choice[0] == min((5e-5, 1e-4), key=lambda lr: (d.best[lr][1], lr))


def test_reproduced_veto_keeps_a_clear_winner_as_rule6():
    """D-201 exit 3: a clear winner is the lowest val loss too; it stays a rule 6 choice (edge
    rule and rule T unchanged)."""
    runs = [
        _run(5e-5, 1.2, seed=1),
        _run(1e-4, 1.0, seed=1, epoch1=6.0),
        _run(2e-4, 0.6, seed=1),
    ]
    d = _choose(runs, no_learning_reproduced=[1e-4])
    assert (d.chosen_lr, d.reason, d.extend_edge) == (2e-4, "rule6_winner", 4e-4)


def test_single_survivor_is_taken_and_never_extended():
    """D-202 (G2) / I-LR9."""
    runs = [
        _run(5e-5, 1.0, seed=1, flags=("nan_inf",)),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
    ]
    d = _choose(runs)
    assert (d.chosen_lr, d.reason, d.extend_edge) == (2e-4, "single_survivor", None)
    assert any("one feasible value" in n for n in d.notes)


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


def test_own_edge_value_loses_keeps_the_original_winner():
    """D-203 (G3): this arm's edge win was extended and nothing is clearly best now."""
    runs = [
        _run(5e-5, 1.2, seed=1),
        _run(1e-4, 1.1, seed=1),
        _run(2e-4, 1.0, seed=1),
        _run(4e-4, 1.0, seed=1),
    ]
    d = _choose(runs, extended_by_this_arm=True)
    assert (d.chosen_lr, d.reason, d.extend_edge) == (2e-4, "rule6_winner", None)
    assert any("D-203" in n for n in d.notes)


def test_borrowed_extension_keeps_the_original_grid_choice():
    """D-203: an arm extended by another arm keeps its own original-grid choice."""
    runs = [_run(lr, 1.0, seed=1) for lr in (5e-5, 1e-4, 2e-4, 4e-4)]
    d = _choose(runs, extended_by_this_arm=False)
    assert (d.chosen_lr, d.reason, d.extend_edge) == (1e-4, "default", None)


def test_borrowed_extension_keeps_a_g1_pick():
    """D-203 vs the rejected literal rule: the original-grid choice is the G1 pick, not 1e-4's
    fallback (which is vetoed)."""
    runs = [
        _run(5e-5, 1.0, seed=1),
        _run(1e-4, 1.0, seed=1, flags=("nan_inf",)),
        _run(2e-4, 1.0, seed=1),
        _run(4e-4, 1.0, seed=1),
    ]
    d = _choose(runs, extended_by_this_arm=False)
    assert (d.chosen_lr, d.reason) == (5e-5, "g1_next_lower")


def test_borrowed_down_extension_still_triggers_the_up_edge():
    """Guide item 7: an arm holding another arm's 2.5e-5 whose own clear win is 2e-4 (judged on
    the original grid) still adds 4e-4."""
    runs = [
        _run(2.5e-5, 0.7, seed=1),
        _run(5e-5, 1.3, seed=1),
        _run(1e-4, 1.2, seed=1),
        _run(2e-4, 0.7, seed=1),
    ]
    d = _choose(runs, extended_by_this_arm=False)
    assert (d.chosen_lr, d.reason, d.extend_edge) == (2e-4, "rule6_winner", 4e-4)


def test_original_pair_intervals_are_frozen_when_an_extension_joins():
    """D-205: one draw (B x clusters) for every pair, so original pairs don't move."""
    three = [_run(5e-5, 1.2, seed=1), _run(1e-4, 1.1, seed=2), _run(2e-4, 1.0, seed=3)]
    four = [*three, _run(4e-4, 0.95, seed=4)]
    a = _choose(three, rng=np.random.default_rng(7))
    b = _choose(four, rng=np.random.default_rng(7), extended_by_this_arm=True)
    for k, v in a.comparisons.items():
        assert b.comparisons[k] == v


def test_extension_pairs_use_the_newer_seed_gap():
    """D-205: original pairs keep the original gap; pairs with an extension value use the newer."""
    runs = [
        _run(5e-5, 1.3, seed=1),
        _run(1e-4, 1.2, seed=1),
        _run(2e-4, 1.0, seed=1),
        _run(4e-4, 0.7, seed=1),
    ]
    d = _choose(runs, seed_gap=0.05, seed_gap_extension=0.5, extended_by_this_arm=True)
    assert d.pair_gaps[(1e-4, 2e-4)] == 0.05 and d.pair_gaps[(2e-4, 4e-4)] == 0.5
    assert d.chosen_lr == 2e-4  # 4e-4 no longer beats 2e-4 by more than the newer gap


def test_report_only_unit_is_computed():
    """D-163: the other unit's intervals are printed beside the decider's."""
    runs = [_run(5e-5, 1.2, seed=1), _run(1e-4, 1.1, seed=1), _run(2e-4, 0.8, seed=1)]
    d = _choose(runs, clusters=np.repeat(np.arange(N // 4), 4), report_clusters=np.arange(N))
    assert set(d.report_only) == set(d.comparisons)


def test_inputs_carry_no_scores():
    """I-LR10: the run record has no RadEval or image-effect field."""
    assert set(LRRun.__dataclass_fields__) == {"lr", "epochs", "nll", "tok", "step0_loss", "flags"}
