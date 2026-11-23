"""M2 D-111 ceiling-hit check and D-031 shadow replay (spec §2.8, §2.9)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.stats.ceiling import CeilingRun, ceiling_hit
from vlsft.stats.errors import StatsError
from vlsft.stats.shadow import replay_pick, rule_pick, shadow_replay

N = 200
EPOCHS = tuple(x / 2 for x in range(1, 11))  # 0.5 ... 5.0
TOK = np.random.default_rng(7).integers(5, 30, N)


def _crun(curve, seed=0, e5_gain=0.0, noise=0.0):
    """e5 = e4 per case times (1 + eps), with sum(e4 * eps) = -gain * sum(e4) exactly."""
    g = np.random.default_rng(seed)
    base = g.gamma(4.0, 0.25, N)
    nll = np.stack([base * c * TOK for c in curve])
    e4 = nll[-2]
    z = noise * g.normal(size=N)
    eps = z - np.dot(e4, z) / e4.sum() - e5_gain
    nll[-1] = e4 * (1 + eps)
    return CeilingRun(epochs=EPOCHS, nll=nll, tok=np.stack([TOK] * len(curve)))


FALLING = [2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.25, 1.2, 1.15, 1.1]
DIPPING = [2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.25, 1.2, 1.3, 1.4]


def _check(runs, **kw):
    args = {
        "ceiling_epoch": 5.0,
        "comparator_offset": 1.0,
        "clusters": np.arange(N),
        "report_clusters": None,
        "n_resamples": 2000,
        "level": 0.95,
        "rng": np.random.default_rng(0),
    }
    args.update(kw)
    return ceiling_hit(runs, **args)


def test_fires_only_when_both_seeds_hold_a_and_b():
    """I-CH1-I-CH3."""
    r = _check({9000: _crun(FALLING, 1, 0.1), 8000: _crun(FALLING, 2, 0.1)})
    assert r.fires
    r = _check({9000: _crun(FALLING, 1, 0.1), 8000: _crun(DIPPING, 2, 0.0)})
    assert not r.fires
    assert not r.per_seed[8000].a


def test_a_without_b_is_reported():
    """I-CH4: lowest at e5 but the e4 - e5 interval reaches 0."""
    r = _check({9000: _crun(FALLING, 1, 1e-4, noise=0.3), 8000: _crun(FALLING, 2, 1e-4, noise=0.3)})
    assert not r.fires
    assert r.per_seed[9000].a and not r.per_seed[9000].b
    assert r.per_seed[9000].a_without_b


def test_tie_with_earlier_checkpoint_means_not_at_e5():
    """I-CH1 with I-LR2's tie rule."""
    run = _crun(FALLING, 1, 0.0)  # e5 == e4 exactly
    r = _check({9000: run, 8000: run})
    assert not r.per_seed[9000].a


def test_two_seeds_required_and_same_cases():
    with pytest.raises(StatsError):
        _check({9000: _crun(FALLING, 1, 0.1)})


def test_report_only_unit():
    r = _check(
        {9000: _crun(FALLING, 1, 0.1), 8000: _crun(FALLING, 2, 0.1)},
        report_clusters=np.repeat(np.arange(N // 4), 4),
    )
    assert r.per_seed[9000].report_interval is not None


# --- shadow replay (transformers 4.57.6 EarlyStoppingCallback, threshold 0)


def test_rule_pick_global_min_earliest_tie():
    assert rule_pick([3.0, 2.0, 2.0, 2.5]) == 1


def test_first_eval_is_improvement_and_patience_counts_evals():
    # 1.0 best at 0; then 1.1, 1.2 -> counter 2 -> stop at patience 2, pick 0
    r = replay_pick([1.0, 1.1, 1.2, 0.5], patience=2, threshold=0.0)
    assert (r.pick, r.stop_index) == (0, 2)


def test_equal_value_is_not_improvement():
    # equal loss counts as no improvement (strict <)
    r = replay_pick([1.0, 1.0, 0.5], patience=1, threshold=0.0)
    assert (r.pick, r.stop_index) == (0, 1)


def test_threshold_applies_to_callback_not_to_trainer_best():
    # 0.99 is below best but within threshold 0.05: callback counts no improvement,
    # while the trainer's best still moves to 0.99 (strict <, no threshold).
    r = replay_pick([1.0, 0.99, 0.5], patience=1, threshold=0.05)
    assert (r.pick, r.stop_index) == (1, 1)


def test_never_stops_gives_rule_pick():
    curve = [2.0, 1.5, 1.2, 1.0]
    r = replay_pick(curve, patience=4, threshold=0.0)
    assert r.stop_index is None and r.pick == rule_pick(curve)


def test_shadow_replay_all_patiences():
    out = shadow_replay([2.0, 1.5, 1.6, 1.7, 1.8, 1.4], patiences=(1, 2, 4), threshold=0.0)
    assert out.rule == 5
    assert out.replays[1].pick == 1 and out.replays[2].pick == 1
    assert out.replays[4].pick == 5
    assert out.differs == {1: True, 2: True, 4: False}
