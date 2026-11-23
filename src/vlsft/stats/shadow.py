"""D-031 shadow replay of transformers 4.57.6's EarlyStoppingCallback (spec M2 §2.9; A2).

Per eval, in the Trainer's order: the callback runs first (inside ``evaluate()``, trainer.py
l.4519) and compares with the previous best: improvement iff best is None or (new < best and
|new - best| > threshold) (trainer_callback.py l.735-744); then the Trainer updates its best on
strict ``<`` with no threshold (trainer.py l.3221-3222, l.3302). Stop when the counter reaches
patience (l.773); the halted pick is the Trainer's best at that point. The step-0 eval is not part
of the curve (A2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vlsft.stats.errors import StatsError


@dataclass(frozen=True)
class ReplayResult:
    pick: int
    stop_index: int | None


def _curve(curve: Sequence[float]) -> list[float]:
    c = [float(v) for v in curve]
    if not c:
        raise StatsError("empty val-loss curve")
    return c


def rule_pick(curve: Sequence[float]) -> int:
    """D-031's own pick: the lowest val loss, ties -> the earliest."""
    return int(np.argmin(np.asarray(_curve(curve))))


def replay_pick(curve: Sequence[float], patience: int, threshold: float) -> ReplayResult:
    c = _curve(curve)
    if patience < 1:
        raise StatsError("patience must be >= 1")
    best: float | None = None
    best_i = 0
    counter = 0
    for i, v in enumerate(c):
        if best is None or (v < best and abs(v - best) > threshold):
            counter = 0
        else:
            counter += 1
        if best is None or v < best:
            best, best_i = v, i
        if counter >= patience:
            return ReplayResult(pick=best_i, stop_index=i)
    return ReplayResult(pick=best_i, stop_index=None)


@dataclass(frozen=True)
class ShadowResult:
    rule: int
    replays: dict[int, ReplayResult]
    differs: dict[int, bool]


def shadow_replay(
    curve: Sequence[float], patiences: Sequence[int], threshold: float
) -> ShadowResult:
    """Replay at each patience (D-031: 1, 2, 4; threshold 0) and flag picks that differ."""
    rule = rule_pick(curve)
    replays = {int(p): replay_pick(curve, int(p), float(threshold)) for p in patiences}
    return ShadowResult(
        rule=rule, replays=replays, differs={p: r.pick != rule for p, r in replays.items()}
    )
