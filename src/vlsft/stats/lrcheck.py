"""The LR-check comparison rule (spec M2 §2.7; guide §4 items 1-8; D-057, D-067, D-087, D-098,
D-163).

Reads only token-averaged validation loss (I-LR10). Branches no decision covers raise
``NeedsDecision`` (spec §4.3, gaps G1-G4) until the user's Ask 2. D-098 is implemented literally:
a rule-6 winner is always "clearly better" than the next lower value, so only a flagged default
(or, on an extended grid, a value reached by stepping down) can move.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlsft.stats.errors import LRCheckBug, NeedsDecision, StatsError
from vlsft.stats.loss import LossDiff, loss_differences

FLAGS = frozenset({"nan_inf", "rising_ma", "clip_gt_50", "spike"})


@dataclass(frozen=True)
class LRRun:
    """One LR value's run in one arm and schedule: per-case summed NLL and target tokens at each
    half-epoch checkpoint (C x n, from F5), the step-0 val loss and the D-067 flags."""

    lr: float
    epochs: Sequence[float]
    nll: Any
    tok: Any
    step0_loss: float
    flags: frozenset[str]


@dataclass
class LRDecision:
    chosen_lr: float
    reason: str  # rule6_winner | default | step_down
    extend_edge: float | None
    vetoed: dict[float, str]
    best: dict[float, tuple[float, float]]  # lr -> (epoch, token-averaged loss)
    comparisons: dict[tuple[float, float], tuple[float, float, float, bool]]
    report_only: dict[tuple[float, float], tuple[float, float, float]]
    step_downs: list[tuple[float, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _curve(run: LRRun) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nll, tok = np.asarray(run.nll, dtype=float), np.asarray(run.tok, dtype=float)
    if nll.ndim != 2 or nll.shape != tok.shape or nll.shape[0] != len(run.epochs):
        raise StatsError(f"lr {run.lr}: nll/tok must be (checkpoints x cases), one per epoch")
    if np.any(tok <= 0):
        raise StatsError(f"lr {run.lr}: token counts must be positive")
    if any(float(e) <= 0 for e in run.epochs):
        raise StatsError(f"lr {run.lr}: epochs must be > 0; step 0 is passed separately (F-15)")
    return nll, tok, nll.sum(axis=1) / tok.sum(axis=1)


def best_checkpoint(run: LRRun) -> int:
    """Lowest token-averaged val loss; ties -> the earlier checkpoint (I-LR2)."""
    _, _, curve = _curve(run)
    if not np.all(np.isfinite(curve)):
        raise StatsError(f"lr {run.lr}: non-finite val loss (should be vetoed as nan_inf)")
    return int(np.argmin(curve))  # first minimum


def choose_lr(
    runs: Sequence[LRRun],
    *,
    default_lr: float,
    edge_values: Mapping[str, float],
    original_grid: Sequence[float],
    seed_gap: float | None,
    clusters: Any,
    report_clusters: Any | None,
    n_resamples: int,
    level: float,
    rng: np.random.Generator,
    no_learning_epoch: float,
    step_down_flag: str,
    step_down_max: int,
    extended_by_this_arm: bool,
) -> LRDecision:
    lrs = [float(r.lr) for r in runs]
    if len(set(lrs)) != len(lrs):
        raise StatsError("one run per LR value")
    by_lr = {float(r.lr): r for r in runs}
    grid = sorted(by_lr)
    for r in runs:
        unknown = set(r.flags) - FLAGS
        if unknown:
            raise StatsError(f"lr {r.lr}: unknown flags {sorted(unknown)}")
    if float(default_lr) not in by_lr:
        raise StatsError(f"no run at the default LR {default_lr}")
    if step_down_flag not in FLAGS:
        raise StatsError(f"unknown step-down flag {step_down_flag!r}")
    notes: list[str] = []

    # --- vetoes (I-LR3, D-067)
    vetoed: dict[float, str] = {}
    for lr in grid:
        run = by_lr[lr]
        if "nan_inf" in run.flags:
            vetoed[lr] = "nan_inf"
            continue
        _, _, curve = _curve(run)
        if not np.all(np.isfinite(curve)):
            vetoed[lr] = "nan_inf"  # a non-finite val loss is NaN/inf, not "no learning" (F-14)
            continue
        e1 = [i for i, e in enumerate(run.epochs) if float(e) == float(no_learning_epoch)]
        if len(e1) != 1:
            raise StatsError(f"lr {lr}: no checkpoint at epoch {no_learning_epoch}")
        if not curve[e1[0]] < float(run.step0_loss):
            vetoed[lr] = "no_learning"
    survivors = [lr for lr in grid if lr not in vetoed]
    if not survivors:
        raise LRCheckBug(f"every LR value was vetoed: {vetoed}")
    if len(survivors) == 1:
        raise NeedsDecision(
            "lrcheck.single_survivor", f"only {survivors[0]} survives the vetoes {vetoed}"
        )

    # --- best checkpoint per survivor (I-LR2) and pairwise intervals (I-LR5)
    best: dict[float, tuple[float, float]] = {}
    series = {}
    n_cases = None
    for lr in survivors:
        run = by_lr[lr]
        nll, tok, curve = _curve(run)
        i = best_checkpoint(run)
        best[lr] = (float(run.epochs[i]), float(curve[i]))
        series[lr] = (nll[i], tok[i])
        n_cases = nll.shape[1] if n_cases is None else n_cases
        if nll.shape[1] != n_cases:
            raise StatsError("every LR must be scored on the same validation cases")
    pairs = [(x, y) for x in survivors for y in survivors if x < y]
    diffs = loss_differences(
        series, pairs, clusters=clusters, n_resamples=n_resamples, level=level, rng=rng
    )
    report: dict[tuple[float, float], LossDiff] = {}
    if report_clusters is not None:
        report = loss_differences(
            series, pairs, clusters=report_clusters, n_resamples=n_resamples, level=level, rng=rng
        )
    if seed_gap is None:
        notes.append("no seed gap: 'clearly better' rests on case noise only (guide §4 item 5)")

    def clearly_better(x: float, y: float) -> bool:
        """I-LR6: interval of L(x) - L(y) entirely below 0 and |gap| > seed gap."""
        if x < y:
            d = diffs[(x, y)]
            point, high = d.point, d.high
        else:
            d = diffs[(y, x)]
            point, high = -d.point, -d.low
        return high < 0 and (seed_gap is None or abs(point) > float(seed_gap))

    comparisons = {
        (x, y): (
            diffs[(x, y)].point,
            diffs[(x, y)].low,
            diffs[(x, y)].high,
            clearly_better(x, y) or clearly_better(y, x),
        )
        for x, y in pairs
    }
    report_only = {k: (v.point, v.low, v.high) for k, v in report.items()}

    # --- choice (I-LR7)
    winners = [x for x in survivors if all(clearly_better(x, y) for y in survivors if y != x)]
    extended = any(lr not in {float(v) for v in original_grid} for lr in grid)
    if winners:
        chosen, reason = winners[0], "rule6_winner"
        if extended and extended_by_this_arm and winners[0] in {float(v) for v in original_grid}:
            # the extra value lost, but the original edge winner is still clearly best: guide §4
            # item 6 takes it (review F-3; spec I-LR9 wording clarified, not a G3 case)
            notes.append(f"edge extension lost; {chosen} stays clearly best on the extended grid")
    elif extended and extended_by_this_arm:
        raise NeedsDecision(
            "lrcheck.edge_value_loses",
            "this arm's edge win was extended and no value is clearly best now",
        )
    elif float(default_lr) in vetoed:
        raise NeedsDecision(
            "lrcheck.vetoed_default", f"default {default_lr} vetoed and no value clearly best"
        )
    else:
        chosen, reason = float(default_lr), "default"

    # --- D-098 step-down, literal (I-LR8)
    current, steps, step_downs = chosen, 0, []
    while step_down_flag in by_lr[current].flags:
        lower = [lr for lr in survivors if lr < current]
        if not lower:
            if steps == 0:
                notes.append(f"flagged LR kept: no lower value below {current} (D-098)")
                break
            raise NeedsDecision(
                "lrcheck.step_down_no_unflagged_lower",
                f"stepped down to flagged {current} and no lower value exists",
            )
        nxt = max(lower)
        if steps >= step_down_max:
            raise NeedsDecision(
                "lrcheck.step_down_extended_grid",
                f"step-down cap {step_down_max} reached at flagged {current}; {nxt} is lower",
            )
        if clearly_better(current, nxt):
            notes.append(f"flagged {current} kept: clearly better than {nxt} (D-098)")
            break
        step_downs.append((current, nxt))
        current, steps = nxt, steps + 1
    if current != chosen:
        chosen, reason = current, "step_down"

    # --- edge rule (I-LR9): only after a comparison, at most one extra value per direction
    extend = None
    if reason == "rule6_winner":
        above, below = float(edge_values["above"]), float(edge_values["below"])
        top, bottom = max(original_grid), min(original_grid)
        if chosen == float(top) and above not in by_lr:
            extend = above
        elif chosen == float(bottom) and below not in by_lr:
            extend = below
        elif chosen in (above, below):
            notes.append(f"edge value {chosen} won again: taken, not widened (limitation)")
    return LRDecision(
        chosen_lr=chosen,
        reason=reason,
        extend_edge=extend,
        vetoed=vetoed,
        best=best,
        comparisons=comparisons,
        report_only=report_only,
        step_downs=step_downs,
        notes=notes,
    )
