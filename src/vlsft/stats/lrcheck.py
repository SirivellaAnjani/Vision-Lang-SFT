"""The LR-check comparison rule (spec M2 §2.7; guide §4 items 1-8; D-057, D-067, D-087, D-098,
D-163; Ask 2: D-201-D-205, D-208).

Reads only token-averaged validation loss (I-LR10). The branches no decision covered before Ask 2
are now pre-written rules:

- D-201 (G1): default vetoed and nothing clearly better -> NaN/inf: the next lower survivor
  (none below: lowest val loss, tie -> lower); no learning: lowest val loss (tie -> lower). Any
  "no learning" veto with learning survivors on both sides stops the check (``LRCheckStop``)
  before rule 6, unless the caller says the re-run reproduced it (``no_learning_reproduced``).
- D-202 (G2): a lone survivor is taken; never extended.
- D-203 (G3): on an extended grid an extra value is taken only if it is clearly better than every
  other survivor; otherwise the original-grid choice stands (whoever triggered the extension).
- D-204 (G4): D-098 applies to whatever the rule chose; "next lower" = next lower survivor; the cap
  stays at ``step_down_max``; a step-down ending flagged (no lower value, or the cap) keeps the
  original if guide rule 6 chose it (``rule6_winner`` / ``default``), else the lowest flagged value
  reached (rule (T)). "Unless clearly better" applies at every step.
- D-205 (G5): pairs of original-grid values use ``seed_gap``; pairs with an extension value use
  ``seed_gap_extension`` when given, else ``seed_gap``. One bootstrap draw (B x clusters) is shared
  by every pair, so original-pair intervals do not change when an extension value joins
  ("frozen"). Seed-8000 vetoes reach this function as ``extra_vetoes``.

The edge rule fires on a rule-6 winner at an end of the original grid, judged on the original grid
(an arm holding another arm's extension in one direction can still trigger the other direction).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlsft.stats.errors import LRCheckBug, LRCheckStop, StatsError
from vlsft.stats.loss import LossDiff, loss_differences

FLAGS = frozenset({"nan_inf", "rising_ma", "clip_gt_50", "spike"})
RULE6_REASONS = frozenset({"rule6_winner", "default"})  # D-204 rule (T): picks guide rule 6 made
GAP_REASONS = frozenset({"g1_next_lower", "g1_argmin", "single_survivor"})
NAN_VETOES = frozenset({"nan_inf", "nan_inf_seed8000"})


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
    # rule6_winner | default | g1_next_lower | g1_argmin | single_survivor | step_down
    reason: str
    extend_edge: float | None
    vetoed: dict[float, str]
    best: dict[float, tuple[float, float]]  # lr -> (epoch, token-averaged loss)
    comparisons: dict[tuple[float, float], tuple[float, float, float, bool]]
    report_only: dict[tuple[float, float], tuple[float, float, float]]
    step_downs: list[tuple[float, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    original_choice: tuple[float, str] | None = None  # (lr, reason) on the original grid
    pair_gaps: dict[tuple[float, float], float | None] = field(default_factory=dict)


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


def veto_of(run: LRRun, no_learning_epoch: float) -> str | None:
    """D-067's automatic veto for one run: ``nan_inf``, ``no_learning`` or None (I-LR3)."""
    if "nan_inf" in run.flags:
        return "nan_inf"
    _, _, curve = _curve(run)
    if not np.all(np.isfinite(curve)):
        return "nan_inf"  # a non-finite val loss is NaN/inf, not "no learning" (F-14)
    e1 = [i for i, e in enumerate(run.epochs) if float(e) == float(no_learning_epoch)]
    if len(e1) != 1:
        raise StatsError(f"lr {run.lr}: no checkpoint at epoch {no_learning_epoch}")
    if not curve[e1[0]] < float(run.step0_loss):
        return "no_learning"
    return None


def no_learning_stop(
    vetoed: Mapping[float, str], survivors: Collection[float], reproduced: Collection[float] = ()
) -> None:
    """D-201: a "no learning" veto with learning survivors on both sides is a bug signature;
    raise ``LRCheckStop`` (checked before rule 6 and before the seed leg)."""
    for lr, why in sorted(vetoed.items()):
        if why != "no_learning" or lr in reproduced:
            continue
        if any(s < lr for s in survivors) and any(s > lr for s in survivors):
            raise LRCheckStop(
                lr,
                f"lr {lr:g} failed 'no learning' while LRs below and above it learned (D-201): "
                "run the fault checks; fault found -> fix and re-run the affected runs once; "
                "no fault -> re-run this LR once and pass --nolearn-rerun",
            )


def _argmin_tie_lower(best: Mapping[float, tuple[float, float]], pool: Collection[float]) -> float:
    return min(pool, key=lambda lr: (best[lr][1], lr))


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
    seed_gap_extension: float | None = None,
    extra_vetoes: Mapping[float, str] | None = None,
    no_learning_reproduced: Collection[float] = (),
) -> LRDecision:
    """Guide §4 with D-067, D-098 and Ask 2 (D-201-D-205). ``extended_by_this_arm``: this check's
    own edge win added the extension value(s); it only changes the report notes (D-203)."""
    lrs = [float(r.lr) for r in runs]
    if len(set(lrs)) != len(lrs):
        raise StatsError("one run per LR value")
    by_lr = {float(r.lr): r for r in runs}
    grid = sorted(by_lr)
    orig = {float(v) for v in original_grid}
    for r in runs:
        unknown = set(r.flags) - FLAGS
        if unknown:
            raise StatsError(f"lr {r.lr}: unknown flags {sorted(unknown)}")
    if float(default_lr) not in by_lr:
        raise StatsError(f"no run at the default LR {default_lr}")
    if step_down_flag not in FLAGS:
        raise StatsError(f"unknown step-down flag {step_down_flag!r}")
    extra = {float(k): v for k, v in (extra_vetoes or {}).items()}
    if bad := sorted(set(extra) - set(grid)):
        raise StatsError(f"extra vetoes for LR(s) {bad} that were not run")
    reproduced = {float(x) for x in no_learning_reproduced}
    notes: list[str] = []

    # --- vetoes (I-LR3, D-067; seed-8000 vetoes from the caller, D-205)
    vetoed: dict[float, str] = {}
    for lr in grid:
        v = veto_of(by_lr[lr], no_learning_epoch)
        if v is not None:
            vetoed[lr] = v
        elif lr in extra:
            vetoed[lr] = extra[lr]
    if bad := sorted(reproduced - {lr for lr, v in vetoed.items() if v == "no_learning"}):
        raise StatsError(f"no_learning_reproduced names LR(s) {bad} without a no-learning veto")
    survivors = [lr for lr in grid if lr not in vetoed]
    if not survivors:
        raise LRCheckBug(f"every LR value was vetoed: {vetoed}")
    if one_sided := sorted(
        lr
        for lr in reproduced
        if not (any(s < lr for s in survivors) and any(s > lr for s in survivors))
    ):  # review m1: the re-run exit belongs to the D-201 stop only
        raise StatsError(
            f"no_learning_reproduced names LR(s) {one_sided} that never hit D-201's stop"
        )

    # --- D-201: a no-learning veto with learning survivors on both sides stops the check, before
    # rule 6 (a winner elsewhere must not hide the bug signature)
    no_learning_stop(vetoed, survivors, reproduced)
    for lr in sorted(reproduced):
        notes.append(f"non-monotone no-learning veto at {lr:g} reproduced; no fault found (D-201)")

    # --- best checkpoint per survivor (I-LR2) and pairwise intervals (I-LR5): one draw for all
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
    diffs: dict[tuple[float, float], LossDiff] = {}
    report: dict[tuple[float, float], LossDiff] = {}
    if pairs:
        diffs = loss_differences(
            series, pairs, clusters=clusters, n_resamples=n_resamples, level=level, rng=rng
        )
        if report_clusters is not None:
            report = loss_differences(
                series,
                pairs,
                clusters=report_clusters,
                n_resamples=n_resamples,
                level=level,
                rng=rng,
            )
    if seed_gap is None:
        notes.append("no seed gap: 'clearly better' rests on case noise only (guide §4 item 5)")

    def gap_for(x: float, y: float) -> float | None:
        """D-205: original pairs keep the original gap; extension pairs use the newer one."""
        if x in orig and y in orig:
            return seed_gap
        return seed_gap_extension if seed_gap_extension is not None else seed_gap

    def clearly_better(x: float, y: float) -> bool:
        """I-LR6: interval of L(x) - L(y) entirely below 0 and |gap| > the pair's seed gap."""
        if x < y:
            d = diffs[(x, y)]
            point, high = d.point, d.high
        else:
            d = diffs[(y, x)]
            point, high = -d.point, -d.low
        gap = gap_for(x, y)
        return high < 0 and (gap is None or abs(point) > float(gap))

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
    pair_gaps = {(x, y): gap_for(x, y) for x, y in pairs}

    def best_of(pool: Sequence[float]) -> list[float]:
        return [x for x in pool if all(clearly_better(x, y) for y in pool if y != x)]

    # --- the original-grid choice (I-LR7 with D-201, D-202)
    orig_surv = [lr for lr in survivors if lr in orig]
    pool = orig_surv or survivors  # an extension value can outlive every original value
    if len(pool) == 1:
        o_choice, o_reason = pool[0], "single_survivor"  # D-202: never extended
        what = "one feasible value" if len(survivors) == 1 else "one feasible original-grid value"
        notes.append(
            f"{what} ({o_choice:g}); LR rests on vetoes only (limitation, D-202): "
            + ", ".join(f"{lr:g} {why}" for lr, why in sorted(vetoed.items()))
        )
    elif winners := best_of(pool):  # a clear winner is also the lowest val loss (D-201 exit 3)
        o_choice, o_reason = winners[0], "rule6_winner"
    elif reproduced:  # D-201 exit 3: "fails again -> lowest-val-loss survivor"
        o_choice, o_reason = _argmin_tie_lower(best, pool), "g1_argmin"
        notes.append(f"LR chosen by D-201's reproduced-veto exit: lowest val loss ({o_choice:g})")
    elif float(default_lr) not in vetoed:
        o_choice, o_reason = float(default_lr), "default"
    else:  # D-201 (G1): the default is vetoed and nothing is clearly better
        why = vetoed[float(default_lr)]
        below = [lr for lr in pool if lr < float(default_lr)]
        if why in NAN_VETOES and below:
            o_choice, o_reason = max(below), "g1_next_lower"
        else:
            o_choice, o_reason = _argmin_tie_lower(best, pool), "g1_argmin"
        notes.append(
            f"default {default_lr:g} vetoed ({why}); LR chosen by the G1 rule (D-201), "
            "not clearly better"
        )
    original_choice = (o_choice, o_reason)

    # --- extended grid (D-203): an extra value only if it is clearly best on the whole grid
    chosen, reason = o_choice, o_reason
    if any(lr not in orig for lr in survivors) and len(survivors) > 1:
        whole = best_of(survivors)
        ext_win = [x for x in whole if x not in orig]
        if ext_win:
            chosen, reason = ext_win[0], "rule6_winner"
        elif o_reason == "rule6_winner" and whole == [o_choice]:
            notes.append(f"edge extension lost; {o_choice:g} stays clearly best (D-166)")
        else:
            who = "this check's" if extended_by_this_arm else "another arm's or schedule's"
            notes.append(
                f"extension from {who} edge win: no extra value clearly best; original-grid "
                f"choice {o_choice:g} ({o_reason}) kept (D-203)"
            )

    # --- D-098 step-down with D-204 (rule (T), cap, skip vetoed values)
    start, start_reason = chosen, reason
    current, steps, kept_by_test = chosen, 0, False
    step_downs: list[tuple[float, float]] = []
    while step_down_flag in by_lr[current].flags:
        lower = [lr for lr in survivors if lr < current]
        if not lower or steps >= step_down_max:
            break
        nxt = max(lower)
        if clearly_better(current, nxt):
            notes.append(f"flagged {current:g} kept: clearly better than {nxt:g} (D-098)")
            kept_by_test = True
            break
        step_downs.append((current, nxt))
        current, steps = nxt, steps + 1
    if step_down_flag in by_lr[current].flags and not kept_by_test:
        if steps == 0:
            notes.append(f"flagged LR kept: no lower value below {current:g} (D-098)")
        elif start_reason in RULE6_REASONS:
            notes.append(
                f"flagged LR {start:g} kept: every lower value reached is flagged or the step "
                "cap was hit (D-204 rule T, a guide rule 6 choice)"
            )
            current = start
        else:
            notes.append(
                f"stepped to the lowest flagged value {current:g}: no unflagged lower value "
                "(D-204 rule T, a gap-rule pick)"
            )
    if current != start:
        chosen, reason = current, "step_down"

    # --- edge rule (I-LR9): only a clear win, at most one extra value per direction
    extend = None
    if reason == "rule6_winner":
        above, below_v = float(edge_values["above"]), float(edge_values["below"])
        top, bottom = max(orig), min(orig)
        if chosen == top and above not in by_lr:
            extend = above
        elif chosen == bottom and below_v not in by_lr:
            extend = below_v
        elif chosen in (above, below_v):
            notes.append(f"edge value {chosen:g} won again: taken, not widened (limitation)")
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
        original_choice=original_choice,
        pair_gaps=pair_gaps,
    )
