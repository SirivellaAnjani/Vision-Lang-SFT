"""D-111 ceiling-hit check (spec M2 §2.8). Decides nothing about the action or deadline (M6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError
from vlsft.stats.loss import loss_differences


@dataclass(frozen=True)
class CeilingRun:
    """One seed at the chosen LR: per-case NLL and tokens per half-epoch checkpoint (C x n)."""

    epochs: Sequence[float]
    nll: Any
    tok: Any


@dataclass(frozen=True)
class SeedCheck:
    best_epoch: float
    a: bool  # lowest val loss at the final checkpoint (ties -> earlier)
    b: bool  # interval of L(e_comp) - L(e_final) above 0
    diff: float
    interval: tuple[float, float]
    report_interval: tuple[float, float] | None
    a_without_b: bool


@dataclass(frozen=True)
class CeilingResult:
    fires: bool
    per_seed: dict[int, SeedCheck]


def ceiling_hit(
    runs: Mapping[int, CeilingRun],
    *,
    ceiling_epoch: float,
    comparator_offset: float,
    clusters: Any,
    report_clusters: Any | None,
    n_resamples: int,
    level: float,
    rng: np.random.Generator,
) -> CeilingResult:
    """Fires iff (a) and (b) hold in both seeds (I-CH1-I-CH5; D-111 item 3)."""
    if len(runs) != 2:
        raise StatsError(f"D-111 reads exactly two seeds, got {sorted(runs)}")
    comp_epoch = float(ceiling_epoch) - float(comparator_offset)
    series, info = {}, {}
    n = None
    for seed, run in runs.items():
        nll, tok = np.asarray(run.nll, dtype=float), np.asarray(run.tok, dtype=float)
        eps = [float(e) for e in run.epochs]
        if nll.ndim != 2 or nll.shape != tok.shape or nll.shape[0] != len(eps):
            raise StatsError(f"seed {seed}: nll/tok must be (checkpoints x cases)")
        if float(ceiling_epoch) not in eps or comp_epoch not in eps:
            raise StatsError(f"seed {seed}: needs checkpoints at {comp_epoch} and {ceiling_epoch}")
        n = nll.shape[1] if n is None else n
        if nll.shape[1] != n:
            raise StatsError("both seeds must be scored on the same validation cases")
        if np.any(tok <= 0):
            raise StatsError(f"seed {seed}: token counts must be positive")
        curve = nll.sum(axis=1) / tok.sum(axis=1)
        if not np.all(np.isfinite(curve)):
            raise StatsError(f"seed {seed}: non-finite val loss in the curve (review F-13)")
        i_best = int(np.argmin(curve))  # first minimum: ties -> earlier (I-LR2)
        i_fin, i_cmp = eps.index(float(ceiling_epoch)), eps.index(comp_epoch)
        info[seed] = (eps[i_best], i_best == i_fin)
        series[(seed, "comp")] = (nll[i_cmp], tok[i_cmp])
        series[(seed, "final")] = (nll[i_fin], tok[i_fin])
    pairs = [((s, "comp"), (s, "final")) for s in runs]
    diffs = loss_differences(
        series, pairs, clusters=clusters, n_resamples=n_resamples, level=level, rng=rng
    )
    report = None
    if report_clusters is not None:
        report = loss_differences(
            series, pairs, clusters=report_clusters, n_resamples=n_resamples, level=level, rng=rng
        )
    per_seed = {}
    for s in runs:
        d = diffs[((s, "comp"), (s, "final"))]
        a = info[s][1]
        b = d.low > 0
        r = report[((s, "comp"), (s, "final"))] if report is not None else None
        per_seed[s] = SeedCheck(
            best_epoch=info[s][0],
            a=a,
            b=b,
            diff=d.point,
            interval=(d.low, d.high),
            report_interval=(r.low, r.high) if r is not None else None,
            a_without_b=a and not b,
        )
    return CeilingResult(fires=all(c.a and c.b for c in per_seed.values()), per_seed=per_seed)
