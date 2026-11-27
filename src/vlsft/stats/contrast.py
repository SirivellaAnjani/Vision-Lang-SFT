"""The paired contrast: one F8 row per metric (spec M2 §2.5; D-038, D-100, D-145, D-163, D-209).

D-209 (C+): a metric whose delta is the same in every complete case (spec I-I5) gets the verdict
``degenerate_undetermined`` in place of D-038's, both TOST p := 1 (it sorts last in Holm and blocks
no other metric), intervals [c, c], and superiority as usual. The share of string-identical output
pairs is added by the caller, which holds the texts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError, check_level, require_generator
from vlsft.stats.intervals import (
    percentile_interval,
    studentized_interval,
    tost_p_percentile,
    tost_p_studentized,
)
from vlsft.stats.multiplicity import TOST_METHODS, HolmResult, TostVerdict, holm, holm_tost
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices


@dataclass(frozen=True)
class ContrastRow:
    metric: str
    n_complete: int
    mean_delta: float
    ci: tuple[float, float]
    ci_level: float
    p_perm: float
    p_perm_mc_se: float
    p_perm_borderline: bool  # within 2 x MC SE of its Holm cut (D-163 item 2)
    perm_exact: bool
    p_holm_adjusted: float
    superiority_rejected: bool
    tost_p: dict[str, float]
    tost_step: int
    tost_level: float
    tost_interval: dict[str, tuple[float, float]]
    tost_verdict: str
    n_dropped_studentized: int
    n_zero_den: int
    tie_rate: float
    trusted: bool
    n_boot: int
    n_perm: int
    degenerate: bool = False  # D-209: every complete case has the same delta
    degenerate_note: str = ""


DEGENERATE_VERDICT = "degenerate_undetermined"  # D-209 (C+)


@dataclass(frozen=True)
class ContrastResult:
    rows: dict[str, ContrastRow]
    superiority: HolmResult
    tost: list[TostVerdict]
    alpha: float
    provenance: dict[str, Any] = field(default_factory=dict)  # I-C5: seed uses, SciPy version


def _delta_matrix(
    a: Mapping[str, Any], b: Mapping[str, Any], metrics: Sequence[str]
) -> tuple[np.ndarray, int]:
    cols = []
    n = None
    for m in metrics:
        x, y = np.asarray(a[m], dtype=float), np.asarray(b[m], dtype=float)
        if x.shape != y.shape or x.ndim != 1:
            raise StatsError(f"{m}: both arms need one score per case, same order")
        n = x.size if n is None else n
        if x.size != n:
            raise StatsError("every metric needs the same cases")
        cols.append(x - y)  # NaN in either arm -> missing (D-080)
    return np.column_stack(cols), int(n or 0)


def paired_contrast(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    clusters: Any,
    margins: Mapping[str, float],
    alpha: float,
    ci_level: float,
    ci_method: str,
    tost_methods: Sequence[str],
    n_boot: int,
    n_perm: int,
    perm_batch: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    trusted: Mapping[str, bool] | None = None,
) -> ContrastResult:
    """Delta = a - b per case on unrounded scores; the caller sets the direction (I-C1).

    Superiority: group sign-flip p with Holm (I-C2, I-C3). Effect size: percentile CI.
    Equivalence: studentized and percentile TOST, Holm TOST family (I-H4, I-H5).
    """
    if ci_method != "percentile":
        raise StatsError(f"ci_method must be 'percentile' (D-038), got {ci_method!r}")
    if tuple(tost_methods) != TOST_METHODS:
        raise StatsError(f"tost_methods must be {TOST_METHODS} (D-038), got {tost_methods!r}")
    check_level(ci_level)
    require_generator(rng_boot)
    require_generator(rng_perm)
    metrics = list(a)
    if set(metrics) != set(b) or set(metrics) != set(margins):
        raise StatsError("arms and margins must name the same metrics")
    unknown = set(trusted or {}) - set(metrics)
    if unknown:
        raise StatsError(f"trusted names unknown metrics {sorted(unknown)} (review F-12)")
    trust = dict.fromkeys(metrics, True) | dict(trusted or {})

    delta, _n = _delta_matrix(a, b, metrics)
    sums = cluster_sums(delta, None, clusters)
    idx = draw_indices(rng_boot, sums.n_clusters, n_boot)  # once, shared (I-R2)
    draws = bootstrap_draws(sums, idx)

    degenerate = {j for j in range(len(metrics)) if draws.degenerate[j]}
    for j, m in enumerate(metrics):
        if j in degenerate:
            continue
        scale = float(np.nanmax(np.abs(delta[:, j])))
        if not draws.se_hat[j] > 1e-12 * max(scale, 1e-300):
            raise StatsError(
                f"{m}: the D-037 group means are all equal although cases differ; the "
                "studentized SE is undefined (review F-8)"
            )

    perm = {}
    for j, m in enumerate(metrics):
        n_m = int(sums.n_complete[j])
        perm[m] = group_sign_flip(sums.S[:, j], n_m, n_perm, rng_perm, batch=perm_batch)
    sup = holm(
        [perm[m].p for m in metrics], alpha, method="holm", trusted=[trust[m] for m in metrics]
    )

    tost_p = {}
    for j, m in enumerate(metrics):
        if j in degenerate:  # D-209: both legs p := 1
            tost_p[m] = {"studentized": 1.0, "percentile": 1.0}
            continue
        ms, ss = draws.rstar[:, j], draws.sestar[:, j]
        tost_p[m] = {
            "studentized": tost_p_studentized(draws.m_hat[j], draws.se_hat[j], ms, ss, margins[m]),
            "percentile": tost_p_percentile(ms, margins[m]),
        }
    tost = holm_tost(
        [tost_p[m] for m in metrics], alpha, method="holm", trusted=[trust[m] for m in metrics]
    )

    rows = {}
    for j, m in enumerate(metrics):
        ms, ss = draws.rstar[:, j], draws.sestar[:, j]
        level = tost[j].level
        c = float(draws.m_hat[j])
        d = delta[:, j]
        d = d[np.isfinite(d)]
        if j in degenerate:
            tost_interval = {"studentized": (c, c), "percentile": (c, c)}
            verdict, n_dropped = DEGENERATE_VERDICT, 0
            note = (
                f"delta = {c!r} on {m} in all {int(sums.n_complete[j])} complete cases "
                f"({sums.n_clusters} groups); TOST undetermined (D-209)"
            )
        else:
            si = studentized_interval(draws.m_hat[j], draws.se_hat[j], ms, ss, level)
            tost_interval = {
                "studentized": (si.low, si.high),
                "percentile": percentile_interval(ms, level),
            }
            verdict, n_dropped, note = tost[j].verdict, si.n_dropped, ""
        rows[m] = ContrastRow(
            metric=m,
            n_complete=int(sums.n_complete[j]),
            mean_delta=float(draws.m_hat[j]),
            ci=percentile_interval(ms, ci_level),
            ci_level=float(ci_level),
            p_perm=perm[m].p,
            p_perm_mc_se=perm[m].mc_se,
            perm_exact=perm[m].exact,
            p_perm_borderline=bool(
                abs(perm[m].p - alpha / (len(metrics) - sup.step[j] + 1)) <= 2 * perm[m].mc_se
            ),
            p_holm_adjusted=float(sup.adjusted[j]),
            superiority_rejected=bool(sup.rejected[j]),
            tost_p=tost_p[m],
            tost_step=tost[j].step,
            tost_level=level,
            tost_interval=tost_interval,
            tost_verdict=verdict,
            n_dropped_studentized=n_dropped,
            n_zero_den=int(draws.zero_den[j]),
            tie_rate=float(np.mean(d == 0)),
            trusted=bool(trust[m]),
            n_boot=int(n_boot),
            n_perm=int(n_perm),
            degenerate=j in degenerate,
            degenerate_note=note,
        )
    return ContrastResult(rows=rows, superiority=sup, tost=tost, alpha=float(alpha))


@dataclass(frozen=True)
class PairedInterval:
    mean_delta: float
    low: float
    high: float
    n_complete: int


def paired_intervals(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    clusters: Any,
    n_resamples: int,
    level: float,
    rng: np.random.Generator,
) -> dict[str, PairedInterval]:
    """Percentile intervals of mean(a - b) per metric, one shared draw (e.g. the D-031 monitor)."""
    metrics = list(a)
    delta, _ = _delta_matrix(a, b, metrics)
    sums = cluster_sums(delta, None, clusters)
    draws = bootstrap_draws(sums, draw_indices(rng, sums.n_clusters, n_resamples))
    out = {}
    for j, m in enumerate(metrics):
        lo, hi = percentile_interval(draws.rstar[:, j], level)
        out[m] = PairedInterval(float(draws.m_hat[j]), lo, hi, int(sums.n_complete[j]))
    return out
