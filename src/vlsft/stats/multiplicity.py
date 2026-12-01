"""Holm for the superiority family and the Holm TOST family (spec M2 §2.4; D-145, D-038, D-080).

An untrusted test (D-080 item 7) counts as not rejected; it is tested as p = 1, so it sorts last
(after trusted tests on ties) and the family size stays the same (I-H7; the ordering is a Tier 1
coding choice, review T-2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from vlsft.stats.errors import StatsError

METHODS = ("holm",)
TOST_METHODS = ("studentized", "percentile")


def _check(method: str, alpha: float, m: int, trusted: Sequence[bool] | None) -> list[bool]:
    if method not in METHODS:
        raise StatsError(f"unknown multiple-testing method {method!r}; allowed {METHODS}")
    if not 0 < alpha < 1:
        raise StatsError(f"alpha must be in (0, 1), got {alpha!r}")
    if m == 0:
        raise StatsError("empty family")
    t = [True] * m if trusted is None else [bool(x) for x in trusted]
    if len(t) != m:
        raise StatsError("one trusted flag per test")
    return t


@dataclass(frozen=True)
class HolmResult:
    rejected: list[bool]
    adjusted: list[float]
    step: list[int]  # 1-based step of each input test in the sorted order
    family_size: int


def holm(
    pvalues: Sequence[float], alpha: float, *, method: str, trusted: Sequence[bool] | None = None
) -> HolmResult:
    """Holm step-down: reject while p_(j) <= alpha / (m - j + 1) (I-H1-I-H3)."""
    m = len(pvalues)
    t = _check(method, alpha, m, trusted)
    p = np.array([float(x) if ok else 1.0 for x, ok in zip(pvalues, t, strict=True)])
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise StatsError("p-values must be in [0, 1]")
    order = np.lexsort((~np.array(t), p))  # untrusted after trusted on ties (review F-7)
    rejected = [False] * m
    adjusted = [0.0] * m
    step = [0] * m
    running = 0.0
    stopped = False
    for j, i in enumerate(order, start=1):
        running = max(running, min(1.0, (m - j + 1) * p[i]))
        adjusted[i] = running
        step[i] = j
        if not stopped and t[i] and p[i] <= alpha / (m - j + 1):
            rejected[i] = True
        else:
            stopped = True
    return HolmResult(rejected=rejected, adjusted=adjusted, step=step, family_size=m)


@dataclass(frozen=True)
class TostVerdict:
    order_key: float  # max of the method p-values (D-145, analysis.tost_family)
    step: int
    alpha_step: float
    level: float  # 1 - 2 * alpha_step: 0.96667 / 0.95 / 0.90 for m = 3
    passes: dict[str, bool]
    verdict: str


def holm_tost(
    p_by_method: Sequence[Mapping[str, float]],
    alpha: float,
    *,
    method: str,
    trusted: Sequence[bool] | None = None,
) -> list[TostVerdict]:
    """Holm over the TOST family; a method passes iff p <= alpha_step (I-H4, I-H5).

    Both pass -> ``equivalent``; one -> ``undetermined_method_disagreement`` (Holm stops);
    none -> ``not_shown_equivalent`` (Holm stops); after a stop -> ``not_tested_holm_stopped``;
    untrusted -> ``untrusted_not_rejected``.
    """
    m = len(p_by_method)
    t = _check(method, alpha, m, trusted)
    if alpha >= 0.5:
        raise StatsError(f"TOST alpha must be in (0, 0.5) so 1 - 2*alpha > 0, got {alpha!r}")
    for pm, ok in zip(p_by_method, t, strict=True):
        if set(pm) != set(TOST_METHODS):
            raise StatsError(f"need p-values for exactly {TOST_METHODS}, got {sorted(pm)}")
        if ok:
            vals = np.array([float(v) for v in pm.values()])
            if np.any(~np.isfinite(vals)) or np.any((vals < 0) | (vals > 1)):
                raise StatsError(f"TOST p-values must be finite and in [0, 1], got {dict(pm)}")
    keys = [
        max(float(v) for v in pm.values()) if ok else 1.0
        for pm, ok in zip(p_by_method, t, strict=True)
    ]
    order = np.lexsort((~np.array(t), np.array(keys)))  # untrusted last on ties (F-7)
    out: list[TostVerdict | None] = [None] * m
    stopped = False
    for j, i in enumerate(order, start=1):
        a_j = alpha / (m - j + 1)
        passes = {k: float(v) <= a_j for k, v in p_by_method[i].items()}
        if not t[i]:
            verdict = "untrusted_not_rejected"
            stopped = True
        elif stopped:
            verdict = "not_tested_holm_stopped"
        elif all(passes.values()):
            verdict = "equivalent"
        elif any(passes.values()):
            verdict = "undetermined_method_disagreement"
            stopped = True
        else:
            verdict = "not_shown_equivalent"
            stopped = True
        out[i] = TostVerdict(
            order_key=float(keys[i]),
            step=j,
            alpha_step=a_j,
            level=1.0 - 2.0 * a_j,
            passes=passes,
            verdict=verdict,
        )
    return [v for v in out if v is not None]
