"""Benjamini-Hochberg step-up at q (D-079 secondaries, D-102 subgroups, D-118 estimate F, D-255's
reliance family; plan sections 7.6, 7.12, 8)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError


def bh(pvalues: Sequence[float], q: float) -> dict[str, Any]:
    """Reject p_(1..k) for the largest k with p_(k) <= k q / m; BH-adjusted p (monotone)."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise StatsError("BH needs a non-empty 1-D list of p-values")
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise StatsError("p-values must be in [0, 1]")
    if not 0 < q < 1:
        raise StatsError(f"q must be in (0, 1), got {q}")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    thresh = q * np.arange(1, m + 1) / m
    below = np.nonzero(ranked <= thresh)[0]
    k = int(below.max()) + 1 if below.size else 0
    rejected = np.zeros(m, dtype=bool)
    rejected[order[:k]] = True
    adj_sorted = np.minimum.accumulate((m * ranked / np.arange(1, m + 1))[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adj_sorted, 1.0)
    thresholds = np.empty(m)
    thresholds[order] = thresh
    return {
        "rejected": rejected.tolist(),
        "adjusted": adjusted.tolist(),
        "step_threshold": thresholds.tolist(),
        "q": q,
        "m": m,
    }
