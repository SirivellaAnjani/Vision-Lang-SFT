"""Group sign-flip permutation test (spec M2 §2.3; D-038, D-130, D-163; considerations B55).

Input = per-group sums of delta over complete cases; flipping a group's sign flips all its cases
together (D-130). SciPy computes the p-value (B55: SciPy's +1 and its two-sided convention).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy import stats

from vlsft.stats.errors import StatsError, require_generator


@dataclass(frozen=True)
class PermutationResult:
    p: float
    mc_se: float  # Monte Carlo SE of the two-sided p; 0 when enumerated exactly (D-163)
    exact: bool
    n_resamples: int


def group_sign_flip(
    group_sums: np.ndarray,
    n_total: int,
    n_resamples: int,
    rng: np.random.Generator,
    *,
    batch: int,
) -> PermutationResult:
    """Two-sided sign-flip p of the mean delta (sum of group sums / n_total).

    The caller's generator is copied, not advanced, so every metric of a contrast sees the same
    flips (I-P4). ``batch`` bounds memory; it must divide ``n_resamples`` (I-P6).
    """
    require_generator(rng)
    gs = np.asarray(group_sums, dtype=float)
    if gs.ndim != 1 or gs.size == 0 or not np.all(np.isfinite(gs)):
        raise StatsError("group sums must be a non-empty finite 1-D array")
    if gs.size < 2:
        raise StatsError(f"group sign-flip needs at least 2 groups, got {gs.size}")
    if n_total <= 0:
        raise StatsError("n_total must be positive")
    if n_resamples <= 0 or batch <= 0 or n_resamples % batch != 0:
        raise StatsError(
            f"n_resamples ({n_resamples}) must be a positive multiple of batch ({batch})"
        )
    exact = gs.size <= n_resamples.bit_length() and (1 << gs.size) <= n_resamples

    def statistic(x: np.ndarray, axis: int) -> np.ndarray:
        return x.sum(axis=axis) / n_total

    res = stats.permutation_test(
        (gs,),
        statistic,
        permutation_type="samples",
        vectorized=True,
        n_resamples=n_resamples,
        alternative="two-sided",
        batch=batch,
        rng=copy.deepcopy(rng),
    )
    p = float(res.pvalue)
    mc_se = 0.0 if exact else float(np.sqrt(max(p * (2.0 - p), 0.0) / n_resamples))
    return PermutationResult(p=p, mc_se=mc_se, exact=exact, n_resamples=n_resamples)
