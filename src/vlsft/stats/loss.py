"""Token-averaged validation loss and paired loss differences (spec M2 §2.6; guide §4 item 1).

"Target tokens" are every supervised label position; under D-162 the target ends
``<impression><|im_end|>\\n``, so the newline counts. M2 sums what F5 (M3) hands it.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices


def _check_case_loss(nll: Any, tok: Any) -> tuple[np.ndarray, np.ndarray]:
    x, t = np.asarray(nll, dtype=float), np.asarray(tok, dtype=float)
    if x.shape != t.shape or x.ndim != 1 or x.size == 0:
        raise StatsError("need one summed NLL and one token count per case")
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise StatsError("per-case NLL must be finite and non-negative")
    if np.any(t <= 0) or np.any(t != np.round(t)):
        raise StatsError("token counts must be positive integers")
    return x, t


def token_loss(nll: Any, tok: Any) -> float:
    """L = sum NLL / sum target tokens over the cases (I-L1): a ratio of sums."""
    x, t = _check_case_loss(nll, tok)
    return float(x.sum() / t.sum())


@dataclass(frozen=True)
class LossDiff:
    point: float  # L(x) - L(y)
    low: float
    high: float
    draws: np.ndarray = field(repr=False)  # resampled differences, for reports and tests


def loss_differences(
    series: Mapping[Hashable, tuple[Any, Any]],
    pairs: Sequence[tuple[Hashable, Hashable]],
    *,
    clusters: Any,
    n_resamples: int,
    level: float,
    rng: np.random.Generator,
) -> dict[tuple[Hashable, Hashable], LossDiff]:
    """Percentile intervals of L(x) - L(y) for each pair, all from one draw (I-L2, I-L3)."""
    labels = list(series)
    cols = [_check_case_loss(*series[k]) for k in labels]
    n = cols[0][0].size
    if any(c[0].size != n for c in cols):
        raise StatsError("every series needs the same cases")
    sums = cluster_sums(
        np.column_stack([c[0] for c in cols]), np.column_stack([c[1] for c in cols]), clusters
    )
    draws = bootstrap_draws(sums, draw_indices(rng, sums.n_clusters, n_resamples))
    pos = {k: i for i, k in enumerate(labels)}
    out = {}
    for x, y in pairs:
        diff = draws.rstar[:, pos[x]] - draws.rstar[:, pos[y]]
        lo, hi = percentile_interval(diff, level)
        out[(x, y)] = LossDiff(
            point=float(draws.m_hat[pos[x]] - draws.m_hat[pos[y]]), low=lo, high=hi, draws=diff
        )
    return out
