"""Paired cluster bootstrap engine (spec M2 §2.1).

Statistic per metric = ratio of sums over the cases in the drawn clusters (I-R1): a mean of
per-case deltas (denominator 1 per case) or a token-averaged loss (denominator = target tokens).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError, require_generator

MIN_RESAMPLES = 1000  # I-R6
# Cases count as "the same value" when they differ by float rounding only: a - b of two unrounded
# scores can differ in the last bit although the true difference is constant (review F-2).
SAME_VALUE_RTOL = 1e-12


@dataclass(frozen=True)
class ClusterSums:
    """Per-cluster sums of numerators ``S`` and denominators ``N`` (G x k), complete cases only."""

    S: np.ndarray
    N: np.ndarray
    labels: np.ndarray
    n_complete: np.ndarray  # cases per metric with finite numerator and denominator
    lo: np.ndarray  # (G, k) smallest per-case ratio in the cluster (+inf if no complete case)
    hi: np.ndarray  # (G, k) largest per-case ratio in the cluster (-inf if no complete case)

    @property
    def n_clusters(self) -> int:
        return int(self.S.shape[0])


def _as_2d(x: Any, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise StatsError(f"{name} must be 1-D or 2-D, got shape {a.shape}")
    return a


def cluster_sums(num: Any, den: Any, clusters: Any) -> ClusterSums:
    """Sum each metric's numerator and denominator within clusters (I-R1, I-R3, I-R6).

    ``num``: n x k (or n) values; NaN = missing for that metric only (D-080).
    ``den``: same shape, or ``None`` for 1 per case (a mean).
    ``clusters``: one hashable id per case (the D-037 group id, or the case id).
    """
    S_case = _as_2d(num, "num")
    n, k = S_case.shape
    N_case = np.ones_like(S_case) if den is None else _as_2d(den, "den")
    if N_case.shape != S_case.shape:
        raise StatsError(f"den shape {N_case.shape} != num shape {S_case.shape}")
    cl = np.asarray(clusters)
    if cl.ndim != 1 or cl.shape[0] != n:
        raise StatsError(f"need one cluster id per case: {cl.shape} for {n} cases")
    if n == 0:
        raise StatsError("no cases")
    if np.any(N_case[np.isfinite(N_case)] < 0):
        raise StatsError("denominators must be non-negative")
    ok = np.isfinite(S_case) & np.isfinite(N_case)
    S_case = np.where(ok, S_case, 0.0)
    N_case = np.where(ok, N_case, 0.0)
    labels, inv = np.unique(cl, return_inverse=True)
    G = labels.shape[0]
    S = np.zeros((G, k))
    N = np.zeros((G, k))
    np.add.at(S, inv, S_case)
    np.add.at(N, inv, N_case)
    # case-level spread, for exact "every case has the same value" tests (I-I4, I-I5; review F-2)
    use = ok & (N_case > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = S_case / np.where(use, N_case, 1.0)
    lo = np.full((G, k), np.inf)
    hi = np.full((G, k), -np.inf)
    np.minimum.at(lo, inv, np.where(use, x, np.inf))
    np.maximum.at(hi, inv, np.where(use, x, -np.inf))
    return ClusterSums(S=S, N=N, labels=labels, n_complete=ok.sum(axis=0), lo=lo, hi=hi)


def draw_indices(rng: np.random.Generator, n_clusters: int, n_resamples: int) -> np.ndarray:
    """Cluster indices, B x G, drawn once per contrast and shared (I-R2).

    The same call SciPy 1.17.1 makes for ``bootstrap(paired=True)``
    (``rng_integers(rng, 0, n, (n_resamples, n))``), so draws equal SciPy's on the same seed.
    """
    require_generator(rng)
    if n_resamples < MIN_RESAMPLES:
        raise StatsError(f"need at least {MIN_RESAMPLES} resamples, got {n_resamples}")
    if n_clusters < 1:
        raise StatsError("need at least one cluster")
    return rng.integers(0, n_clusters, (n_resamples, n_clusters))


def _weights(idx: np.ndarray, G: int) -> np.ndarray:
    """How often each cluster is drawn in each resample (B x G)."""
    B = idx.shape[0]
    flat = (idx + np.arange(B)[:, None] * G).ravel()
    return np.bincount(flat, minlength=B * G).reshape(B, G).astype(float)


@dataclass(frozen=True)
class Draws:
    """Point estimates and resampled values for k metrics."""

    m_hat: np.ndarray  # (k,)
    se_hat: np.ndarray  # (k,) cluster-robust SE of the ratio (I-I3)
    rstar: np.ndarray  # (B, k); NaN where the resample's denominator is 0
    sestar: np.ndarray  # (B, k); exactly 0 where every drawn case has the same value
    zero_den: np.ndarray  # (k,) count of zero-denominator resamples (I-R5)
    degenerate: np.ndarray  # (k,) every complete case has the same value (I-I5)


def _se(W: np.ndarray, S: np.ndarray, N: np.ndarray, m: np.ndarray, den: np.ndarray) -> np.ndarray:
    """se^2 = sum_g w_g (S_g - m N_g)^2 / (sum_g w_g N_g)^2 for one metric (I-I3)."""
    D = S[None, :] - m[:, None] * N[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt((W * D * D).sum(axis=1)) / den


def bootstrap_draws(sums: ClusterSums, idx: np.ndarray) -> Draws:
    """Ratio of sums per resample, plus the per-resample SE for the studentized method."""
    G = sums.n_clusters
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != G:
        raise StatsError(f"index matrix must be B x {G}, got {idx.shape}")
    W = _weights(idx, G)
    num = W @ sums.S
    den = W @ sums.N
    k = sums.S.shape[1]
    tot_S, tot_N = sums.S.sum(axis=0), sums.N.sum(axis=0)
    if np.any(tot_N <= 0):
        raise StatsError("a metric has no complete case")
    m_hat = tot_S / tot_N
    zero = den <= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        rstar = np.where(zero, np.nan, num / np.where(zero, 1.0, den))
    se_hat = np.empty(k)
    sestar = np.empty_like(rstar)
    ones = np.ones((1, G))
    degenerate = np.zeros(k, dtype=bool)
    for j in range(k):
        S, N = sums.S[:, j], sums.N[:, j]
        se_hat[j] = _se(ones, S, N, m_hat[j : j + 1], tot_N[j : j + 1])[0]
        sestar[:, j] = _se(W, S, N, np.nan_to_num(rstar[:, j]), den[:, j])
        # exact zero spread, judged on the cases themselves (I-I4) and on cluster-level ratios
        # (prevents ~1e-17 IEEE-754 sestar blowup when all drawn clusters share an equal mean).
        lo, hi = sums.lo[:, j], sums.hi[:, j]
        finite = np.isfinite(lo)
        tol = SAME_VALUE_RTOL * max(1.0, float(np.abs(np.r_[lo[finite], hi[finite]]).max()))
        has_n = N > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            c_ratio = S / np.where(has_n, N, 1.0)
        c_lo = np.where(has_n, c_ratio, np.inf)
        c_hi = np.where(has_n, c_ratio, -np.inf)
        flat = (
            (hi[idx].max(axis=1) - lo[idx].min(axis=1) <= tol)
            | (c_hi[idx].max(axis=1) - c_lo[idx].min(axis=1) <= tol)
        ) & ~zero[:, j]
        sestar[flat, j] = 0.0
        sestar[zero[:, j], j] = np.nan
        degenerate[j] = bool(hi[finite].max() - lo[finite].min() <= tol)
        if degenerate[j]:
            se_hat[j] = 0.0
    return Draws(
        m_hat=m_hat,
        se_hat=se_hat,
        rstar=rstar,
        sestar=sestar,
        zero_den=zero.sum(axis=0),
        degenerate=degenerate,
    )
