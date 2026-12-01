"""The method-of-moments (MoM) crossed variance: the "SFT procedure" leg (D-126, D-130, D-136).

Within-model (type i, D-126 as amended by D-136), Delta is the (C x S) per-case, per-seed matrix:

    V = case piece + var(seed means) / S - overlap,  floored at the case piece

- case piece = (G/(G-1)) * sum_k (sum over group k of (rowmean_i - grand mean))^2 / C^2, the
  cluster-robust (D-037 groups, D-100) variance of the mean of the seed-averaged Delta;
- seed piece = the sample variance (ddof 1) of the S per-seed means, over S;
- overlap (D-136) = (G/(G-1)) * (S/(S-1)) * sum_k sum_s r_ks^2 / (C*S)^2, r_ks = the sum of the
  two-way residuals Delta_is - rowmean_i - colmean_s + grand over group k's cases in seed s;
- Satterthwaite df on the signed sum, df G-1 (case), S-1 (seed), (G-1)(S-1) (overlap).

Separately trained (type ii; D-126's term, reading R-4 confirmed by D-256; D-136 not applied):
a and b are (C x S) score matrices of the two arms with seeds paired by integer:

    V = case piece of the per-case seed-mean difference + (var_s(a) + var_s(b)) / S
        - 2 * MSE / (C * S),  floored at the case piece,

MSE = the pooled two-way residual mean square of both arms (df 2(C-1)(S-1)). The case piece is
cluster-robust over D-037 groups as in type (i) (D-126: "cluster-robust case piece").

Reference implementations: ``research/tables/stats_5seeds_open_items_sim.py`` ``mom_cluster``
(cluster x seed overlap, D-136) and ``research/tables/stats_5seeds_mom_interval_sim.py``
``mom_ii`` (type ii). The procedure leg is t-based (D-130 amends D-038).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sps

from vlsft.stats.errors import StatsError


@dataclass(frozen=True)
class MoM:
    estimate: float
    var: float
    se: float
    df: float
    floor_fired: bool
    case_piece: float
    seed_piece: float
    overlap: float
    n_cases: int
    n_groups: int
    n_seeds: int
    seed_means: tuple[float, ...]  # per-seed mean Delta (type i) or difference (type ii)
    sigma2_seed: float  # D-126 item 4: the seed variance component, floored at 0

    def as_dict(self) -> dict:
        return asdict(self)


def _satterthwaite(v: float, terms: list[tuple[float, float]]) -> float:
    den = sum(x * x / d for x, d in terms if d > 0)
    return v * v / den if den > 0 else float("inf")


def _groups(groups: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    g = np.asarray(groups)
    if g.shape != (n,):
        raise StatsError(f"groups has shape {g.shape}, need ({n},)")
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    if G < 2:
        raise StatsError("the MoM case piece needs at least 2 D-037 groups")
    return inv, G


def _check(d: np.ndarray, name: str) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    if d.ndim != 2 or d.shape[1] < 2 or d.shape[0] < 2:
        raise StatsError(f"{name} must be (cases >= 2) x (seeds >= 2), got {d.shape}")
    if not np.all(np.isfinite(d)):
        raise StatsError(f"{name} has missing values: the MoM leg is complete-case (D-130)")
    return d


def _case_piece(x: np.ndarray, inv: np.ndarray, G: int) -> float:
    sums = np.bincount(inv, weights=x - x.mean(), minlength=G)
    return float(G / (G - 1) * (sums**2).sum() / x.size**2)


def mom_type_i(delta: np.ndarray, groups: np.ndarray) -> MoM:
    """D-126 + D-136, within-model. ``delta`` is (C, S), complete cases only."""
    d = _check(delta, "delta")
    C, S = d.shape
    inv, G = _groups(groups, C)
    grand, rm, cm = float(d.mean()), d.mean(axis=1), d.mean(axis=0)
    case = _case_piece(rm, inv, G)
    vc = float(cm.var(ddof=1))
    seed = vc / S
    resid = d - rm[:, None] - cm[None, :] + grand
    mse = float((resid**2).sum() / ((C - 1) * (S - 1)))
    r_ks = np.vstack([np.bincount(inv, weights=resid[:, s], minlength=G) for s in range(S)])
    overlap = float((G / (G - 1)) * (S / (S - 1)) * (r_ks**2).sum() / (C * S) ** 2)
    raw = case + seed - overlap
    v = max(raw, case)
    df = _satterthwaite(v, [(case, G - 1), (seed, S - 1), (-overlap, (G - 1) * (S - 1))])
    return MoM(
        estimate=grand,
        var=v,
        se=float(np.sqrt(v)),
        df=df,
        floor_fired=raw < case,
        case_piece=case,
        seed_piece=seed,
        overlap=overlap,
        n_cases=C,
        n_groups=G,
        n_seeds=S,
        seed_means=tuple(float(x) for x in cm),
        sigma2_seed=max(0.0, vc - mse / C),  # D-231 item 3's seed effect estimate
    )


def mom_type_ii(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> MoM:
    """D-126's separately trained form (reading R-4): estimate = mean(a) - mean(b)."""
    a, b = _check(a, "a"), _check(b, "b")
    if a.shape != b.shape:
        raise StatsError(f"arms differ in shape: {a.shape} vs {b.shape}")
    C, S = a.shape
    inv, G = _groups(groups, C)
    diff_case = a.mean(axis=1) - b.mean(axis=1)
    case = _case_piece(diff_case, inv, G)
    va, vb = float(a.mean(axis=0).var(ddof=1)), float(b.mean(axis=0).var(ddof=1))

    def resid(y: np.ndarray) -> np.ndarray:
        return y - y.mean(axis=1, keepdims=True) - y.mean(axis=0, keepdims=True) + y.mean()

    mse = float(((resid(a) ** 2).sum() + (resid(b) ** 2).sum()) / (2 * (C - 1) * (S - 1)))
    overlap = 2 * mse / (C * S)
    raw = case + (va + vb) / S - overlap
    v = max(raw, case)
    df = _satterthwaite(
        v,
        [(case, G - 1), (va / S, S - 1), (vb / S, S - 1), (-overlap, 2 * (C - 1) * (S - 1))],
    )
    seed_means = a.mean(axis=0) - b.mean(axis=0)
    return MoM(
        estimate=float(a.mean() - b.mean()),
        var=v,
        se=float(np.sqrt(v)),
        df=df,
        floor_fired=raw < case,
        case_piece=case,
        seed_piece=(va + vb) / S,
        overlap=overlap,
        n_cases=C,
        n_groups=G,
        n_seeds=S,
        seed_means=tuple(float(x) for x in seed_means),
        sigma2_seed=max(0.0, va + vb - 2 * mse / C),
    )


def p_value(m: MoM) -> float:
    """Two-sided t-test of mean = 0 (the MoM superiority leg, D-130)."""
    if m.se == 0:
        return 1.0 if m.estimate == 0 else 0.0
    return float(2 * sps.t.sf(abs(m.estimate) / m.se, m.df))


def interval(m: MoM, level: float) -> tuple[float, float]:
    """Two-sided ``level`` t interval; for TOST at Holm step alpha_step use level 1 - 2*alpha."""
    h = float(sps.t.ppf(0.5 + level / 2, m.df)) * m.se
    return (m.estimate - h, m.estimate + h)


def tost_p(m: MoM, delta: float) -> float:
    """TOST p of the MoM leg: the larger of the two one-sided t p-values against +-delta."""
    if delta <= 0:
        raise StatsError(f"delta must be > 0, got {delta}")
    if m.se == 0:
        return 0.0 if abs(m.estimate) < delta else 1.0
    lo = sps.t.sf((m.estimate + delta) / m.se, m.df)  # H0: mean <= -delta
    hi = sps.t.cdf((m.estimate - delta) / m.se, m.df)  # H0: mean >= +delta
    return float(max(lo, hi))
