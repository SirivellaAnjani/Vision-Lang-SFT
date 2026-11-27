"""D-153's two-leg power for S-1 (option M): simulation, table and lookup (track m6).

Model (D-153 item 2; ``research/d153_power_grid_values_choice.md`` Appendix A, ported
unchanged): per-case seed-averaged Delta = case effect + case x seed residual over S = 5 seeds,
true mean 0, true seed effect 0. In unit scale (SD_case = 1) the case effect has variance
1 - rho and each seed's residual variance rho * S. A draw passes D-130's two-leg test iff

    |g| + max(z * sqrt(case), t_df * sqrt(V)) <= delta / SD_case

with case = the case-level variance of the mean, V = the D-126/D-136 MoM variance floored at
``case`` (df n - 1 when floored, Satterthwaite otherwise), z and t at Holm step 1. Every term
scales with SD_case, so one sorted unit-scale statistic W per (n, rho) gives power at any
SD_case / delta = r as P(W <= 1 / r). Power depends on n almost only through sqrt(n), so the
table is indexed by u = SD_case / (delta * sqrt(n)) (the grid file §3.2).

Sufficient statistics per draw (7 numbers), so every rho column reuses the same draws.

D-231 additions (track m6, 2026-11-27; the u-grid functions above stay for ablation A20):
- ``RealisedNPower``: one sorted W column per rho at one realised n, exact in spread, linear in rho
  (D-231 item 4), optionally with a true image effect c * delta (item 5);
- an optional seed-shift term: each seed's shift ~ N(0, sigma_s^2), drawn from its own stream so
  the label's draws never change (``shift_rng``; item 5);
- ``self_check``: the two-part pass rate at a true effect of +-delta (item 4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from vlsft.stats.errors import StatsError

S_SEEDS = 5
STAT_KEYS = ("abar", "ebar", "Saa", "See", "Sae", "Vs", "Re")
SHIFT_KEYS = ("bbar", "Vb", "Seb")  # seed-shift statistics (D-231 item 5)


def draw_stats(
    n: int,
    draws: int,
    rng: np.random.Generator,
    *,
    seeds: int = S_SEEDS,
    chunk: int = 500,
    shift_rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Unit-normal case effects A (n) and residuals E (n x seeds) per draw, reduced.

    With ``shift_rng``, also unit-normal seed shifts b (one per seed) per draw, from that
    separate generator, so the draws from ``rng`` and every statistic built on them are unchanged.
    """
    keys = STAT_KEYS + (SHIFT_KEYS if shift_rng is not None else ())
    out: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    done = 0
    while done < draws:
        m = min(chunk, draws - done)
        A = rng.standard_normal((m, n))
        E = rng.standard_normal((m, n, seeds))
        ei, es, eg = E.mean(2), E.mean(1), E.mean((1, 2))
        if shift_rng is not None:
            b = shift_rng.standard_normal((m, seeds))
            bc = b - b.mean(1, keepdims=True)
            esc = es - es.mean(1, keepdims=True)
            out["bbar"].append(b.mean(1))
            out["Vb"].append(b.var(1, ddof=1))
            out["Seb"].append((bc * esc).sum(1) / (seeds - 1))
        out["abar"].append(A.mean(1))
        out["ebar"].append(eg)
        out["Saa"].append(A.var(1, ddof=1))
        out["See"].append(ei.var(1, ddof=1))
        Ac = A - A.mean(1, keepdims=True)
        Ec = ei - ei.mean(1, keepdims=True)
        out["Sae"].append((Ac * Ec).sum(1) / (n - 1))
        out["Vs"].append(es.var(1, ddof=1))
        res = E - ei[:, :, None] - es[:, None, :] + eg[:, None, None]
        out["Re"].append((res**2).sum((1, 2)) / ((n - 1) * (seeds - 1)))
        done += m
    return {k: np.concatenate(v) for k, v in out.items()}


def w_stat(
    st: dict[str, np.ndarray], n: int, rho: float, alpha: float, *, seeds: int = S_SEEDS
) -> np.ndarray:
    """Unit-scale two-leg statistic; a draw passes at r = SD_case / delta iff W <= 1 / r."""
    if not 0.0 <= rho <= 1.0:
        raise StatsError(f"residual share {rho} outside [0, 1]")
    S = seeds
    zc = stats.norm.ppf(1 - alpha)
    c1, c2 = np.sqrt(1 - rho), np.sqrt(rho * S)
    g = c1 * st["abar"] + c2 * st["ebar"]
    vd = (1 - rho) * st["Saa"] + rho * S * st["See"] + 2 * c1 * c2 * st["Sae"]
    case = vd / n
    seed = rho * S * st["Vs"] / S
    rt = rho * S * st["Re"] / (n * S)
    V = case + seed - rt
    floor = V <= case
    Vf = np.where(floor, case, V)
    den = case**2 / (n - 1) + seed**2 / (S - 1) + rt**2 / ((n - 1) * (S - 1))
    df = np.where(floor, n - 1, Vf**2 / np.where(den > 0, den, 1))
    return np.abs(g) + np.maximum(zc * np.sqrt(case), stats.t.ppf(1 - alpha, df) * np.sqrt(Vf))


def grid_values(spec: dict) -> np.ndarray:
    """``{start, stop, step}`` -> the inclusive grid (rounded to the step's decimals)."""
    start, stop, step = float(spec["start"]), float(spec["stop"]), float(spec["step"])
    if step <= 0 or stop < start:
        raise StatsError(f"bad grid {spec}")
    k = round((stop - start) / step)
    if not np.isclose(start + k * step, stop):
        raise StatsError(f"grid {spec}: stop is not start + k * step")
    return np.round(start + step * np.arange(k + 1), 10)


def power_table(
    n: int,
    u_grid: Sequence[float],
    rho_grid: Sequence[float],
    draws: int,
    rng: np.random.Generator,
    alpha: float,
) -> np.ndarray:
    """Power[u, rho] at n; u = 0 gives 1."""
    st = draw_stats(n, draws, rng)
    u = np.asarray(u_grid, dtype=float)
    out = np.empty((len(u), len(rho_grid)))
    with np.errstate(divide="ignore"):
        inv_r = 1.0 / (u * np.sqrt(n))  # inf at u = 0
    for j, rho in enumerate(rho_grid):
        w = np.sort(w_stat(st, n, float(rho), alpha))
        out[:, j] = np.searchsorted(w, inv_r, side="right") / len(w)
    return out


@dataclass(frozen=True)
class PowerLookup:
    """Bilinear lookup in (u, rho); u above the grid is clamped to its last row."""

    u_grid: np.ndarray
    rho_grid: np.ndarray
    table: np.ndarray

    def __call__(self, u: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Power per (u, rho) pair, and a mask of pairs beyond the u grid (clamped)."""
        u = np.asarray(u, dtype=float)
        rho = np.asarray(rho, dtype=float)
        if np.any(u < 0) or np.any(~np.isfinite(u)):
            raise StatsError("u must be finite and >= 0")
        if np.any(rho < self.rho_grid[0] - 1e-12) or np.any(rho > self.rho_grid[-1] + 1e-12):
            raise StatsError("rho outside the grid")
        beyond = u > self.u_grid[-1]
        uc = np.minimum(u, self.u_grid[-1])
        rc = np.clip(rho, self.rho_grid[0], self.rho_grid[-1])
        i = np.clip(np.searchsorted(self.u_grid, uc, side="right") - 1, 0, len(self.u_grid) - 2)
        j = np.clip(np.searchsorted(self.rho_grid, rc, side="right") - 1, 0, len(self.rho_grid) - 2)
        tu = (uc - self.u_grid[i]) / (self.u_grid[i + 1] - self.u_grid[i])
        tr = (rc - self.rho_grid[j]) / (self.rho_grid[j + 1] - self.rho_grid[j])
        t = self.table
        p = (
            t[i, j] * (1 - tu) * (1 - tr)
            + t[i + 1, j] * tu * (1 - tr)
            + t[i, j + 1] * (1 - tu) * tr
            + t[i + 1, j + 1] * tu * tr
        )
        return p, beyond


# ---- D-231: simulation at the realised n (track m6, 2026-11-27) ----


def two_part(
    st: dict[str, np.ndarray],
    n: int,
    rho: float,
    alpha: float,
    *,
    seeds: int = S_SEEDS,
    q: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-scale (SD_case = 1) observed mean g and two-part leg L per draw.

    A draw passes at x = delta / SD_case under a true effect mu = c * delta iff
    |g + c * x| + L <= x. ``q`` = sigma_s / SD_case adds each seed's shift q * b_s (needs the
    ``SHIFT_KEYS`` statistics). At q = 0, ``|g| + L`` is ``w_stat``.
    """
    if not 0.0 <= rho <= 1.0:
        raise StatsError(f"residual share {rho} outside [0, 1]")
    if q < 0:
        raise StatsError("seed-shift scale q must be >= 0")
    S = seeds
    zc = stats.norm.ppf(1 - alpha)
    c1, c2 = np.sqrt(1 - rho), np.sqrt(rho * S)
    g = c1 * st["abar"] + c2 * st["ebar"]
    vs = rho * S * st["Vs"]  # variance over seeds of the per-seed mean Delta
    if q > 0:
        if "bbar" not in st:
            raise StatsError("the seed-shift term needs draw_stats(..., shift_rng=...)")
        g = g + q * st["bbar"]
        vs = vs + 2 * c2 * q * st["Seb"] + q**2 * st["Vb"]
    vd = (1 - rho) * st["Saa"] + rho * S * st["See"] + 2 * c1 * c2 * st["Sae"]
    case = vd / n
    seed = vs / S
    rt = rho * S * st["Re"] / (n * S)
    V = case + seed - rt
    floor = V <= case
    Vf = np.where(floor, case, V)
    den = case**2 / (n - 1) + seed**2 / (S - 1) + rt**2 / ((n - 1) * (S - 1))
    df = np.where(floor, n - 1, Vf**2 / np.where(den > 0, den, 1))
    L = np.maximum(zc * np.sqrt(case), stats.t.ppf(1 - alpha, df) * np.sqrt(Vf))
    return g, L


def w_shifted(g: np.ndarray, L: np.ndarray, c: float) -> np.ndarray:
    """Smallest x = delta / SD_case at which a draw passes under a true effect c * delta.

    |g + c x| + L <= x  <=>  x >= (g + L) / (1 - c) and x >= (L - g) / (1 + c), for |c| < 1.
    At c = 0 it is |g| + L.
    """
    if not -1.0 < c < 1.0:
        raise StatsError(f"true-effect fraction {c} must be inside (-1, 1)")
    return np.maximum((g + L) / (1 - c), (L - g) / (1 + c))


def pass_rate(g: np.ndarray, L: np.ndarray, x: float, c: float = 0.0) -> float:
    """Direct pass rate at x = delta / SD_case under a true effect c * delta (any c).

    Evaluated as |g / x + c| + L / x <= 1, which is the same condition but stays exact in
    floating point when x is huge (a near-zero SD_case)."""
    if not x > 0:
        raise StatsError("x = delta / SD_case must be > 0")
    return float(np.mean(np.abs(g / x + c) + L / x <= 1.0))


def rho_index(rho_grid: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower column index and linear weight for each rho (inside the grid)."""
    if np.any(rho < rho_grid[0] - 1e-12) or np.any(rho > rho_grid[-1] + 1e-12):
        raise StatsError("rho outside the grid")
    rc = np.clip(rho, rho_grid[0], rho_grid[-1])
    j = np.clip(np.searchsorted(rho_grid, rc, side="right") - 1, 0, len(rho_grid) - 2)
    t = (rc - rho_grid[j]) / (rho_grid[j + 1] - rho_grid[j])
    return j, t


@dataclass(frozen=True)
class RealisedNPower:
    """Power at one realised n: exact in spread (sorted W), linear in rho (D-231 item 4)."""

    n: int
    draws: int
    rho_grid: np.ndarray
    columns: dict[float, np.ndarray]  # true-effect fraction c -> (len(rho_grid), draws), sorted

    @classmethod
    def build(
        cls,
        st: dict[str, np.ndarray],
        n: int,
        rho_grid: Sequence[float],
        alpha: float,
        effects: Sequence[float] = (0.0,),
    ) -> RealisedNPower:
        rg = np.asarray(rho_grid, dtype=float)
        if len(rg) < 2 or np.any(np.diff(rg) <= 0):
            raise StatsError("the rho grid must be increasing, with >= 2 points")
        draws = len(st["abar"])
        cols = {float(c): np.empty((len(rg), draws)) for c in effects}
        for j, rho in enumerate(rg):
            g, L = two_part(st, n, float(rho), alpha)
            for c, col in cols.items():
                col[j] = np.sort(w_shifted(g, L, c))
        return cls(n=n, draws=draws, rho_grid=rg, columns=cols)

    def power(self, x: np.ndarray, rho: np.ndarray, effect: float = 0.0) -> np.ndarray:
        """Power at x = delta / SD_case (inf gives 1) and rho, element by element."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        rho = np.broadcast_to(np.asarray(rho, dtype=float), x.shape)
        if np.any(np.isnan(x)) or np.any(x < 0):
            raise StatsError("x = delta / SD_case must be >= 0")
        cols = self.columns[float(effect)]
        j, t = rho_index(self.rho_grid, rho)
        lo = np.empty_like(x)
        hi = np.empty_like(x)
        for jj in np.unique(j):
            m = j == jj
            lo[m] = np.searchsorted(cols[jj], x[m], side="right")
            hi[m] = np.searchsorted(cols[jj + 1], x[m], side="right")
        return ((1 - t) * lo + t * hi) / self.draws


def seed_shift_table(
    st: dict[str, np.ndarray],
    n: int,
    alpha: float,
    *,
    delta: float,
    sigma_s: float,
    sd_points: np.ndarray,
    rho_grid: np.ndarray,
    rho_cols: Sequence[int],
) -> np.ndarray:
    """Power[SD_case point, rho column] with each seed shifted by N(0, sigma_s^2), Delta units.

    Not scale-free (q = sigma_s / SD_case moves with SD_case), so power is counted directly at
    each SD_case point (D-231 item 5; m6 reading). Columns not in ``rho_cols`` stay NaN.
    """
    out = np.full((len(sd_points), len(rho_grid)), np.nan)
    for i, sd in enumerate(sd_points):
        for j in rho_cols:
            if sd <= 0:
                out[i, j] = 1.0
                continue
            g, L = two_part(st, n, float(rho_grid[j]), alpha, q=sigma_s / sd)
            out[i, j] = pass_rate(g, L, delta / sd)
    return out


def self_check(
    st: dict[str, np.ndarray],
    n: int,
    alpha: float,
    *,
    x_values: Sequence[float],
    rho_values: Sequence[float],
    effects: Sequence[float],
    max_rate: float,
) -> list[dict[str, Any]]:
    """D-231 item 4 (Arnold's null-run check, adapted): pass rate at a true effect of +-delta."""
    rows: list[dict[str, Any]] = []
    for rho in rho_values:
        g, L = two_part(st, n, float(rho), alpha)
        for x in x_values:
            for c in effects:
                r = pass_rate(g, L, float(x), float(c))
                rows.append(
                    {
                        "rho": float(rho),
                        "x": float(x),
                        "effect": float(c),
                        "pass_rate": r,
                        "ok": r <= max_rate,
                    }
                )
    return rows
