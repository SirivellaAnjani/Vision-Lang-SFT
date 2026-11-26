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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from vlsft.stats.errors import StatsError

S_SEEDS = 5
STAT_KEYS = ("abar", "ebar", "Saa", "See", "Sae", "Vs", "Re")


def draw_stats(
    n: int, draws: int, rng: np.random.Generator, *, seeds: int = S_SEEDS, chunk: int = 500
) -> dict[str, np.ndarray]:
    """Unit-normal case effects A (n) and residuals E (n x seeds) per draw, reduced."""
    out: dict[str, list[np.ndarray]] = {k: [] for k in STAT_KEYS}
    done = 0
    while done < draws:
        m = min(chunk, draws - done)
        A = rng.standard_normal((m, n))
        E = rng.standard_normal((m, n, seeds))
        ei, es, eg = E.mean(2), E.mean(1), E.mean((1, 2))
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
