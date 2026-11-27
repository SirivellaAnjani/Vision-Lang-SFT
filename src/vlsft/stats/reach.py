"""D-231: the D-023 validation pilot's "reachable" read (pure functions; the job is
``vlsft.d023_read``; track m6, 2026-11-27).

Per primary, from per-case Delta = image - no image (type (i), D-145) on V:
- **final mode** (the final models' five seeds; binding, D-231 items 2-3):
  SD_case = SD over cases of the five-seed mean Delta; rho = (two-way case x seed residual MS / 5)
  / SD_case^2, clipped to [0, 1]; S_m^2 = variance of the per-seed mean Deltas;
  sigma_s^2 = max(0, S_m^2 - resid MS / C) and its 80% bound max(0, f S_m^2 - resid MS / C),
  f = (S - 1) / chi2_{S-1}(0.20) (2.43 at S = 5);
- **p8 mode** (the two pilot seeds; report-only, never decides): SD_case and rho by D-114 item 3's
  projection to five seeds (``s1rule.seed_pair``), sigma_s^2 from the same formula with S = 2.

Labels (D-231 item 1, the same P10 / P90 rule for every row, item 5):
- **M** (headline claim): reachable iff the 10th percentile, over the 10,000 case-bootstrap
  redraws, of the two-part test's power (``s1power.RealisedNPower`` at the realised n) is >= 0.80;
- **K** (narrower claim, "these 5 models"): reachable iff 3.41 x P90 SE <= delta, with
  SE = SD_case / sqrt n.

Report-only rows (item 5): planned reachable margins at 80/90/95% for M and K; K's and M's power
at a true effect of delta/4 and delta/2; M's power at sigma_s^2 and at its 80% bound. The
duplicate-group bootstrap is reported beside the case bootstrap (item 3).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

from vlsft.stats.errors import StatsError
from vlsft.stats.s1power import RealisedNPower, rho_index, seed_shift_table
from vlsft.stats.s1rule import seed_pair

K_SEEDS = 5
POWER_TARGET = 0.80  # D-153 item 3 / D-231 item 4
POWER_PCT = 10  # P10 of power over redraws
SE_PCT = 90  # P90 of the SE (D-114 item 4)


def round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


def chi2_bound_factor(seeds: int, level: float) -> float:
    """(S - 1) / chi2_{S-1}(1 - level): 2.43 at S = 5, level 0.80 (D-231 item 3)."""
    return float((seeds - 1) / stats.chi2.ppf(1 - level, seeds - 1))


def seed_effect(d: np.ndarray, resid_ms: float, level: float) -> dict[str, float]:
    """sigma_s^2 and its bound from an (n x S) Delta matrix and the residual MS."""
    n, S = d.shape
    s_m2 = float(d.mean(axis=0).var(ddof=1))
    f = chi2_bound_factor(S, level)
    return {
        "s_m_sq": s_m2,
        "sigma_s_sq": max(0.0, s_m2 - resid_ms / n),
        "sigma_s_sq_bound": max(0.0, f * s_m2 - resid_ms / n),
        "bound_factor": f,
        "seed_df": S - 1,
    }


def five_seed_point(d: np.ndarray, level: float) -> dict[str, Any]:
    """Point estimates from the (n x 5) Delta matrix (final mode)."""
    d = np.asarray(d, dtype=float)
    n, S = d.shape
    if S != K_SEEDS or n < 3:
        raise StatsError(f"final mode needs >= 3 cases x {K_SEEDS} seeds, got {d.shape}")
    rm = d.mean(axis=1)
    sd2 = float(rm.var(ddof=1))
    res = d - rm[:, None] - d.mean(axis=0)[None, :] + d.mean()
    resid_ms = float((res**2).sum() / ((n - 1) * (S - 1)))
    rho = float(np.clip((resid_ms / S) / sd2, 0.0, 1.0)) if sd2 > 0 else 0.0
    return {
        "n": n,
        "seeds": S,
        "sd_case": math.sqrt(sd2),
        "rho": rho,
        "rho_unclipped": (resid_ms / S) / sd2 if sd2 > 0 else math.nan,
        "resid_ms": resid_ms,
        "mean_delta": float(d.mean()),
        **seed_effect(d, resid_ms, level),
    }


def five_seed_weighted(d: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(SD_case, rho) per redraw; ``w`` = how often each case is drawn (B x n)."""
    d = np.asarray(d, dtype=float)
    S = d.shape[1]
    W = w.sum(axis=1)
    rm = d.mean(axis=1)
    m = (w @ rm) / W
    sd2 = (w * (rm[None, :] - m[:, None]) ** 2).sum(axis=1) / (W - 1)
    e = d - rm[:, None]
    ms = (w @ e) / W[:, None]
    ss = w @ (e**2).sum(axis=1) - W * (ms**2).sum(axis=1)
    rms = np.maximum(ss, 0.0) / ((W - 1) * (S - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(sd2 > 0, (rms / S) / sd2, 0.0)
    return np.sqrt(sd2), np.clip(rho, 0.0, 1.0)


def two_seed_point(d: np.ndarray, level: float) -> dict[str, Any]:
    """P8 mode: D-114 item 3's projection to five seeds, plus sigma_s^2 with S = 2."""
    d = np.asarray(d, dtype=float)
    if d.shape[1] != 2:
        raise StatsError(f"p8 mode needs 2 seeds, got {d.shape[1]}")
    pt = seed_pair(d[:, 0], d[:, 1])
    resid_ms = pt["sigma_w_sq"]  # the two-way residual MS at S = 2
    return {
        "n": pt["n"],
        "seeds": 2,
        "projected_to": K_SEEDS,
        "sd_case": pt["sd_case"],
        "rho": pt["rho"],
        "floor_fired": pt["floor_fired"],
        "resid_ms": resid_ms,
        "mean_delta": float(d.mean()),
        **seed_effect(d, resid_ms, level),
    }


def k_power(delta: float, se: float, mu: float, alpha: float) -> float:
    """K's closed form: power of the case-level z TOST at SE ``se`` under a true effect mu."""
    if se <= 0:
        return 1.0
    z = stats.norm.ppf(1 - alpha)
    p = stats.norm.cdf((delta - mu) / se - z) - stats.norm.cdf((-delta - mu) / se + z)
    return float(max(0.0, p))


def p10(power: np.ndarray) -> float:
    return float(np.percentile(power, POWER_PCT))


def m_margin(power_at: Callable[[float], float], target: float, start: float) -> float:
    """Smallest margin d with power_at(d) >= target (power_at is non-decreasing in d)."""
    hi = max(start, 1e-12)
    for _ in range(200):
        if power_at(hi) >= target:
            break
        hi *= 2
    else:
        raise StatsError("planned margin: power never reaches the target")
    lo = 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_at(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def bilinear_sd_rho(
    table: np.ndarray, sd_points: np.ndarray, rho_grid: np.ndarray, sd: np.ndarray, rho: np.ndarray
) -> np.ndarray:
    """Interpolate a Power[SD point, rho column] table (SD inside the points' range)."""
    if len(sd_points) == 1:
        i = np.zeros(len(sd), dtype=int)
        ts = np.zeros(len(sd))
        sp = np.concatenate([sd_points, sd_points])
        tab = np.vstack([table, table])
    else:
        if np.any(sd < sd_points[0] - 1e-12) or np.any(sd > sd_points[-1] + 1e-12):
            raise StatsError("SD_case outside the seed-shift grid")
        sp, tab = sd_points, table
        i = np.clip(np.searchsorted(sp, sd, side="right") - 1, 0, len(sp) - 2)
        ts = np.clip((sd - sp[i]) / (sp[i + 1] - sp[i]), 0.0, 1.0)
    j, tr = rho_index(rho_grid, rho)
    out = (
        tab[i, j] * (1 - ts) * (1 - tr)
        + tab[i + 1, j] * ts * (1 - tr)
        + tab[i, j + 1] * (1 - ts) * tr
        + tab[i + 1, j + 1] * ts * tr
    )
    if np.any(np.isnan(out)):
        raise StatsError("seed-shift table has no value at a needed rho column")
    return out


def needed_rho_cols(rho_grid: np.ndarray, rho: np.ndarray) -> list[int]:
    j, _ = rho_index(rho_grid, rho)
    return sorted({int(x) for x in j} | {int(x) + 1 for x in j})


def sd_grid(sd: np.ndarray, points: int) -> np.ndarray:
    lo, hi = float(np.min(sd)), float(np.max(sd))
    return np.array([lo]) if hi <= lo else np.linspace(lo, hi, points)


def seed_shift_power(
    st: dict[str, np.ndarray],
    power: RealisedNPower,
    sigma_s: float,
    *,
    alpha: float,
    delta: float,
    sd_b: np.ndarray,
    rho_b: np.ndarray,
    sd_points: int,
) -> np.ndarray:
    """M's power per case redraw when each seed shifts by N(0, sigma_s^2) (D-231 item 5).

    sigma_s = 0 is the label's exact lookup. Otherwise power is counted on ``sd_points``
    SD_case values spanning the redraws, then interpolated in SD_case and rho (m6 reading).
    """
    with np.errstate(divide="ignore"):
        x = np.where(sd_b > 0, delta / sd_b, np.inf)
    if sigma_s == 0:
        return power.power(x, rho_b)
    pts = sd_grid(sd_b, sd_points)
    tab = seed_shift_table(
        st,
        power.n,
        alpha,
        delta=delta,
        sigma_s=sigma_s,
        sd_points=pts,
        rho_grid=power.rho_grid,
        rho_cols=needed_rho_cols(power.rho_grid, rho_b),
    )
    return bilinear_sd_rho(tab, pts, power.rho_grid, sd_b, rho_b)


def labels(
    sd_b: np.ndarray,
    rho_b: np.ndarray,
    *,
    delta: float,
    n: int,
    power: RealisedNPower,
    multiplier: float,
) -> dict[str, Any]:
    """M and K labels from one set of redraws (case or group)."""
    with np.errstate(divide="ignore"):
        x = np.where(sd_b > 0, delta / sd_b, np.inf)
    pw = power.power(x, rho_b)
    se90 = float(np.percentile(sd_b / math.sqrt(n), SE_PCT))
    return {
        "M": {
            "power_p10": p10(pw),
            "power_p50": float(np.percentile(pw, 50)),
            "reachable": p10(pw) >= POWER_TARGET,
        },
        "K": {"se_p90": se90, "reachable": multiplier * se90 <= delta},
    }


def metric_read(
    point: Mapping[str, Any],
    sd_b: np.ndarray,
    rho_b: np.ndarray,
    sd_g: np.ndarray,
    rho_g: np.ndarray,
    *,
    delta: float,
    n: int,
    n_unrounded: float,
    power: RealisedNPower,
    seed_shift_power: Callable[[float], np.ndarray],
    alpha: float,
    multiplier: float,
    power_levels: Sequence[float],
    k_multipliers: Sequence[float],
    effect_fractions: Sequence[float],
) -> dict[str, Any]:
    """One primary's D-023 read. ``seed_shift_power(sigma_s)`` gives power per case redraw."""
    case = labels(sd_b, rho_b, delta=delta, n=n, power=power, multiplier=multiplier)
    group = labels(sd_g, rho_g, delta=delta, n=n, power=power, multiplier=multiplier)
    se90 = case["K"]["se_p90"]
    with np.errstate(divide="ignore"):
        inv_sd = np.where(sd_b > 0, 1.0 / sd_b, np.inf)

    def m_p10_at(d: float, effect: float = 0.0) -> float:
        return p10(power.power(d * inv_sd, rho_b, effect))

    x_pt = math.inf if point["sd_case"] <= 0 else delta / point["sd_case"]
    planned = {
        "M": {f"{lv:.2f}": m_margin(m_p10_at, lv, delta) for lv in power_levels},
        "K": {f"{lv:.2f}": k * se90 for lv, k in zip(power_levels, k_multipliers, strict=True)},
    }
    true_effect = {
        f"{c:g}": {
            "mu": c * delta,
            "K_power": k_power(delta, se90, c * delta, alpha),
            "M_power_p10": m_p10_at(delta, c),
        }
        for c in effect_fractions
    }
    sig = {"sigma_s_sq": point["sigma_s_sq"], "sigma_s_sq_bound": point["sigma_s_sq_bound"]}
    seed_rows = {
        k: {"sigma_s_sq": v, "M_power_p10": p10(seed_shift_power(math.sqrt(v)))}
        for k, v in sig.items()
    }
    out = {
        "delta": delta,
        "n_realised": n,
        "n_unrounded": n_unrounded,
        "point": dict(point),
        "point_power_M": float(power.power([x_pt], [point["rho"]])[0]),
        "M": case["M"],
        "K": case["K"],
        "group_bootstrap_report_only": group,
        "report_only": {
            "planned_margin": planned,
            "true_effect": true_effect,
            "seed_effect": seed_rows,
        },
    }
    # D-231 / synthesis §6: M reachable with K not should not happen beyond simulation noise.
    out["m_without_k"] = bool(case["M"]["reachable"] and not case["K"]["reachable"])
    return out
