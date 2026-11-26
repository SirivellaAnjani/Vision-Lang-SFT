"""Rule S-1 at P8: D-114 as amended by D-153 (procedure-aware reachability) and D-154 (gate-aware
trigger). Pure functions; the job is ``vlsft.s1``.

Per primary, from the seed-9000 / seed-8000 pair on V (per-case Delta = image - no image, type (i),
D-145; the sign doesn't matter for variances):
- SD_1^2 = pooled single-seed variance; sigma_w^2 = sum (d_i - dbar)^2 / (2 (n - 1)) with
  d_i = Delta_i,9000 - Delta_i,8000 (centred; ``research/pilot_rule_keys_choice.md`` l.494);
- SD_case^2 = max(sigma_w^2 / k, SD_1^2 - sigma_w^2 (1 - 1/k)) (D-114 item 3, k = 5);
- rho = (sigma_w^2 / k) / SD_case^2 (D-153 item 1).
D-114's 10,000-replicate **case** bootstrap gives a (SD_case, rho) pair per replicate; each is
looked up in D-153's power table at u = SD_case / (delta * sqrt(n)), n = n_m^70 and n_m^60.
**Reachable iff P10 of power over replicates >= 0.80** (D-153 item 3).

Reported only: K's verdict (multiplier x SE_U <= delta, SE_U = P90 of SD_case / sqrt(n); D-114 items
4, 6; D-153 item 4), tau^2 = max(0, (Delta-bar_9000 - Delta-bar_8000)^2 / 2 - sigma_w^2 / n) with
its chi^2_1 80% bound (l.497-498), the switch band in SD_case units, the superiority MDE at both n
(D-114 item 9) and the duplicate-group bootstrap (D-114 item 4).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats

from vlsft.stats.errors import StatsError
from vlsft.stats.s1power import PowerLookup

K_SEEDS = 5
POWER_TARGET = 0.80  # D-153 item 3 (split_rule.reachability)
POWER_PCT = 10  # D-153 item 3: P10 of power over replicates
CHI2_1_Q20 = float(stats.chi2.ppf(0.20, 1))  # 0.0642: the chi^2_1 80% upper bound divides by it


def seed_pair(d9: np.ndarray, d8: np.ndarray, k: int = K_SEEDS) -> dict[str, float]:
    """Point estimates from the two pilot seeds' per-case Delta."""
    d9, d8 = np.asarray(d9, float), np.asarray(d8, float)
    n = len(d9)
    if n < 3 or d8.shape != d9.shape:
        raise StatsError("need the same >= 3 cases in both seeds")
    sd1 = (d9.var(ddof=1) + d8.var(ddof=1)) / 2
    sw = (d9 - d8).var(ddof=1) / 2
    sdc = max(sw / k, sd1 - sw * (1 - 1 / k))
    tau2 = max(0.0, (d9.mean() - d8.mean()) ** 2 / 2 - sw / n)
    return {
        "n": n,
        "sd1_sq": float(sd1),
        "sigma_w_sq": float(sw),
        "sd_case": float(np.sqrt(sdc)),
        "rho": float((sw / k) / sdc) if sdc > 0 else 0.0,
        "floor_fired": bool(sw / k >= sd1 - sw * (1 - 1 / k)),
        "tau_sq": float(tau2),
        "tau_sq_chi2_80_upper": float(tau2 / CHI2_1_Q20),
    }


def weighted_sd_rho(
    d9: np.ndarray, d8: np.ndarray, w: np.ndarray, k: int = K_SEEDS
) -> tuple[np.ndarray, np.ndarray]:
    """(SD_case, rho) per replicate; ``w`` = how often each case is drawn (B x n)."""
    W = w.sum(axis=1)

    def wvar(x: np.ndarray) -> np.ndarray:
        m = (w @ x) / W
        return (w * (x[None, :] - m[:, None]) ** 2).sum(axis=1) / (W - 1)

    sd1 = (wvar(d9) + wvar(d8)) / 2
    sw = wvar(d9 - d8) / 2
    sdc = np.maximum(sw / k, sd1 - sw * (1 - 1 / k))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(sdc > 0, (sw / k) / sdc, 0.0)
    return np.sqrt(sdc), np.clip(rho, 0.0, 1.0)


def case_weights(n: int, idx: np.ndarray) -> np.ndarray:
    B = idx.shape[0]
    flat = (idx + np.arange(B)[:, None] * n).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(float)


def group_weights(groups: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Duplicate-group bootstrap as case weights: a case counts as often as its group is drawn."""
    _, inv = np.unique(groups, return_inverse=True)
    return case_weights(int(inv.max()) + 1, idx)[:, inv]


def reach(
    sd_case: np.ndarray, rho: np.ndarray, delta: float, n: float, lookup: PowerLookup
) -> dict[str, Any]:
    u = sd_case / (delta * np.sqrt(n))
    power, beyond = lookup(u, rho)
    p10 = float(np.percentile(power, POWER_PCT))
    return {
        "n": float(n),
        "power_p10": p10,
        "power_p50": float(np.percentile(power, 50)),
        "reachable": p10 >= POWER_TARGET,
        "beyond_grid": int(beyond.sum()),
    }


def metric_s1(
    d9: np.ndarray,
    d8: np.ndarray,
    groups: np.ndarray,
    *,
    delta: float,
    n70: float,
    n60: float,
    lookups: Mapping[str, PowerLookup],
    idx_case: np.ndarray,
    idx_group: np.ndarray,
    multiplier: float,
    se_pct: float,
    alpha_step: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One primary's S-1 read; returns the result and the case-bootstrap replicates."""
    point = seed_pair(d9, d8)
    sd_b, rho_b = weighted_sd_rho(d9, d8, case_weights(len(d9), idx_case))
    sd_g, rho_g = weighted_sd_rho(d9, d8, group_weights(groups, idx_group))
    out: dict[str, Any] = {"delta": delta, "point": point}
    z_mde = float(stats.norm.ppf(1 - alpha_step / 2) + stats.norm.ppf(POWER_TARGET))
    for name, n in (("n70", n70), ("n60", n60)):
        p_power, _ = lookups[name](
            np.array([point["sd_case"] / (delta * np.sqrt(n))]), np.array([point["rho"]])
        )
        se_u = float(np.percentile(sd_b / np.sqrt(n), se_pct))
        out[name] = {
            "M": reach(sd_b, rho_b, delta, n, lookups[name]),
            "point_power": float(p_power[0]),
            "K": {"se_u": se_u, "reachable": multiplier * se_u <= delta},
            "group_bootstrap_report_only": reach(sd_g, rho_g, delta, n, lookups[name]),
            "superiority_mde": z_mde * se_u,
        }
    out["switch_band_sd_case_K"] = [
        delta * np.sqrt(n70) / multiplier,
        delta * np.sqrt(n60) / multiplier,
    ]
    out["M_in_window"] = (not out["n70"]["M"]["reachable"]) and out["n60"]["M"]["reachable"]
    return out, {"sd_case": sd_b, "rho": rho_b}


def choose_split(per_metric: Mapping[str, Mapping[str, Any]], counts: Mapping[str, bool]) -> str:
    """D-114 item 7 + D-154: 60/10/30 iff some counted primary is unreachable at n^70 and
    reachable at n^60."""
    fire = [m for m, r in per_metric.items() if counts[m] and r["M_in_window"]]
    return "60/10/30" if fire else "70/10/20"
