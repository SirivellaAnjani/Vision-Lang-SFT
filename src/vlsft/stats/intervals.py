"""Percentile and studentized intervals and TOST p-values (spec M2 §2.2; D-038).

The verdict of a TOST comes from p only (I-H5); intervals are reported, never compared with the
margin. Quantiles use linear interpolation, the rule SciPy 1.17.1 uses for ``method='percentile'``
(I-I1), so our percentile interval equals SciPy's on the same draws.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vlsft.stats.errors import StatsError, check_level


def _finite(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise StatsError("no finite resampled values")
    return v


def _delta(delta: float) -> float:
    if not float(delta) > 0:
        raise StatsError(f"equivalence margin must be > 0, got {delta!r}")
    return float(delta)


def percentile_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """Equal-tailed percentile interval (I-I1)."""
    a = (1.0 - check_level(level)) / 2.0
    lo, hi = np.quantile(_finite(values), [a, 1.0 - a], method="linear")
    return float(lo), float(hi)


@dataclass(frozen=True)
class StudentizedInterval:
    low: float
    high: float
    n_used: int
    n_dropped: int  # resamples with zero (or undefined) SE, dropped and counted (I-I4)


def _t(m_hat: float, se_hat: float, mstar: np.ndarray, sestar: np.ndarray):
    if not se_hat > 0:
        raise StatsError("studentized method needs se_hat > 0 (degenerate data: caller's job)")
    ms, ss = np.asarray(mstar, dtype=float), np.asarray(sestar, dtype=float)
    keep = np.isfinite(ms) & np.isfinite(ss) & (ss > 0)
    if not keep.any():
        raise StatsError("every resample has zero SE")
    return (ms[keep] - m_hat) / ss[keep], int(keep.sum()), int((~keep).sum())


def studentized_interval(
    m_hat: float, se_hat: float, mstar: np.ndarray, sestar: np.ndarray, level: float
) -> StudentizedInterval:
    """Bootstrap-t: [m - q_{1-a}(t*) se, m - q_a(t*) se] (I-I2)."""
    a = (1.0 - check_level(level)) / 2.0
    t, used, dropped = _t(m_hat, se_hat, mstar, sestar)
    q_lo, q_hi = np.quantile(t, [a, 1.0 - a], method="linear")
    return StudentizedInterval(
        low=float(m_hat - q_hi * se_hat),
        high=float(m_hat - q_lo * se_hat),
        n_used=used,
        n_dropped=dropped,
    )


def tost_p_percentile(values: np.ndarray, delta: float) -> float:
    """max(share of R* <= -delta, share of R* >= +delta) (I-I6)."""
    d = _delta(delta)
    v = _finite(values)
    return float(max(np.mean(v <= -d), np.mean(v >= d)))


def tost_p_studentized(
    m_hat: float, se_hat: float, mstar: np.ndarray, sestar: np.ndarray, delta: float
) -> float:
    """max(share t* >= (m+delta)/se, share t* <= (m-delta)/se) over kept resamples (I-I7)."""
    d = _delta(delta)
    t, _, _ = _t(m_hat, se_hat, mstar, sestar)
    return float(max(np.mean(t >= (m_hat + d) / se_hat), np.mean(t <= (m_hat - d) / se_hat)))
