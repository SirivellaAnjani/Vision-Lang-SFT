"""Copy measures on empty outputs, the analysis part (D-180 items 2-5, narrowed by D-241; plan
section 11 "Copy measures on an empty output"; ledger item H-20261130-1637-migration-41).

Per-case measures come from ``vlsft.copy_measures.case_measures`` (D-040), which already gives
coverage, density and compression NaN for an output with 0 copy tokens (D-180 item 1, ``13a805b``).

- **Comparison (item 2):** arm a vs arm b on the cases defined in both arms per seed pair (K3), with
  a retention count per arm; the difference is the mean over those (case, seed) pairs of a - b.
  Descriptive (not D-130's every-run rule).
- **Bounds (item 3), only when any output has 0 copy tokens:** coverage with the empties set to 0
  and to 1 (the difference's extreme combinations: a's empties at 0 with b's at 1, and the
  reverse), density with empties set to 0 (one-sided), compression never imputed.
- **Label (item 4):** "sensitive to empty outputs" if the arms' 0-token rates differ by more than
  ``gap_points`` (``analysis.final.copy_empty_gap_points``, candidate 2) or if the coverage bounds
  for the arm difference include 0 while the main estimate doesn't.
- **The five "empty" sets (item 5 + D-241):** raw ``""``; empty after ``normalize_ws``; 0 copy
  tokens; D-080 item 4's "too short"; empty per scored form (e.g. a bare ``XXXX`` is empty only
  in the stripped form).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from vlsft.stats.errors import StatsError

EMPTY_LABEL = "sensitive to empty outputs"


def _diff(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("nan"), 0
    return float(np.mean(a[ok] - b[ok])), int(ok.sum())


def compare(
    arm_a: Mapping[str, np.ndarray],
    arm_b: Mapping[str, np.ndarray],
    *,
    gap_points: float,
) -> dict[str, Any]:
    """``arm_x`` maps ``coverage``, ``density``, ``compression`` and ``n_tokens`` to (n, S) arrays
    (NaN = undefined or no row); seeds are paired by column (K3)."""
    for k in ("coverage", "density", "compression", "n_tokens"):
        if k not in arm_a or k not in arm_b or np.shape(arm_a[k]) != np.shape(arm_b[k]):
            raise StatsError(f"both arms need a {k} array of one shape")
    ta = np.asarray(arm_a["n_tokens"], dtype=float)
    tb = np.asarray(arm_b["n_tokens"], dtype=float)
    empty_a, empty_b = ta == 0, tb == 0
    rate_a = float(np.mean(empty_a[np.isfinite(ta)]))
    rate_b = float(np.mean(empty_b[np.isfinite(tb)]))
    any_empty = bool(empty_a.any() or empty_b.any())
    out: dict[str, Any] = {
        "zero_token_rate": {"a": rate_a, "b": rate_b, "gap_points": 100 * abs(rate_a - rate_b)},
        "any_empty": any_empty,
    }
    main = {}
    for k in ("coverage", "density", "compression"):
        a, b = np.asarray(arm_a[k], dtype=float), np.asarray(arm_b[k], dtype=float)
        d, n = _diff(a, b)
        main[k] = {
            "difference": d,
            "n_pairs": n,
            "retained_a": int(np.isfinite(a).sum()),
            "retained_b": int(np.isfinite(b).sum()),
        }
    out["main"] = main
    if not any_empty:
        out["bounds"] = None
        out["label"] = None
        return out
    ca, cb = np.asarray(arm_a["coverage"], float), np.asarray(arm_b["coverage"], float)
    # pairs whose two outputs are each either defined or empty (no other missingness)
    usable = (np.isfinite(ca) | empty_a) & (np.isfinite(cb) | empty_b)

    def fill(x: np.ndarray, empty: np.ndarray, v: float) -> np.ndarray:
        return np.where(empty, v, x)

    lo, _ = _diff(
        np.where(usable, fill(ca, empty_a, 0.0), np.nan),
        np.where(usable, fill(cb, empty_b, 1.0), np.nan),
    )
    hi, _ = _diff(
        np.where(usable, fill(ca, empty_a, 1.0), np.nan),
        np.where(usable, fill(cb, empty_b, 0.0), np.nan),
    )
    da, db = np.asarray(arm_a["density"], float), np.asarray(arm_b["density"], float)
    dens0, _ = _diff(
        np.where(usable, fill(da, empty_a, 0.0), np.nan),
        np.where(usable, fill(db, empty_b, 0.0), np.nan),
    )
    out["bounds"] = {
        "coverage_difference": [lo, hi],
        "density_difference_empties_0": dens0,
        "density_note": "one-sided: empties set to 0 only",
        "compression": "never imputed",
    }
    main_cov = main["coverage"]["difference"]
    crosses = lo <= 0 <= hi and not (main_cov == 0 or np.isnan(main_cov))
    rate_gap = 100 * abs(rate_a - rate_b) > gap_points
    out["label"] = EMPTY_LABEL if (rate_gap or crosses) else None
    out["label_reasons"] = {"zero_token_rate_gap": rate_gap, "coverage_bounds_cross_0": crosses}
    return out


def empty_sets(
    outputs: np.ndarray,
    n_tokens: np.ndarray,
    too_short: np.ndarray,
    empty_stripped: np.ndarray,
) -> dict[str, int]:
    """D-180 item 5 + D-241: counts of the five "empty" sets over one arm's (n, S) outputs."""
    from vlsft.data.text import model_input_text

    o = np.asarray(outputs, dtype=object)
    have = np.array([[x is not None for x in row] for row in o])
    raw = np.array([[x == "" for x in row] for row in o])
    norm = np.array([[x is not None and model_input_text(x) == "" for x in row] for row in o])
    tok = np.asarray(n_tokens, dtype=float) == 0
    short = np.array([[bool(x) for x in row] for row in np.asarray(too_short, dtype=object)])
    strip = np.array([[bool(x) for x in row] for row in np.asarray(empty_stripped, dtype=object)])
    return {
        "n_outputs": int(have.sum()),
        "raw_empty_string": int((raw & have).sum()),
        "empty_after_normalize_ws": int((norm & have).sum()),
        "zero_copy_tokens": int((tok & have).sum()),
        "too_short": int((short & have).sum()),
        "empty_in_stripped_form": int((strip & have).sum()),
    }
