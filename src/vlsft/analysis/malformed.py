"""Malformed outputs and their contribution to the type (i) Delta (D-240, owed item C-2; plan
sections 5.3, 7.2a, 11, 14).

- **Malformed (D-240):** an output that is empty after D-091's strip (the score row's
  ``output_empty`` in the stripped form), cap-hit (D-093, ``hit_cap``), too short (D-080 item 4,
  ``too_short``) or failing ``is_english`` (D-093 P1, ``vlsft.pchecks.is_english``). Counted per
  condition x seed; counting opens no Delta. Fluent refusals pass ``is_english`` and are not
  malformed (§14).
- **Contribution, always reported per primary (§7.2a):** with M = cases whose image-withheld output
  was malformed in >= 1 seed (share y) and W the rest, mean Delta = c_M + c_W (c_M = y x mean Delta
  on M; c_W = (1 - y) x mean Delta on W), each with a D-037 cluster-bootstrap 95% interval on the
  primary's bootstrap indices; the fixed sentence; a percentage only when the primary's type (i)
  superiority at the "these models" level is significant and c_M, c_W share a sign.
- **Retention diagnostic (D-130, §11):** cases left out of a metric's complete-case set, split by
  why the missing value is missing: an empty or a too-short output, or another reason (a judge parse
  failure), per condition.
- **Well-formed-only view (§14):** the cases where neither condition is malformed in any seed;
  descriptive only (the mask is returned; the caller re-runs the D-130 paired test on it).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vlsft.analysis.table import Cell, Table
from vlsft.pchecks import is_english
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval

SENTENCE = (
    "of the mean Δ of {v}, {c_m} comes from the {y}% of cases whose image-withheld output was "
    "malformed in at least one seed, and {c_w} from the rest (n = {n})"
)


def malformed(
    table: Table, cell: Cell, *, stripped_form: str = "stripped"
) -> dict[str, np.ndarray]:
    """(n, S) float flags (1/0, NaN where the run has no row) and their four parts."""
    out_empty = table.score_field("output_empty", cell, stripped_form)
    too_short = table.score_field("too_short", cell, stripped_form)
    hit_cap = table.gen_field("hit_cap", cell)
    text = table.outputs(cell)
    shape = out_empty.shape
    parts = {k: np.full(shape, np.nan) for k in ("empty", "cap_hit", "too_short", "non_english")}
    flag = np.full(shape, np.nan)
    for ij in np.ndindex(shape):
        if out_empty[ij] is None or text[ij] is None:
            continue
        if hit_cap[ij] is None or too_short[ij] is None:
            raise StatsError(f"cell {cell}: a row lacks hit_cap or too_short")
        e, c, s = bool(out_empty[ij]), bool(hit_cap[ij]), bool(too_short[ij])
        ne = (not e) and not is_english(str(text[ij]))  # an empty output is counted as empty
        parts["empty"][ij], parts["cap_hit"][ij] = float(e), float(c)
        parts["too_short"][ij], parts["non_english"][ij] = float(s), float(ne)
        flag[ij] = float(e or c or s or ne)
    return {"malformed": flag, **parts}


def counts(flags: dict[str, np.ndarray], seeds: list[int]) -> dict[str, Any]:
    """Per seed: rows, malformed, and each part (a case can be in several parts)."""
    out = {}
    for j, s in enumerate(seeds):
        col = flags["malformed"][:, j]
        have = np.isfinite(col)
        out[str(s)] = {"n_rows": int(have.sum()), "malformed": int(np.nansum(col))} | {
            k: int(np.nansum(v[:, j])) for k, v in flags.items() if k != "malformed"
        }
    return out


def contribution(
    delta: np.ndarray,
    malformed_comparator: np.ndarray,
    groups: np.ndarray,
    idx: np.ndarray,
    *,
    significant_models: bool,
) -> dict[str, Any]:
    """c_M + c_W on the primary's complete cases, with 95% intervals on the shared indices."""
    d = np.asarray(delta, dtype=float)
    mal = np.asarray(malformed_comparator, dtype=float)
    ok = np.all(np.isfinite(d), axis=1)
    if not ok.any():
        raise StatsError("no complete case")
    dbar = np.where(ok, d.mean(axis=1), 0.0)
    in_m = ok & (np.nan_to_num(mal, nan=0.0).max(axis=1) > 0)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = int(inv.max()) + 1
    if idx.shape[1] != G:
        raise StatsError(f"index draw has {idx.shape[1]} groups, the table {G}")
    n_g = np.bincount(inv, weights=ok.astype(float), minlength=G)
    m_g = np.bincount(inv, weights=in_m.astype(float), minlength=G)
    sm_g = np.bincount(inv, weights=np.where(in_m, dbar, 0.0), minlength=G)
    sw_g = np.bincount(inv, weights=np.where(ok & ~in_m, dbar, 0.0), minlength=G)
    n = n_g.sum()
    y, c_m, c_w = m_g.sum() / n, sm_g.sum() / n, sw_g.sum() / n
    W = np.stack([np.bincount(r, minlength=G) for r in idx]).astype(float)
    nb = W @ n_g
    with np.errstate(invalid="ignore", divide="ignore"):
        yb, cmb, cwb = (W @ m_g) / nb, (W @ sm_g) / nb, (W @ sw_g) / nb

    def ci(x: np.ndarray) -> list[float]:
        return list(percentile_interval(x[np.isfinite(x)], 0.95))

    v = c_m + c_w
    pct = None
    if significant_models and c_m * c_w > 0 and v != 0:
        pct = 100.0 * c_m / v
    sentence = SENTENCE.format(
        n=int(n), v=f"{v:.4g}", c_m=f"{c_m:.4g}", y=f"{100 * y:.1f}", c_w=f"{c_w:.4g}"
    )
    if pct is not None:
        sentence += f" ({pct:.0f}% of the mean Δ)"
    return {
        "n_complete": int(n),
        "n_malformed_cases": int(m_g.sum()),
        "y": y,
        "y_ci95": ci(yb),
        "c_M": c_m,
        "c_M_ci95": ci(cmb),
        "c_W": c_w,
        "c_W_ci95": ci(cwb),
        "mean_delta": v,
        "percentage_c_M": pct,
        "sentence": sentence,
    }


def well_formed_mask(*flag_arrays: np.ndarray) -> np.ndarray:
    """(n,) cases where no condition is malformed in any seed (missing rows don't count as
    malformed; the D-130 complete-case rule removes them anyway)."""
    ok = np.ones(flag_arrays[0].shape[0], dtype=bool)
    for f in flag_arrays:
        ok &= ~(np.nan_to_num(np.asarray(f, dtype=float), nan=0.0).max(axis=1) > 0)
    return ok


def retention(table: Table, metric: str, cells: list[Cell], form: str | None = None) -> dict:
    """D-130 retention diagnostic: per cell, missing values of ``metric`` split by cause."""
    out = {}
    for cell in cells:
        v = table.values(metric, cell, form)
        empty = table.score_field("output_empty", cell, form)
        short = table.score_field("too_short", cell, form)
        miss = ~np.isfinite(v)
        n_empty = n_short = n_other = n_norow = 0
        for ij in zip(*np.nonzero(miss), strict=True):
            if empty[ij] is None:
                n_norow += 1
            elif empty[ij]:
                n_empty += 1
            elif short[ij]:
                n_short += 1
            else:
                n_other += 1
        out["/".join(str(x) for x in cell)] = {
            "missing_values": int(miss.sum()),
            "empty_output": n_empty,
            "too_short_output": n_short,
            "other": n_other,
            "no_row": n_norow,
            "cases_with_any_missing": int(np.any(miss, axis=1).sum()),
        }
    return out
