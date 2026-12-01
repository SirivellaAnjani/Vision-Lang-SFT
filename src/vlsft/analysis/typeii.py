"""Type (ii), the secondary, separately controlled contrast: best image+text (A1 with its image)
vs best text-only (Bt) (plan section 7.3; D-126, D-128, D-130, D-135, D-146, D-147, D-211, D-253).

- Per-case score: the difference of the two arms' seed means (D-126), oriented so positive = the
  image+text model is better (GREEN counts: Bt - A1, D-077); complete cases across all 10 runs.
- **"These models" decider (D-128):** the unpaired exact permutation over all 252 splits of the 10
  models, two-sided, statistic = the difference of the arms' seed means (each model's mean over the
  complete cases). Reported beside: both arms' seed SDs and the worst-case size; secondary, a
  paired-t interval on the 5 seed-paired differences.
- Case-level TOST on the per-case score (studentized + percentile over D-037 groups at the Holm
  step levels; its own Holm family, D-135, D-211).
- **Procedure:** MoM with D-126's term (reading R-4), superiority Holm on max(p_252, p_MoM), TOST on
  max of 3 (D-130, D-145).
- Gate on Bt's outputs at this family's step level (D-147, D-211), through ``gate_fn``.
- Wording (D-253): "best text-only vs best image+text with equal tuning of the learning rate; other
  settings shared".
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft.analysis.table import BT, IMAGE, LOWER_IS_BETTER, Cell, Table, complete_cases
from vlsft.analysis.typei import (
    FAMILY_SIZE,
    PERM_BATCH,
    ConditionFn,
    GateFn,
    contrast_core,
    degenerate_notes_for,
)
from vlsft.analysis.worst_case import DEFAULT_QUANTILE, GREEN_METRIC, green_worst_case_data
from vlsft.stats import mom
from vlsft.stats.errors import StatsError

WORDING = (
    "best text-only vs best image+text with equal tuning of the learning rate; other settings "
    "shared"
)
WORST_CASE_SIZE = "worst-case size ≈ 0.057 / 0.078 at seed-SD ratios 2 / 4 (D-128)"
TOL = 1e-12


def exact_252(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided exact permutation p over every split of the pooled models into two groups of the
    arms' sizes; statistic = mean(x) - mean(y) (D-128). Ties within a relative 1e-12 count as at
    least as extreme."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise StatsError("each arm needs >= 2 finite model means")
    pool = np.concatenate([x, y])
    obs = abs(x.mean() - y.mean())
    tol = TOL * max(1.0, float(np.abs(pool).max()))
    n, k = pool.size, x.size
    hits = total = 0
    for idx in itertools.combinations(range(n), k):
        mask = np.zeros(n, dtype=bool)
        mask[list(idx)] = True
        stat = abs(pool[mask].mean() - pool[~mask].mean())
        hits += stat >= obs - tol
        total += 1
    return hits / total


def paired_t(d: Sequence[float], level: float = 0.95) -> dict[str, float]:
    d = np.asarray(d, dtype=float)
    m, s, n = float(d.mean()), float(d.std(ddof=1)), d.size
    h = float(sps.t.ppf(0.5 + level / 2, n - 1)) * s / np.sqrt(n)
    return {"mean": m, "low": m - h, "high": m + h, "level": level, "n_pairs": int(n)}


def type_ii(
    table: Table,
    metrics: Sequence[str],
    *,
    margins: Mapping[str, float],
    strict: Mapping[str, float],
    grids: Mapping[str, Sequence[float]],
    alpha: float,
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    image: Cell = IMAGE,
    text_only: Cell = BT,
    form: str | None = None,
    trusted: Mapping[str, bool] | None = None,
    gate_fn: GateFn | None = None,
    condition_fn: ConditionFn | None = None,
    family_size: int | None = FAMILY_SIZE,
    perm_batch: int = PERM_BATCH,
    worst_case_quantile: float = DEFAULT_QUANTILE,
) -> dict[str, Any]:
    groups = table.cases.group
    deltas, moms, p252, extra = {}, {}, {}, {}
    for m in metrics:
        a, b = table.values(m, image, form), table.values(m, text_only, form)
        if m in LOWER_IS_BETTER:  # orient: positive = the image+text model is better
            a, b = -a, -b
        ok = complete_cases(a, b)
        if ok.sum() < 2:
            raise StatsError(f"{m}: fewer than 2 cases complete in all runs")
        # the per-case score is mean_s(a) - mean_s(b); as an (n, S) matrix of seed-paired
        # differences its seed mean is exactly that score
        d = np.where(ok[:, None], a - b, np.nan)
        deltas[m] = d
        moms[m] = mom.mom_type_ii(a[ok], b[ok], groups[ok])
        ma, mb = a[ok].mean(axis=0), b[ok].mean(axis=0)
        p252[m] = exact_252(ma, mb)
        extra[m] = {
            "model_means_image": [float(v) for v in ma],
            "model_means_text_only": [float(v) for v in mb],
            "seed_sd_image": float(ma.std(ddof=1)),
            "seed_sd_text_only": float(mb.std(ddof=1)),
            "p_252": p252[m],
            "paired_t": paired_t(ma - mb),
            "worst_case_size": WORST_CASE_SIZE,
        }
    worst_case: dict[str, Mapping[str, Any]] = {}
    if GREEN_METRIC in metrics:
        wc_data = green_worst_case_data(
            table, image, text_only, form=form, quantile=worst_case_quantile
        )
        if wc_data is not None:
            wc_a = -wc_data["imputed_a"]
            wc_b = -wc_data["imputed_b"]
            wc_ma, wc_mb = wc_a.mean(axis=0), wc_b.mean(axis=0)
            worst_case[GREEN_METRIC] = wc_data | {
                "mom": mom.mom_type_ii(wc_a, wc_b, groups),
                "models_p": exact_252(wc_ma, wc_mb),
            }
    out = contrast_core(
        deltas,
        groups,
        margins=margins,
        strict=strict,
        grids=grids,
        alpha=alpha,
        n_boot=n_boot,
        n_perm=n_perm,
        rng_boot=rng_boot,
        rng_perm=rng_perm,
        rng_two_level=None,
        moms=moms,
        trusted=trusted,
        models_p=p252,
        gate_fn=gate_fn,
        condition_fn=condition_fn,
        degenerate_notes=degenerate_notes_for(table, deltas, image, text_only),
        family_size=family_size,
        perm_batch=perm_batch,
        worst_case=worst_case or None,
    )
    for m in metrics:
        out["metrics"][m]["type_ii"] = extra[m]
        tm = out["metrics"][m]["these_models"]
        tm["decider"] = "252-split exact permutation (D-128)"
        tm["p_mc_se"], tm["borderline"] = 0.0, False  # exact enumeration: no Monte Carlo error
        if out["metrics"][m].get("worst_case") is not None:
            out["metrics"][m]["worst_case"]["these_models"]["decider"] = (
                "252-split exact permutation (D-128)"
            )
    out["contrast"] = {
        "image": list(image),
        "text_only": list(text_only),
        "form": form or table.primary_form,
        "seeds": list(table.seeds),
    }
    out["wording"] = WORDING
    out["per_case_labels"] = "none; a continuous per-case Delta plot only (D-127 item 7)"
    return out
