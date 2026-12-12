"""Secondary metrics and the empty-output / zero-entity views (plan sections 5.2, 7.2, 7.3, 7.6,
11, 14; D-079, D-130, D-172 R4, D-241, D-242).

- **Secondary family (D-079, §7.6):** per secondary metric, the D-130 paired test's "these models"
  decider (group sign-flip on the seed-averaged Delta, complete cases) and a percentile 95% CI;
  BH at q = 0.10 within the family. The family's membership is passed in by the job.
- **D-241 (BERTScore on empty outputs, §11):** the main number is RadEval's value (an empty string
  scores ≈ -1.996). Only when any scored string (per form) in any run of the contrast is empty:
  (a) radsum-0 view (empties set to 0) and (b) complete-case view (a case empty in any run is
  dropped from every run), each re-running the D-130 paired test; the BH-swap label (swap the
  view's p into BERTScore's slot, family size and other p unchanged, q = 0.10; "sensitive to empty
  outputs" only if BERTScore's own decision changes; per contrast and form). Report-only: the
  empty rate per arm (pooled over runs, per-seed maximum), C_E, D and C_E/D (C_E always shown), the
  count and minimum of non-empty outputs with ``bertscore_f1`` < 0, a common-case mask for claims
  that two metrics disagree.
- **D-242 (zero-entity references, §7.2):** a ``radgraph_partial`` equivalence pass also needs both
  TOST legs of the conditional view (cases whose reference has >= 1 RadGraph-XL entity) at the same
  Holm-step level, and D-147's gate on that case set; otherwise "undetermined: not robust to
  zero-entity references" (Holm steps on with the full-set p, R-2). It can only remove a pass.
  Cases whose flag is unknown (RadGraph skipped the pair, ``rg_ref_zero_entities`` None) are left
  out of the conditional view and counted.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from vlsft.analysis.bh import bh
from vlsft.analysis.table import Cell, Table, complete_cases, oriented_delta
from vlsft.analysis.typei import PERM_BATCH, seed_averaged
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import (
    percentile_interval,
    studentized_interval,
    tost_p_percentile,
    tost_p_studentized,
)
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums

ZERO_ENTITY_TEXT = "undetermined: not robust to zero-entity references"
EMPTY_LABEL = "sensitive to empty outputs"
BERTSCORE = "bertscore_f1"


def paired_test(
    dbar: np.ndarray,
    groups: np.ndarray,
    idx: np.ndarray,
    rng_perm: np.random.Generator,
    n_perm: int,
    *,
    batch: int = PERM_BATCH,
) -> dict[str, Any]:
    """D-130's "these models" decider on a per-case score (NaN = left out): group sign-flip p and
    a percentile 95% CI on the family's shared indices."""
    ok = np.isfinite(dbar)
    if not ok.any():
        raise StatsError("no complete case")
    sums = cluster_sums(dbar, None, groups)
    if idx.shape[1] != sums.n_clusters:
        raise StatsError(f"index draw has {idx.shape[1]} groups, the table {sums.n_clusters}")
    keep = sums.N[:, 0] > 0
    n_active_groups = int(keep.sum())
    if n_active_groups < 2:
        raise StatsError(f"paired_test needs at least 2 active groups, got {n_active_groups}")
    dr = bootstrap_draws(sums, idx)
    pr = group_sign_flip(sums.S[keep, 0], int(ok.sum()), n_perm, rng_perm, batch=batch)
    return {
        "n": int(ok.sum()),
        "n_groups": n_active_groups,
        "mean_delta": float(dr.m_hat[0]),
        "ci95": list(percentile_interval(dr.rstar[:, 0], 0.95)),
        "p": pr.p,
        "p_mc_se": pr.mc_se,
    }


def secondary_family(
    table: Table,
    metrics: Sequence[str],
    image: Cell,
    comparator: Cell,
    idx: np.ndarray,
    rng_perm: np.random.Generator,
    *,
    n_perm: int,
    q: float = 0.10,
    form: str | None = None,
    batch: int = PERM_BATCH,
) -> dict[str, Any]:
    """D-079: each secondary's paired test, then BH at q over the family."""
    rows = {}
    for m in metrics:
        dbar = seed_averaged(oriented_delta(table, m, image, comparator, form))
        rows[m] = paired_test(dbar, table.cases.group, idx, rng_perm, n_perm, batch=batch)
    b = bh([rows[m]["p"] for m in metrics], q)
    for j, m in enumerate(metrics):
        rows[m] |= {"bh_rejected": b["rejected"][j], "bh_adjusted": b["adjusted"][j]}
    return {"metrics": rows, "order": list(metrics), "q": q, "label": "exploratory (D-079)"}


def _empty(table: Table, cell: Cell, form: str) -> np.ndarray:
    e = table.score_field("output_empty", cell, form)
    return np.array([[np.nan if v is None else float(bool(v)) for v in row] for row in e])


def bertscore_views(
    table: Table,
    image: Cell,
    comparator: Cell,
    family: Mapping[str, Any],
    idx: np.ndarray,
    rng_perm: np.random.Generator,
    *,
    n_perm: int,
    form: str,
    batch: int = PERM_BATCH,
) -> dict[str, Any]:
    """D-241 for one contrast and one scored form. ``family`` is ``secondary_family``'s result
    for the same contrast and form (it must hold BERTScore)."""
    order = list(family["order"])
    if BERTSCORE not in order:
        raise StatsError("the D-079 family has no BERTScore slot")
    e_img, e_cmp = _empty(table, image, form), _empty(table, comparator, form)
    any_empty = bool(np.nansum(e_img) + np.nansum(e_cmp) > 0)
    rates = {}
    for name, e, cell in (("image", e_img, image), ("comparator", e_cmp, comparator)):
        per_seed = [float(np.nanmean(e[:, j])) for j in range(e.shape[1])]
        vals = table.values(BERTSCORE, cell, form)
        nonempty = (e == 0.0) & np.isfinite(vals)
        neg = nonempty & (vals < 0)
        rates[name] = {
            "cell": list(cell),
            "empty_rate_pooled": float(np.nanmean(e)),
            "empty_rate_max_seed": max(per_seed),
            "n_nonempty_below_0": int(neg.sum()),
            "share_nonempty_below_0": float(neg.sum() / nonempty.sum()) if nonempty.any() else None,
            "cases_dropped_by_complete_case": int(np.any(e == 1.0, axis=1).sum()),
            "min_nonempty": float(np.min(vals[neg])) if neg.any() else None,
        }
    out: dict[str, Any] = {"form": form, "any_empty": any_empty, "empty_rates": rates}
    main_d = oriented_delta(table, BERTSCORE, image, comparator, form)
    dbar = seed_averaged(main_d)
    drop = np.any(e_img == 1.0, axis=1) | np.any(e_cmp == 1.0, axis=1)
    n = int(np.isfinite(dbar).sum())
    c_e = float(np.nansum(np.where(drop, dbar, np.nan))) / n
    d_all = float(np.nanmean(dbar))
    out["empty_driven"] = {
        "C_E": c_e,
        "D": d_all,
        "C_E_over_D": c_e / d_all if d_all else None,
        "n_E": int((drop & np.isfinite(dbar)).sum()),
        "n": n,
    }
    if not any_empty:
        out["views"] = None
        out["label"] = None
        return out
    a = table.values(BERTSCORE, image, form)
    b = table.values(BERTSCORE, comparator, form)
    radsum = seed_averaged(np.where(e_img == 1.0, 0.0, a) - np.where(e_cmp == 1.0, 0.0, b))
    cc = np.where(drop, np.nan, dbar)
    views = {
        "radsum_0": paired_test(
            radsum, table.cases.group, idx, copy.deepcopy(rng_perm), n_perm, batch=batch
        ),
        "complete_case": paired_test(
            cc, table.cases.group, idx, copy.deepcopy(rng_perm), n_perm, batch=batch
        )
        | {"retention": {"kept": int(np.isfinite(cc).sum()), "dropped": int(drop.sum())}},
    }
    j = order.index(BERTSCORE)
    base = [family["metrics"][m]["p"] for m in order]
    main_rej = bh(base, family["q"])["rejected"][j]
    changed = []
    for name, v in views.items():
        swapped = list(base)
        swapped[j] = v["p"]
        rej = bh(swapped, family["q"])["rejected"][j]
        v["bh_rejected_if_swapped"] = rej
        if rej != main_rej:
            changed.append(name)
    out["views"] = views
    out["label"] = EMPTY_LABEL if changed else None
    out["label_views"] = changed
    return out


def common_case_mask(
    table: Table, metrics: Sequence[str], cells: Sequence[Cell], form: str | None = None
) -> np.ndarray:
    """D-241: cases scored by every named metric in every run of the named cells."""
    return complete_cases(*[table.values(m, c, form) for m in metrics for c in cells])


# ----- D-242 -----


def entity_mask(table: Table, cell: Cell, form: str | None = None) -> dict[str, Any]:
    """(n,) True where the case's reference has >= 1 RadGraph-XL entity. The flag is the score
    rows' ``rg_ref_zero_entities`` (reference only, so equal across runs); None = unknown."""
    f = table.score_field("rg_ref_zero_entities", cell, form)
    mask = np.zeros(table.cases.n, dtype=bool)
    unknown = 0
    for i, row in enumerate(f):
        vals = {bool(v) for v in row if v is not None}
        if len(vals) > 1:
            raise StatsError(f"case {table.cases.ids[i]}: the zero-entity flag differs across runs")
        if not vals:
            unknown += 1
        else:
            mask[i] = not vals.pop()
    return {
        "mask": mask,
        "n_with_entity": int(mask.sum()),
        "n_unknown": unknown,
        "n_zero_entity": int(table.cases.n - mask.sum() - unknown),
    }


def conditional_tost(
    dbar: np.ndarray,
    cond: np.ndarray,
    groups: np.ndarray,
    idx: np.ndarray,
    delta: float,
    level: float,
) -> dict[str, Any]:
    """Both TOST legs (studentized, percentile; D-038) on the conditional case set, at ``level``,
    on the family's shared index draw."""
    x = np.where(np.asarray(cond, dtype=bool), dbar, np.nan)
    ok = np.isfinite(x)
    n_cond = int(ok.sum())
    if n_cond < 2:
        return {
            "n": n_cond,
            "mean": float(x[ok][0]) if n_cond == 1 else float("nan"),
            "degenerate": True,
            "passed": False,
            "p": {"studentized": 1.0, "percentile": 1.0},
            "level": level,
        }
    sums = cluster_sums(x, None, groups)
    dr = bootstrap_draws(sums, idx)
    m, se = float(dr.m_hat[0]), float(dr.se_hat[0])
    alpha = (1 - level) / 2
    if dr.degenerate[0]:
        return {
            "n": n_cond,
            "mean": m,
            "degenerate": True,
            "passed": False,
            "p": {"studentized": 1.0, "percentile": 1.0},
            "level": level,
        }
    p = {
        "studentized": tost_p_studentized(m, se, dr.rstar[:, 0], dr.sestar[:, 0], delta),
        "percentile": tost_p_percentile(dr.rstar[:, 0], delta),
    }
    si = studentized_interval(m, se, dr.rstar[:, 0], dr.sestar[:, 0], level)
    return {
        "n": n_cond,
        "mean": m,
        "degenerate": False,
        "level": level,
        "p": p,
        "interval": {
            "studentized": [si.low, si.high],
            "percentile": list(percentile_interval(dr.rstar[:, 0], level)),
        },
        "passed": all(v <= alpha + 1e-15 for v in p.values()),
    }


def zero_entity_condition(
    dbar: np.ndarray,
    cond: np.ndarray,
    groups: np.ndarray,
    idx: np.ndarray,
    *,
    delta: float,
    level: float,
    gate_fn: Callable[[np.ndarray, float], Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """D-242 at one family's step level: the conditional TOST plus D-147's gate on that case set
    (``gate_fn(case_mask, level)``); ``holds`` False -> the pass reads ZERO_ENTITY_TEXT."""
    t = conditional_tost(dbar, cond, groups, idx, delta, level)
    case_mask = np.asarray(cond, dtype=bool) & np.isfinite(dbar)
    if int(case_mask.sum()) < 2:
        g = (
            {"passed": False, "n_cases": int(case_mask.sum()), "fail_wording": ZERO_ENTITY_TEXT}
            if gate_fn is not None
            else None
        )
        return {
            "tost": t,
            "gate": g,
            "holds": False,
            "gate_run": False,
            "override": ZERO_ENTITY_TEXT,
        }
    g = gate_fn(case_mask, level) if gate_fn is not None else None
    # D-242 needs both TOST legs AND D-147's gate on the conditional set; no gate = not shown
    holds = bool(t["passed"] and g is not None and g.get("passed"))
    return {
        "tost": t,
        "gate": g,
        "holds": holds,
        "gate_run": g is not None,
        "override": None if holds else ZERO_ENTITY_TEXT,
    }


def make_entity_condition_fn(
    table: Table,
    deltas: Mapping[str, np.ndarray],
    groups: np.ndarray,
    idx: np.ndarray,
    *,
    margins: Mapping[str, float],
    gate_fn: Callable[[np.ndarray, float], Mapping[str, Any]] | None,
    image: Cell = ("A1", "real", None),
    form: str | None = None,
    metric: str = "radgraph_partial",
) -> Callable[[str, str, float], Mapping[str, Any] | None]:
    """Adapt ``zero_entity_condition`` to ``typei.contrast_core``'s ``ConditionFn`` signature."""
    if metric not in deltas:
        return lambda *_args: None
    ent = entity_mask(table, image, form)
    dbar = seed_averaged(np.asarray(deltas[metric], dtype=float))
    cache: dict[tuple[str, float], dict[str, Any]] = {}

    def fn(m: str, level_name: str, level: float) -> Mapping[str, Any] | None:
        if m != metric:
            return None
        key = (level_name, round(level, 12))
        if key not in cache:
            res = zero_entity_condition(
                dbar,
                ent["mask"],
                groups,
                idx,
                delta=margins[metric],
                level=level,
                gate_fn=gate_fn,
            )
            res["entity_mask"] = {
                "n_with_entity": ent["n_with_entity"],
                "n_unknown": ent["n_unknown"],
                "n_zero_entity": ent["n_zero_entity"],
            }
            cache[key] = res
        return cache[key]

    return fn
