"""Real vs mismatched (donor) image: the secondary families of plan section 7.4 (D-039, D-134 as
amended by D-245; owed items C-3/C-4 of ``tracks/gaps-contrasts.md``).

Delta = score(own image) - score(opposite-label donor image) per case and seed, oriented (D-077),
seed-averaged (D-126), pooled over all test cases. Donor direction = the recipient's D-039 label:
``normal<-abnormal`` (normal recipients, abnormal donor) and ``abnormal<-normal`` for pass 1;
``normal<-normal`` and ``abnormal<-abnormal`` for pass 2 (same-label derangement).

- **Superiority (D-134):** Holm-3, decided per D-130: group sign-flip for "these models", plus the
  MoM leg (Holm on max) for "the procedure"; label "secondary; not covered by the primary
  family-wise error rate". Wording if significant: "the donor X-ray changes the scores (the X-ray's
  content affects the output)".
- **TOST family (D-245):** Holm-3 at 96.7 / 95 / 90 %; a pass needs the pooled TOST (D-037 group
  bootstrap) and each direction's TOST (its own donor-cluster bootstrap: each donor image with its
  recipients is a cluster), each with both legs and both D-038 methods at this family's step; the
  Holm key is the largest of the pooled and per-direction p-values (a direction's failure = not
  rejected, Holm stops). The MoM leg applies to the pooled TOST for the procedure wording
  (D-130), as its own procedure-level family. D-147's gate runs on the donor outputs on the same
  case set as each TOST (pooled, each direction) at this family's step; a gate failure re-words the
  metric "undetermined: insensitive at δ" and Holm steps on (R-2).
- **Invariance readout (D-245):** the share of cases whose donor output is identical (D-104) to the
  own-image output in all 5 seeds, per direction, for both passes, with a donor-cluster bootstrap
  95% interval and the fixed sentence; reported whatever the result.
- **Cancellation table (D-245):** D-127 labels on the own-vs-donor Delta, per direction.
- **Descriptive:** the same-label pass's Delta and the per-direction superiority rows (D-134).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from vlsft.analysis import labels as L
from vlsft.analysis import verdicts as V
from vlsft.analysis import views as VW
from vlsft.analysis.table import (
    DONOR_OPP,
    DONOR_SAME,
    IMAGE,
    Cell,
    Table,
    complete_cases,
    oriented_delta,
)
from vlsft.analysis.typei import (
    FAMILY_SIZE,
    PERM_BATCH,
    _margin_rows,
    _tost_interval_at,
    degenerate_notes_for,
    family_indices,
    seed_averaged,
)
from vlsft.analysis.worst_case import (
    DEFAULT_QUANTILE,
    GREEN_METRIC,
    green_worst_case_data,
    reconcile_verdict,
    same_direction,
    worst_case_perm_rng,
)
from vlsft.stats import mom
from vlsft.stats.contrast import paired_contrast
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import (
    percentile_interval,
    studentized_interval,
    tost_p_percentile,
    tost_p_studentized,
)
from vlsft.stats.multiplicity import TOST_METHODS, holm
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

SECONDARY_LABEL = "secondary; not covered by the primary family-wise error rate"
SUPERIORITY_WORDING = "the donor X-ray changes the scores (the X-ray's content affects the output)"
TOST_WORDING = (
    "with another patient's opposite-label X-ray, mean {metric} changes by < δ = {delta:g}"
)
INVARIANCE_SENTENCE = (
    "with another patient's {label} X-ray, the output text was unchanged in {x:.1f}% "
    "({lo:.1f} to {hi:.1f}%) of {direction} cases in all five models"
)
DIRECTIONS = {
    "opposite_label": (("normal<-abnormal", True), ("abnormal<-normal", False)),
    "same_label": (("normal<-normal", True), ("abnormal<-abnormal", False)),
}
GateFn = Callable[[str, float, np.ndarray, "np.ndarray | None"], Mapping[str, Any]]


def donor_clusters(table: Table, cell: Cell) -> np.ndarray:
    """(n,) donor case id per recipient; one map for every seed (D-039, D-158), so any seed with
    a row gives it, and two different donors for one recipient raise."""
    don = table.gen_field("donor_case_id", cell)
    out = np.full(table.cases.n, None, dtype=object)
    for i in range(don.shape[0]):
        vals = {str(v) for v in don[i] if v is not None}
        if len(vals) > 1:
            raise StatsError(f"case {table.cases.ids[i]} has donors {sorted(vals)} across seeds")
        if vals:
            out[i] = vals.pop()
    return out


def _cluster_tost(
    dbar: np.ndarray, clusters: np.ndarray, delta: float, rng: np.random.Generator, n_boot: int
) -> dict[str, Any]:
    """Case-level TOST p (studentized, percentile) on a cluster bootstrap of dbar (NaN = out)."""
    ok = np.isfinite(dbar)
    if not ok.any():
        raise StatsError("no complete case in cluster TOST")
    if any(c is None for c in clusters[ok]):
        raise StatsError("missing donor_case_id for complete case in cluster TOST")
    cl = np.array([str(c) for c in clusters[ok]], dtype=object)
    sums = cluster_sums(dbar[ok], None, cl)
    idx = draw_indices(copy.deepcopy(rng), sums.n_clusters, n_boot)
    dr = bootstrap_draws(sums, idx)
    m, se = float(dr.m_hat[0]), float(dr.se_hat[0])
    if dr.degenerate[0]:
        return {
            "m": m,
            "n": int(ok.sum()),
            "n_clusters": sums.n_clusters,
            "degenerate": True,
            "p": {"studentized": 1.0, "percentile": 1.0},
            "draws": dr,
        }
    return {
        "m": m,
        "n": int(ok.sum()),
        "n_clusters": sums.n_clusters,
        "degenerate": False,
        "p": {
            "studentized": tost_p_studentized(m, se, dr.rstar[:, 0], dr.sestar[:, 0], delta),
            "percentile": tost_p_percentile(dr.rstar[:, 0], delta),
        },
        "draws": dr,
    }


def _interval(draws, level: float) -> dict[str, list[float]]:
    m, se = float(draws.m_hat[0]), float(draws.se_hat[0])
    if draws.degenerate[0]:
        return {"studentized": [m, m], "percentile": [m, m]}
    si = studentized_interval(m, se, draws.rstar[:, 0], draws.sestar[:, 0], level)
    return {
        "studentized": [si.low, si.high],
        "percentile": list(percentile_interval(draws.rstar[:, 0], level)),
    }


def _holm(
    keys: Sequence[float], ps: Sequence[Mapping[str, float]], alpha: float, trusted: Sequence[bool]
) -> list[dict[str, Any]]:
    """Holm over a TOST family whose metric passes at step j iff every p <= alpha_j."""
    m = len(keys)
    order = np.lexsort(
        (
            ~np.array(trusted),
            np.array([k if t else 1.0 for k, t in zip(keys, trusted, strict=True)]),
        )
    )
    out: list[dict[str, Any] | None] = [None] * m
    stopped = False
    for j, i in enumerate(order, start=1):
        a_j = alpha / (m - j + 1)
        passes = {k: float(v) <= a_j for k, v in ps[i].items()}
        if not trusted[i]:
            verdict, stopped = "untrusted_not_rejected", True
        elif stopped:
            verdict = "not_tested_holm_stopped"
        elif all(passes.values()):
            verdict = "equivalent"
        else:
            verdict, stopped = "not_shown_equivalent", True
            failed = sorted(k for k, ok in passes.items() if not ok)
            out[i] = {
                "step": j,
                "alpha_step": a_j,
                "level": 1 - 2 * a_j,
                "passes": passes,
                "verdict": verdict,
                "failed": failed,
            }
            continue
        out[i] = {
            "step": j,
            "alpha_step": a_j,
            "level": 1 - 2 * a_j,
            "passes": passes,
            "verdict": verdict,
        }
    return [x for x in out if x is not None]


def invariance(
    table: Table, donor_cell: Cell, label: str, rng: np.random.Generator, n_boot: int
) -> dict[str, Any]:
    """D-245: share identical to the own-image output in all seeds, per direction, donor-cluster
    95% interval (cases with every seed's pair present)."""
    same = L.identical(table.outputs(IMAGE), table.outputs(donor_cell))
    allsame = np.where(np.all(np.isfinite(same), axis=1), np.all(same == 1.0, axis=1), np.nan)
    donors = donor_clusters(table, donor_cell)
    out = {}
    for direction, normal in DIRECTIONS[donor_cell[2]]:
        mask = (table.cases.label_normal == normal) & np.isfinite(allsame)
        x = np.where(mask, allsame, np.nan)
        if not mask.any():
            out[direction] = {"n": 0, "share": None, "sentence": None}
            continue
        cl = np.array([str(c) for c in donors[mask]], dtype=object)
        sums = cluster_sums(x[mask], None, cl)
        dr = bootstrap_draws(sums, draw_indices(copy.deepcopy(rng), sums.n_clusters, n_boot))
        lo, hi = percentile_interval(dr.rstar[:, 0], 0.95)
        share = float(dr.m_hat[0])
        out[direction] = {
            "n": int(mask.sum()),
            "n_identical": int(np.nansum(x)),
            "share": share,
            "ci95": [lo, hi],
            "n_donor_clusters": sums.n_clusters,
            "sentence": INVARIANCE_SENTENCE.format(
                label=label, x=100 * share, lo=100 * lo, hi=100 * hi, direction=direction
            ),
        }
    return out


def _format_mismatched_wording(
    words: Mapping[str, Any], metric: str, failing_m: Sequence[str]
) -> dict[str, Any]:
    """Rewrite generic type-(i) wording from ``verdicts.wording`` into D-245 mismatched text."""
    name = V.metric_name(metric)
    text = words["text"].replace(
        f"mean {name} changes by",
        f"with another patient's opposite-label X-ray, mean {name} changes by",
    )
    text = text.replace(
        f"{name} differed with vs without the image",
        f"{name}: {SUPERIORITY_WORDING}",
    )
    if words["row"] == "gate_fail" and failing_m:
        text += f" (gate failed: {', '.join(failing_m)})"
    return dict(words) | {"text": text}


def _resolve_entity_mask(
    table: Table, metrics: Sequence[str], entity_mask: Sequence[bool] | np.ndarray | None
) -> dict[str, Any] | None:
    """Resolve D-242/D-280 entity mask when ``radgraph_partial`` has entity flags."""
    if "radgraph_partial" not in metrics:
        return None
    if entity_mask is not None:
        mask = np.asarray(entity_mask, dtype=bool)
        if mask.shape != (table.cases.n,):
            raise StatsError(f"entity_mask shape {mask.shape} != ({table.cases.n},)")
        return {
            "mask": mask,
            "n_with_entity": int(mask.sum()),
            "n_unknown": 0,
            "n_zero_entity": int(table.cases.n - int(mask.sum())),
        }
    return VW.entity_mask(table, IMAGE)


def _dir_conditional_tost(
    dbar_rg: np.ndarray,
    dir_cond: np.ndarray,
    donors: np.ndarray,
    margin: float,
    level: float,
    rng_donor: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """Donor-cluster conditional TOST for one direction of ``radgraph_partial`` (D-280)."""
    n_cases = int(dir_cond.sum())
    vals = dbar_rg[dir_cond]
    mean_v = float(np.nanmean(vals)) if vals.size and np.isfinite(vals).any() else float("nan")
    ok = dir_cond & np.isfinite(dbar_rg)
    donor_ids = {d for d in donors[ok] if d is not None}
    alpha_step = (1.0 - level) / 2.0
    if int(ok.sum()) < 2 or len(donor_ids) < 2 or any(d is None for d in donors[ok]):
        return {
            "n": n_cases,
            "n_donor_clusters": len(donor_ids),
            "mean": mean_v,
            "degenerate": True,
            "tost_p": {"studentized": 1.0, "percentile": 1.0},
            "interval": None,
            "tost_passed": False,
            "level": level,
        }
    dt = _cluster_tost(np.where(ok, dbar_rg, np.nan), donors, margin, rng_donor, n_boot)
    iv = _interval(dt["draws"], level)
    passed_tost = (not dt["degenerate"]) and all(
        float(v) <= alpha_step + 1e-15 for v in dt["p"].values()
    )
    return {
        "n": dt["n"],
        "n_donor_clusters": dt["n_clusters"],
        "mean": dt["m"],
        "degenerate": dt["degenerate"],
        "tost_p": dt["p"],
        "interval": iv,
        "tost_passed": passed_tost,
        "level": level,
    }


def _eval_mismatched_entity_condition(
    *,
    ent_info: Mapping[str, Any],
    table: Table,
    deltas_rg: np.ndarray,
    dbar_rg: np.ndarray,
    groups: np.ndarray,
    donors: np.ndarray,
    idx_pooled: np.ndarray,
    margin_rg: float,
    level: float,
    with_mom: bool,
    gate_fn: GateFn | None,
    rng_donor: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """D-280 (F16): D-242 ``>= 1`` entity conditional TOST + gate on pooled & both directions."""
    cond_mask = np.asarray(ent_info["mask"], dtype=bool)
    alpha_step = (1.0 - level) / 2.0
    sets_out: dict[str, Any] = {}

    pooled_cond = cond_mask & np.isfinite(dbar_rg)
    n_pool_cond = int(pooled_cond.sum())
    if n_pool_cond < 2:
        pool_tost = {
            "n": n_pool_cond,
            "mean": float(dbar_rg[pooled_cond][0]) if n_pool_cond == 1 else float("nan"),
            "degenerate": True,
            "p": {"studentized": 1.0, "percentile": 1.0},
            "interval": None,
            "passed": False,
        }
        g_pool = (
            {
                "passed": False,
                "n_cases": n_pool_cond,
                "fail_wording": f"{VW.ZERO_ENTITY_TEXT}: insufficient entity-bearing cases",
            }
            if gate_fn
            else None
        )
    else:
        pool_tost = VW.conditional_tost(dbar_rg, pooled_cond, groups, idx_pooled, margin_rg, level)
        g_pool = gate_fn("radgraph_partial", level, pooled_cond, pooled_cond) if gate_fn else None
    pool_tost_ok = (not pool_tost["degenerate"]) and all(
        float(v) <= alpha_step + 1e-15 for v in pool_tost["p"].values()
    )
    pool_entry: dict[str, Any] = {
        "n": pool_tost["n"],
        "mean_delta": pool_tost["mean"],
        "tost_p": pool_tost["p"],
        "interval": pool_tost.get("interval"),
        "degenerate": pool_tost["degenerate"],
        "gate": g_pool,
    }
    pool_ok = pool_tost_ok and bool(g_pool and g_pool.get("passed"))
    if with_mom:
        ok_m = pooled_cond & complete_cases(deltas_rg)
        if int(ok_m.sum()) < 2 or pool_tost["degenerate"]:
            mom_p, mom_ci, mom_ok = 1.0, None, False
        else:
            cmom = mom.mom_type_i(deltas_rg[ok_m], groups[ok_m])
            mom_p = float(mom.tost_p(cmom, margin_rg))
            mom_ci = list(mom.interval(cmom, level))
            mom_ok = mom_p <= alpha_step + 1e-15
        pool_entry["mom_p"] = mom_p
        pool_entry["mom_interval"] = mom_ci
        pool_ok = pool_ok and mom_ok
    pool_entry["passed"] = bool(pool_ok)
    sets_out["pooled"] = pool_entry

    for direction, normal in DIRECTIONS["opposite_label"]:
        dir_mask = table.cases.label_normal == normal
        dir_cond = cond_mask & dir_mask & np.isfinite(dbar_rg)
        n_dir_cond = int(dir_cond.sum())
        dc = _dir_conditional_tost(dbar_rg, dir_cond, donors, margin_rg, level, rng_donor, n_boot)
        if gate_fn is None:
            g_dir = None
        elif n_dir_cond < 2:
            g_dir = {
                "passed": False,
                "n_cases": n_dir_cond,
                "fail_wording": f"{VW.ZERO_ENTITY_TEXT}: insufficient entity-bearing cases",
            }
        else:
            g_dir = gate_fn("radgraph_partial", level, dir_cond, dir_cond)
        dir_ok = bool(dc["tost_passed"] and g_dir and g_dir.get("passed"))
        sets_out[direction] = {
            "n": dc["n"],
            "n_donor_clusters": dc["n_donor_clusters"],
            "mean_delta": dc["mean"],
            "tost_p": dc["tost_p"],
            "interval": dc["interval"],
            "degenerate": dc["degenerate"],
            "gate": g_dir,
            "passed": dir_ok,
        }

    failing_sets = [
        k for k in ("pooled", "normal<-abnormal", "abnormal<-normal") if not sets_out[k]["passed"]
    ]
    holds = len(failing_sets) == 0
    return {
        "holds": holds,
        "failing_sets": failing_sets,
        "override": (None if holds else f"{VW.ZERO_ENTITY_TEXT} ({', '.join(failing_sets)})"),
        "level": level,
        "alpha_step": alpha_step,
        "sets": sets_out,
    }


def mismatched(
    table: Table,
    metrics: Sequence[str],
    *,
    margins: Mapping[str, float],
    epsilon: Mapping[str, float] | None,
    alpha: float,
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_donor: np.random.Generator,
    rng_perm: np.random.Generator,
    trusted: Mapping[str, bool] | None = None,
    gate_fn: GateFn | None = None,
    strict: Mapping[str, float] | None = None,
    grids: Mapping[str, Sequence[float]] | None = None,
    family_size: int | None = FAMILY_SIZE,
    perm_batch: int = PERM_BATCH,
    entity_mask: Sequence[bool] | np.ndarray | None = None,
    worst_case_quantile: float = DEFAULT_QUANTILE,
) -> dict[str, Any]:
    """The whole §7.4 section. ``gate_fn(metric, level, case_mask, subset_mask)`` runs D-147's
    gate on the opposite-label donor outputs: ``case_mask`` = the TOST's case set, and
    ``subset_mask`` (None for the pooled full-set gate; a direction mask for full-set direction
    gates; or the complete conditional subset ``cond & finite(dbar_rg)`` for D-280 conditional
    gates) restricts the one pooled perturbation run to that subset so ``N`` and ``n_inj`` apply
    per subset (D-245, D-280)."""
    groups = table.cases.group
    if family_size is not None and len(metrics) != family_size:
        raise StatsError(f"a Holm family has {family_size} members (plan §8), got {metrics}")
    trust = dict.fromkeys(metrics, True) | dict(trusted or {})
    trust_list = [trust[m] for m in metrics]
    donors = donor_clusters(table, DONOR_OPP)
    deltas = {m: oriented_delta(table, m, IMAGE, DONOR_OPP) for m in metrics}
    notes = degenerate_notes_for(table, deltas, IMAGE, DONOR_OPP)
    dbar = {m: seed_averaged(deltas[m]) for m in metrics}
    pooled = paired_contrast(
        dbar,
        {m: np.zeros_like(v) for m, v in dbar.items()},
        clusters=groups,
        margins={m: margins[m] for m in metrics},
        alpha=alpha,
        ci_level=0.95,
        ci_method="percentile",
        tost_methods=TOST_METHODS,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=copy.deepcopy(rng_boot),
        rng_perm=copy.deepcopy(rng_perm),
        trusted=trust,
    )
    idx_shared = family_indices(rng_boot, len(np.unique(groups)), n_boot)
    moms = {}
    for m in metrics:
        ok = complete_cases(deltas[m])
        moms[m] = mom.mom_type_i(deltas[m][ok], groups[ok])

    # per-direction TOSTs on donor-cluster bootstraps (complete-case)
    dirs: dict[str, dict[str, Any]] = {m: {} for m in metrics}
    for m in metrics:
        for direction, normal in DIRECTIONS["opposite_label"]:
            mask = table.cases.label_normal == normal
            x = np.where(mask, dbar[m], np.nan)
            if not np.isfinite(x).any():
                raise StatsError(f"{m}: no complete case in direction {direction}")
            dirs[m][direction] = _cluster_tost(x, donors, margins[m], rng_donor, n_boot) | {
                "mask": mask
            }

    # D-279 G-32 worst-case arm when GREEN has any missing output
    wc_data = (
        green_worst_case_data(table, IMAGE, DONOR_OPP, quantile=worst_case_quantile)
        if GREEN_METRIC in metrics
        else None
    )
    wc_info: dict[str, Any] | None = None
    if wc_data is not None:
        wc_delta = wc_data["delta"]
        wc_dbar = seed_averaged(wc_delta)
        wc_pooled_res = paired_contrast(
            {GREEN_METRIC: wc_dbar},
            {GREEN_METRIC: np.zeros_like(wc_dbar)},
            clusters=groups,
            margins={GREEN_METRIC: margins[GREEN_METRIC]},
            alpha=alpha,
            ci_level=0.95,
            ci_method="percentile",
            tost_methods=TOST_METHODS,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=copy.deepcopy(rng_boot),
            rng_perm=worst_case_perm_rng(rng_perm),
            trusted={GREEN_METRIC: trust[GREEN_METRIC]},
        )
        wc_pooled_row = wc_pooled_res.rows[GREEN_METRIC]
        wc_mom = mom.mom_type_i(wc_delta, groups)
        wc_dirs: dict[str, dict[str, Any]] = {}
        for direction, normal in DIRECTIONS["opposite_label"]:
            mask = table.cases.label_normal == normal
            wc_dirs[direction] = _cluster_tost(
                np.where(mask, wc_dbar, np.nan),
                donors,
                margins[GREEN_METRIC],
                rng_donor,
                n_boot,
            ) | {"mask": mask}
        s_dir = same_direction(pooled.rows[GREEN_METRIC].mean_delta, wc_pooled_row.mean_delta)
        wc_p_perm_dir = wc_pooled_row.p_perm if s_dir else 1.0
        wc_p_mom_raw = 1.0 if wc_pooled_row.degenerate else float(mom.p_value(wc_mom))
        wc_p_mom_dir = wc_p_mom_raw if s_dir else 1.0
        wc_tost_mom = (
            1.0 if wc_pooled_row.degenerate else float(mom.tost_p(wc_mom, margins[GREEN_METRIC]))
        )
        wc_info = {
            "meta": wc_data,
            "dbar": wc_dbar,
            "pooled_row": wc_pooled_row,
            "mom": wc_mom,
            "dirs": wc_dirs,
            "same_dir": s_dir,
            "p_perm_raw": wc_pooled_row.p_perm,
            "p_perm_dir": wc_p_perm_dir,
            "p_mom_raw": wc_p_mom_raw,
            "p_mom_dir": wc_p_mom_dir,
            "tost_mom": wc_tost_mom,
        }

    # Complete-case baseline superiority & TOST families
    p_perm_cc = [pooled.rows[m].p_perm for m in metrics]
    sup_cc = holm(p_perm_cc, alpha, method="holm", trusted=trust_list)
    p_proc_cc = [  # D-209: a degenerate metric's procedure level is undetermined (p := 1)
        1.0 if pooled.rows[m].degenerate else max(pooled.rows[m].p_perm, mom.p_value(moms[m]))
        for m in metrics
    ]
    sup_proc_cc = holm(p_proc_cc, alpha, method="holm", trusted=trust_list)

    def p_all_cc(m: str, with_mom: bool) -> dict[str, float]:
        row = pooled.rows[m]
        ps = {f"pooled_{k}": v for k, v in row.tost_p.items()}
        for d, r in dirs[m].items():
            ps |= {f"{d}_{k}": v for k, v in r["p"].items()}
        if with_mom:
            ps["pooled_mom"] = 1.0 if row.degenerate else mom.tost_p(moms[m], margins[m])
        return ps

    def p_all_wc_only(with_mom: bool) -> dict[str, float]:
        assert wc_info is not None
        wrow = wc_info["pooled_row"]
        ps = {f"pooled_{k}": v for k, v in wrow.tost_p.items()}
        for d, r in wc_info["dirs"].items():
            ps |= {f"{d}_{k}": v for k, v in r["p"].items()}
        if with_mom:
            ps["pooled_mom"] = wc_info["tost_mom"]
        return ps

    def p_all_comb(m: str, with_mom: bool) -> dict[str, float]:
        base = p_all_cc(m, with_mom)
        if m != GREEN_METRIC or wc_info is None:
            return base
        wc_ps = p_all_wc_only(with_mom)
        if pooled.rows[m].degenerate:
            base = dict.fromkeys(base, 1.0)
        if wc_info["pooled_row"].degenerate:
            wc_ps = dict.fromkeys(wc_ps, 1.0)
        return base | {f"worst_case_{k}": v for k, v in wc_ps.items()}

    fam_models_cc = _holm(
        [max(p_all_cc(m, False).values()) for m in metrics],
        [p_all_cc(m, False) for m in metrics],
        alpha,
        trust_list,
    )
    fam_proc_cc = _holm(
        [max(p_all_cc(m, True).values()) for m in metrics],
        [p_all_cc(m, True) for m in metrics],
        alpha,
        trust_list,
    )
    if wc_info is not None:
        p_perm_comb = [
            max(pooled.rows[m].p_perm, wc_info["p_perm_dir"])
            if m == GREEN_METRIC
            else pooled.rows[m].p_perm
            for m in metrics
        ]
        sup = holm(p_perm_comb, alpha, method="holm", trusted=trust_list)
        p_proc_comb = [
            (
                1.0
                if (pooled.rows[m].degenerate or wc_info["pooled_row"].degenerate)
                else max(
                    pooled.rows[m].p_perm,
                    mom.p_value(moms[m]),
                    wc_info["p_perm_dir"],
                    wc_info["p_mom_dir"],
                )
            )
            if m == GREEN_METRIC
            else p_proc_cc[idx_m]
            for idx_m, m in enumerate(metrics)
        ]
        sup_proc = holm(p_proc_comb, alpha, method="holm", trusted=trust_list)
        fam_models = _holm(
            [max(p_all_comb(m, False).values()) for m in metrics],
            [p_all_comb(m, False) for m in metrics],
            alpha,
            trust_list,
        )
        fam_proc = _holm(
            [max(p_all_comb(m, True).values()) for m in metrics],
            [p_all_comb(m, True) for m in metrics],
            alpha,
            trust_list,
        )
    else:
        p_perm_comb = p_perm_cc
        sup = sup_cc
        p_proc_comb = p_proc_cc
        sup_proc = sup_proc_cc
        fam_models = fam_models_cc
        fam_proc = fam_proc_cc

    ent_info = _resolve_entity_mask(table, metrics, entity_mask)

    def _gates_and_words(
        *,
        m: str,
        j: int,
        row: Any,
        fm_item: Mapping[str, Any],
        fp_item: Mapping[str, Any],
        sup_item: Any,
        sup_proc_item: Any,
        dir_map: Mapping[str, Mapping[str, Any]],
        pooled_iv_map: Mapping[str, tuple[float, float]],
        gate_case_mask: np.ndarray,
        cond_override: str | None = None,
        cond_within_proc_ok: bool = True,
        degenerate_note: str | None = None,
        gate_level_models: float | None = None,
        gate_level_proc: float | None = None,
    ) -> dict[str, Any]:
        def gates_at(level: float) -> dict[str, Any]:
            if gate_fn is None:
                return {}
            g = {"pooled": gate_fn(m, level, gate_case_mask, None)}
            for d, r in dir_map.items():
                g[d] = gate_fn(m, level, gate_case_mask & r["mask"], r["mask"])
            return g

        gl_m = fm_item["level"] if gate_level_models is None else gate_level_models
        gl_p = fp_item["level"] if gate_level_proc is None else gate_level_proc
        gates_m = gates_at(gl_m)
        # the procedure claim has its own Holm step, so its own gate level (R-3 as for type (i))
        gates_p = gates_m if gl_p == gl_m else gates_at(gl_p)
        ok_m = bool(gates_m) and all(g.get("passed") for g in gates_m.values())
        ok_p = bool(gates_p) and all(g.get("passed") for g in gates_p.values())
        intervals = {f"pooled_{k}": v for k, v in pooled_iv_map.items()}
        for d, r in dir_map.items():
            intervals |= {
                f"{d}_{k}": tuple(v) for k, v in _interval(r["draws"], fm_item["level"]).items()
            }
        has_strict = strict is not None and m in strict
        margin_v = _margin_rows(
            intervals,
            margins[m],
            strict[m] if has_strict else float("nan"),
            (grids or {}).get(m, ()),
        )
        margin_v["strict"]["label"] = "analogy"  # D-245: the 0.0025 tier is "analogy" here
        pooled_disagree = (
            row.tost_p["studentized"] <= fm_item["alpha_step"] < row.tost_p["percentile"]
            or row.tost_p["percentile"] <= fm_item["alpha_step"] < row.tost_p["studentized"]
        )
        if row.degenerate:
            tost_m = "degenerate_undetermined"
        elif fm_item["verdict"] == "not_shown_equivalent" and pooled_disagree:
            tost_m = "undetermined_method_disagreement"
        else:
            tost_m = fm_item["verdict"]
        failing_m = [k for k, g in gates_m.items() if not g.get("passed")]
        dose = [
            g["fail_wording"]
            for g in gates_m.values()
            if not g.get("passed") and g.get("dose_shortfall")
        ]
        gate_models = {
            "passed": ok_m,
            "pass_wording": gates_m.get("pooled", {}).get("pass_wording") if ok_m else None,
            "fail_wording": (dose[0] if dose else None) if gates_m else None,
            "failing": failing_m or (["not run"] if not gates_m else []),
        }
        sig_m = bool(sup_item.rejected[j]) and trust[m]
        sig_p = bool(sup_proc_item.rejected[j]) and trust[m] and not row.degenerate
        within_p = (fp_item["verdict"] == "equivalent") and cond_within_proc_ok
        raw_words = V.wording(
            m,
            delta=margins[m],
            sig_models=sig_m,
            sig_procedure=sig_p,
            tost_models=tost_m,
            within_procedure=within_p,
            gate_models=gate_models,
            gate_procedure={"passed": ok_p},
            strict=margin_v["strict"] if has_strict else None,
            degenerate_note=degenerate_note or row.degenerate_note,
            untrusted=not trust[m],
            override=cond_override,
        )
        return {
            "gates_m": gates_m,
            "gates_p": gates_p,
            "ok_m": ok_m,
            "ok_p": ok_p,
            "margins": margin_v,
            "tost_models": tost_m,
            "gate_models": gate_models,
            "sig_models": sig_m,
            "sig_proc": sig_p,
            "within_proc": within_p,
            "failing_m": failing_m,
            "words": _format_mismatched_wording(raw_words, m, failing_m),
        }

    out: dict[str, Any] = {}
    for j, m in enumerate(metrics):
        row = pooled.rows[m]
        fm, fp = fam_models[j], fam_proc[j]
        pooled_cases = np.isfinite(dbar[m])
        if abs(fm["level"] - row.tost_level) > 1e-12:
            pooled_iv_m, _ = _tost_interval_at(
                dbar[m], groups, idx_shared, fm["level"], degenerate=row.degenerate
            )
        else:
            pooled_iv_m = row.tost_interval

        # D-280 (F16): D-242 conditional view on pooled + per direction for radgraph_partial
        cond_m: dict[str, Any] | None = None
        cond_p: dict[str, Any] | None = None
        if m == "radgraph_partial" and ent_info is not None:
            cond_m = _eval_mismatched_entity_condition(
                ent_info=ent_info,
                table=table,
                deltas_rg=deltas[m],
                dbar_rg=dbar[m],
                groups=groups,
                donors=donors,
                idx_pooled=idx_shared,
                margin_rg=margins[m],
                level=fm["level"],
                with_mom=False,
                gate_fn=gate_fn,
                rng_donor=rng_donor,
                n_boot=n_boot,
            )
            cond_p = _eval_mismatched_entity_condition(
                ent_info=ent_info,
                table=table,
                deltas_rg=deltas[m],
                dbar_rg=dbar[m],
                groups=groups,
                donors=donors,
                idx_pooled=idx_shared,
                margin_rg=margins[m],
                level=fp["level"],
                with_mom=True,
                gate_fn=gate_fn,
                rng_donor=rng_donor,
                n_boot=n_boot,
            )

        note_m = notes.get(m) or row.degenerate_note
        ev = _gates_and_words(
            m=m,
            j=j,
            row=row,
            fm_item=fm,
            fp_item=fp,
            sup_item=sup,
            sup_proc_item=sup_proc,
            dir_map=dirs[m],
            pooled_iv_map=pooled_iv_m,
            gate_case_mask=pooled_cases,
            cond_override=(cond_m["override"] if cond_m and not cond_m["holds"] else None),
            cond_within_proc_ok=(cond_p is None or cond_p["holds"]),
            degenerate_note=note_m,
            gate_level_models=(
                max(fm["level"], fam_models_cc[j]["level"])
                if (m == GREEN_METRIC and wc_info is not None)
                else None
            ),
            gate_level_proc=(
                max(fp["level"], fam_proc_cc[j]["level"])
                if (m == GREEN_METRIC and wc_info is not None)
                else None
            ),
        )
        words = ev["words"]
        if (
            cond_m is not None
            and cond_m["holds"]
            and cond_p is not None
            and not cond_p["holds"]
            and fp["verdict"] == "equivalent"
        ):
            fail_str = ", ".join(cond_p["failing_sets"])
            words = dict(words) | {
                "notes": [
                    *words["notes"],
                    f"procedure margin not robust to zero-entity references ({fail_str})",
                ]
            }

        wc_report = None
        if m == GREEN_METRIC and wc_info is not None:
            wrow = wc_info["pooled_row"]
            fm_cc, fp_cc = fam_models_cc[j], fam_proc_cc[j]
            pooled_iv_cc = (
                row.tost_interval
                if abs(fm_cc["level"] - row.tost_level) <= 1e-12
                else _tost_interval_at(
                    dbar[m], groups, idx_shared, fm_cc["level"], degenerate=row.degenerate
                )[0]
            )
            ev_cc = _gates_and_words(
                m=m,
                j=j,
                row=row,
                fm_item=fm_cc,
                fp_item=fp_cc,
                sup_item=sup_cc,
                sup_proc_item=sup_proc_cc,
                dir_map=dirs[m],
                pooled_iv_map=pooled_iv_cc,
                gate_case_mask=pooled_cases,
                degenerate_note=note_m,
            )
            sup_wc = holm(
                [wc_info["p_perm_raw"] if k == m else pooled.rows[k].p_perm for k in metrics],
                alpha,
                method="holm",
                trusted=trust_list,
            )
            sup_proc_wc = holm(
                [
                    (1.0 if wrow.degenerate else max(wc_info["p_perm_raw"], wc_info["p_mom_raw"]))
                    if k == m
                    else p_proc_cc[idx_k]
                    for idx_k, k in enumerate(metrics)
                ],
                alpha,
                method="holm",
                trusted=trust_list,
            )
            wc_pm = [p_all_wc_only(False) if k == m else p_all_cc(k, False) for k in metrics]
            wc_pp = [p_all_wc_only(True) if k == m else p_all_cc(k, True) for k in metrics]
            fam_m_wc = _holm([max(x.values()) for x in wc_pm], wc_pm, alpha, trust_list)
            fam_p_wc = _holm([max(x.values()) for x in wc_pp], wc_pp, alpha, trust_list)
            wc_pooled_iv = _tost_interval_at(
                wc_info["dbar"],
                groups,
                idx_shared,
                fam_m_wc[j]["level"],
                degenerate=wrow.degenerate,
            )[0]
            ev_wc = _gates_and_words(
                m=m,
                j=j,
                row=wrow,
                fm_item=fam_m_wc[j],
                fp_item=fam_p_wc[j],
                sup_item=sup_wc,
                sup_proc_item=sup_proc_wc,
                dir_map=wc_info["dirs"],
                pooled_iv_map=wc_pooled_iv,
                gate_case_mask=pooled_cases,
            )
            words = reconcile_verdict(
                ev_cc["words"],
                words,
                sig_models_comb=ev["sig_models"],
                sig_proc_comb=ev["sig_proc"],
                within_proc_comb=ev["within_proc"],
                sig_proc_cc=ev_cc["sig_proc"],
                within_proc_cc=ev_cc["within_proc"],
                same_dir=wc_info["same_dir"],
                sig_models_cc=ev_cc["sig_models"],
            )
            wc_per_dir = {
                d: {
                    "n": r["n"],
                    "n_donor_clusters": r["n_clusters"],
                    "mean_delta": r["m"],
                    "tost_p": r["p"],
                    "tost_interval": _interval(r["draws"], fam_m_wc[j]["level"]),
                    "degenerate": r["degenerate"],
                }
                for d, r in wc_info["dirs"].items()
            }
            wc_report = {
                "n": wrow.n_complete,
                "n_complete": row.n_complete,
                "quantile": wc_info["meta"]["quantile"],
                "n_missing_outputs_image": wc_info["meta"]["n_missing_outputs_image"],
                "n_missing_outputs_comparator": wc_info["meta"]["n_missing_outputs_comparator"],
                "mean_delta": wrow.mean_delta,
                "ci95": list(wrow.ci),
                "same_direction": wc_info["same_dir"],
                "degenerate": wrow.degenerate,
                "these_models": {
                    "p": wc_info["p_perm_raw"],
                    "p_directional": wc_info["p_perm_dir"],
                    "p_holm_adjusted": float(sup_wc.adjusted[j]),
                    "significant": ev_wc["sig_models"],
                    "tost_pooled_p": wrow.tost_p,
                    "tost_pooled_interval": {k: list(v) for k, v in wc_pooled_iv.items()},
                    "tost": fam_m_wc[j],
                },
                "procedure": {
                    "p_mom": wc_info["p_mom_raw"],
                    "p_mom_directional": wc_info["p_mom_dir"],
                    "p_holm_adjusted": float(sup_proc_wc.adjusted[j]),
                    "significant": ev_wc["sig_proc"],
                    "tost_mom": wc_info["tost_mom"],
                    "tost": fam_p_wc[j],
                    "mom_interval": list(mom.interval(wc_info["mom"], fam_p_wc[j]["level"])),
                },
                "per_direction": wc_per_dir,
                "verdict": ev_wc["words"],
                "complete_case_verdict": ev_cc["words"],
            }

        per_dir = {}
        for d, r in dirs[m].items():
            per_dir[d] = {
                "n": r["n"],
                "n_donor_clusters": r["n_clusters"],
                "mean_delta": r["m"],
                "tost_p": r["p"],
                "tost_interval": _interval(r["draws"], fm["level"]),
                "ci95_percentile": list(percentile_interval(r["draws"].rstar[:, 0], 0.95)),
                "degenerate": r["degenerate"],
                "gate": ev["gates_m"].get(d),
                "gate_procedure_step": ev["gates_p"].get(d),
                "label": "descriptive (D-134); its TOST is part of the pass rule (D-245)",
            }
        comp_models = dict(p_all_comb(m, False))
        comp_proc = dict(p_all_comb(m, True))
        if cond_m is not None:
            comp_models |= {
                f"entity_view_{s}_{k}": v
                for s, sd in cond_m["sets"].items()
                for k, v in sd["tost_p"].items()
            }
        if cond_p is not None:
            comp_proc |= {
                f"entity_view_{s}_{k}": v
                for s, sd in cond_p["sets"].items()
                for k, v in sd["tost_p"].items()
            } | {"entity_view_pooled_mom": cond_p["sets"]["pooled"]["mom_p"]}
        claimed_models = (
            ev["tost_models"] == "equivalent"
            and ev["ok_m"]
            and (cond_m is None or cond_m["holds"])
            and words["row"] != "overridden"
        )
        claimed_proc = (
            claimed_models
            and ev["within_proc"]
            and ev["ok_p"]
            and (words["row"] != "sig_within" or ev["sig_proc"])
        )
        d268 = {
            "these_models": V.d268_cell(
                comp_models,
                claimed=claimed_models,
                level=fm["level"],
                degenerate=row.degenerate,
            ),
            "procedure": V.d268_cell(
                comp_proc,
                claimed=claimed_proc,
                level=fp["level"],
                degenerate=row.degenerate,
            ),
        }
        if wc_info is None:
            borderline = row.p_perm_borderline
        else:
            if m == GREEN_METRIC:
                if not wc_info["same_dir"]:
                    mc_se = 0.0
                elif wc_info["p_perm_raw"] >= row.p_perm:
                    mc_se = wc_info["pooled_row"].p_perm_mc_se
                else:
                    mc_se = row.p_perm_mc_se
            else:
                mc_se = row.p_perm_mc_se
            cut = alpha / (len(metrics) - sup.step[j] + 1)
            borderline = bool(abs(p_perm_comb[j] - cut) <= 2 * mc_se)
        out[m] = {
            "d268_95_column": d268,
            "n_complete": row.n_complete,
            "mean_delta": row.mean_delta,
            "ci95": list(row.ci),
            "these_models": {
                "p": row.p_perm,
                "p_combined": p_perm_comb[j],
                "p_mc_se": row.p_perm_mc_se,
                "borderline": borderline,
                "p_holm_adjusted": float(sup.adjusted[j]),
                "significant": ev["sig_models"],
                "tost_pooled_p": row.tost_p,
                "tost_pooled_interval": {k: list(v) for k, v in pooled_iv_m.items()},
                "tost": fm,
                "gates": ev["gates_m"] or None,
            },
            "procedure": {
                "p_mom": mom.p_value(moms[m]),
                "p_order": p_proc_comb[j],
                "p_holm_adjusted": float(sup_proc.adjusted[j]),
                "significant": ev["sig_proc"],
                "tost": fp,
                "mom_interval": list(mom.interval(moms[m], fp["level"])),
                "gates": ev["gates_p"] or None,
            },
            "mom": moms[m].as_dict(),
            "per_direction": per_dir,
            "margins": ev["margins"],
            "wording": words,
            "degenerate": row.degenerate,
            "degenerate_note": note_m,
            "condition": (
                {
                    "entity_mask": {
                        "n_with_entity": ent_info["n_with_entity"],
                        "n_unknown": ent_info["n_unknown"],
                        "n_zero_entity": ent_info["n_zero_entity"],
                    },
                    "these_models": cond_m,
                    "procedure": cond_p,
                }
                if cond_m is not None
                else None
            ),
            "worst_case": wc_report,
        }
    result: dict[str, Any] = {
        "label": SECONDARY_LABEL,
        "metrics": out,
        "invariance": {
            "opposite_label": invariance(table, DONOR_OPP, "opposite-label", rng_donor, n_boot),
        },
        "stated_weakness": (
            "the pooled test has no donor-robust companion and may be somewhat liberal (per "
            "direction the SE can grow by at most ≈ 1.4 times) (D-134)"
        ),
        "never": "never 'ignores the image', never 'contradicts'; no sentence combines the TOST "
        "and the invariance readout into a claim about use (D-245)",
    }
    if table.has_gen(DONOR_SAME):
        result["invariance"]["same_label"] = invariance(
            table, DONOR_SAME, "same-label", rng_donor, n_boot
        )
    if epsilon is not None:
        result["cancellation"] = cancellation(table, metrics, epsilon, DONOR_OPP)
        if table.has(DONOR_SAME):
            result["cancellation_same_label"] = cancellation(table, metrics, epsilon, DONOR_SAME)
    if table.has(DONOR_SAME):
        result["same_label_descriptive"] = {
            m: _descriptive(table, m, DONOR_SAME, rng_boot, n_boot) for m in metrics
        }
    return result


def cancellation(
    table: Table, metrics: Sequence[str], epsilon: Mapping[str, float], donor_cell: Cell
) -> dict[str, Any]:
    """D-245: D-127 labels on the own-vs-donor Delta, per direction."""
    same = L.identical(table.outputs(IMAGE), table.outputs(donor_cell))
    out = {}
    for m in metrics:
        per = L.per_seed_labels(oriented_delta(table, m, IMAGE, donor_cell), same, epsilon[m])
        cons = L.consensus(per)
        out[m] = {}
        for direction, normal in DIRECTIONS[donor_cell[2]]:
            mask = table.cases.label_normal == normal
            out[m][direction] = L.table_counts(cons[mask], same[mask])
    return out


def _descriptive(
    table: Table, metric: str, donor_cell: Cell, rng: np.random.Generator, n_boot: int
) -> dict[str, Any]:
    dbar = seed_averaged(oriented_delta(table, metric, IMAGE, donor_cell))
    ok = np.isfinite(dbar)
    sums = cluster_sums(dbar[ok], None, table.cases.group[ok])
    dr = bootstrap_draws(sums, draw_indices(copy.deepcopy(rng), sums.n_clusters, n_boot))
    return {
        "n": int(ok.sum()),
        "mean_delta": float(dr.m_hat[0]),
        "ci95": list(percentile_interval(dr.rstar[:, 0], 0.95)),
        "label": "descriptive",
    }
