"""Type (i), the confirmatory contrast: A1 with its image vs the same A1 with the image withheld
(plan sections 2, 6, 7.1, 7.2, 7.2a; D-126, D-130, D-136, D-145, D-163, D-209, D-211, D-257).

Per primary m, with Delta (n x S) oriented so positive = the image helped:
- per-case score = the 5-seed mean of the matched-seed Delta (D-126), complete cases across every
  run of the contrast (D-130); n may differ per metric and is reported;
- **"these models"** (one Holm-3 family each for superiority and TOST, R-3): M2's
  ``paired_contrast`` on the per-case scores: group sign-flip p (100,000 flips, MC SE, borderline
  label), percentile 95% CI, studentized + percentile TOST at the Holm-step levels
  96.7 / 95 / 90 %, ordered by max(studentized, percentile) (D-211), D-209 degenerate rule;
- **"the procedure"**: superiority Holm on max(p_perm, p_MoM) (D-130); TOST Holm on
  max(studentized, percentile, MoM) (D-145, D-211); equivalence needs both case-level TOSTs and the
  MoM 1 - 2*alpha_step interval inside ±δ; case-level only -> "equivalent for these 5 models;
  undetermined for the procedure";
- the D-147 gate at each family's own step level, through ``gate_fn(metric, level)`` (outside
  Holm; a fail re-words the pass and Holm steps on, R-2);
- reported beside: the 5 per-seed mean Deltas, sigma^2_seed, floor fired (D-126 item 4); the
  two-level (group x seed) bootstrap view (D-126 item 3); the strict tier, delta* and the margin
  grid (D-146); D-257's 95 % column; the tie rate (D-118 item 4).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from vlsft.analysis import verdicts as V
from vlsft.analysis.table import IMAGE, NO_IMAGE, Cell, Table, complete_cases, oriented_delta
from vlsft.analysis.worst_case import (
    DEFAULT_QUANTILE,
    GREEN_METRIC,
    green_worst_case_data,
    reconcile_verdict,
    same_direction,
    worst_case_perm_rng,
)
from vlsft.stats import mom
from vlsft.stats.contrast import ContrastResult, paired_contrast
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval, studentized_interval
from vlsft.stats.multiplicity import TOST_METHODS, holm, holm_tost
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

FAMILY_SIZE = 3  # plan section 8: Holm stays at 3 in every family
GateFn = Callable[[str, float], Mapping[str, Any]]
# D-242-style condition: (metric, "models" | "procedure", level) -> {"holds": bool, ...} or None
ConditionFn = Callable[[str, str, float], "Mapping[str, Any] | None"]
PERM_BATCH = 10_000  # same batch as vlsft.stats.params (memory bound only)


def seed_averaged(delta: np.ndarray) -> np.ndarray:
    """(n,) per-case 5-seed mean; NaN unless the case is complete in every seed (D-130)."""
    ok = complete_cases(delta)
    out = np.full(delta.shape[0], np.nan)
    out[ok] = delta[ok].mean(axis=1)
    return out


def family_indices(rng: np.random.Generator, n_groups: int, n_boot: int) -> np.ndarray:
    """The contrast family's one shared B x G index draw (I-R2); the same draw ``paired_contrast``
    makes from a copy of the same generator."""
    return draw_indices(copy.deepcopy(rng), n_groups, n_boot)


def two_level_interval(
    delta: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n_boot: int, level: float
) -> dict[str, Any]:
    """D-126 item 3: paired two-level bootstrap, D-037 groups and seeds resampled independently;
    complete cases; percentile interval of the mean Delta."""
    ok = complete_cases(delta)
    d, g = delta[ok], np.asarray(groups)[ok]
    _, inv = np.unique(g, return_inverse=True)
    G, S = int(inv.max()) + 1, d.shape[1]
    Sgs = np.zeros((G, S))
    np.add.at(Sgs, inv, d)
    Ngs = np.bincount(inv, minlength=G).astype(float)
    gi = rng.integers(0, G, (n_boot, G))
    si = rng.integers(0, S, (n_boot, S))
    wg = np.stack([np.bincount(r, minlength=G) for r in gi]).astype(float)
    ws = np.stack([np.bincount(r, minlength=S) for r in si]).astype(float)
    num = np.einsum("bg,gs,bs->b", wg, Sgs, ws)
    den = (wg @ Ngs) * ws.sum(axis=1)
    lo, hi = percentile_interval(num / den, level)
    return {"mean": float(d.mean()), "low": lo, "high": hi, "level": level, "n_boot": n_boot}


def _margin_rows(
    intervals: Mapping[str, tuple[float, float]], delta: float, strict: float, grid: Sequence[float]
) -> dict[str, Any]:
    """D-146: strict tier, delta* (smallest margin every method's step-level interval passes) and
    the grid curve, all on the step-level TOST intervals."""
    reach = max(max(abs(lo), abs(hi)) for lo, hi in intervals.values())
    return {
        "strict": {"delta": strict, "within": reach < strict},
        "delta_star": reach,
        "grid": {f"{g:g}": reach < g for g in grid},
        "delta": delta,
    }


def _tost_interval_at(
    dbar: np.ndarray, groups: np.ndarray, idx: np.ndarray, level: float, *, degenerate: bool
) -> tuple[dict[str, tuple[float, float]], int]:
    """Complete-case TOST intervals at ``level`` using the contrast's shared bootstrap indices."""
    sums = cluster_sums(dbar, None, groups)
    dr = bootstrap_draws(sums, idx)
    m, se = float(dr.m_hat[0]), float(dr.se_hat[0])
    if degenerate:
        return {"studentized": (m, m), "percentile": (m, m)}, 0
    si = studentized_interval(m, se, dr.rstar[:, 0], dr.sestar[:, 0], level)
    return {
        "studentized": (si.low, si.high),
        "percentile": percentile_interval(dr.rstar[:, 0], level),
    }, si.n_dropped


def _eval_worst_case(
    metrics: Sequence[str],
    res: ContrastResult,
    wc_inputs: Mapping[str, Mapping[str, Any]],
    groups: np.ndarray,
    *,
    margins: Mapping[str, float],
    alpha: float,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    trust: Mapping[str, bool],
) -> dict[str, dict[str, Any]]:
    """Run worst-case arm checks for metrics present in ``wc_inputs`` (D-279)."""
    out: dict[str, dict[str, Any]] = {}
    for m in metrics:
        if m not in wc_inputs:
            continue
        wc_in = wc_inputs[m]
        wc_dbar = seed_averaged(np.asarray(wc_in["delta"], dtype=float))
        wc_res = paired_contrast(
            {m: wc_dbar},
            {m: np.zeros_like(wc_dbar)},
            clusters=groups,
            margins={m: margins[m]},
            alpha=alpha,
            ci_level=0.95,
            ci_method="percentile",
            tost_methods=TOST_METHODS,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=copy.deepcopy(rng_boot),
            rng_perm=worst_case_perm_rng(rng_perm),
            trusted={m: trust[m]},
        )
        wc_row = wc_res.rows[m]
        cc_row = res.rows[m]
        s_dir = same_direction(cc_row.mean_delta, wc_row.mean_delta)
        raw_p = float(wc_in["models_p"]) if wc_in.get("models_p") is not None else wc_row.p_perm
        p_mom_raw = 1.0 if wc_row.degenerate else float(mom.p_value(wc_in["mom"]))
        out[m] = {
            "dbar": wc_dbar,
            "row": wc_row,
            "mom": wc_in["mom"],
            "same_dir": s_dir,
            "p_models_raw": raw_p,
            "p_models_dir": raw_p if s_dir else 1.0,
            "p_mom_raw": p_mom_raw,
            "p_mom_dir": p_mom_raw if s_dir else 1.0,
            "tost_mom": 1.0 if wc_row.degenerate else float(mom.tost_p(wc_in["mom"], margins[m])),
            "meta": wc_in,
        }
    return out


def contrast_core(
    deltas: Mapping[str, np.ndarray],
    groups: np.ndarray,
    *,
    margins: Mapping[str, float],
    strict: Mapping[str, float],
    grids: Mapping[str, Sequence[float]],
    alpha: float,
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    rng_two_level: np.random.Generator | None,
    moms: Mapping[str, mom.MoM],
    trusted: Mapping[str, bool] | None = None,
    models_p: Mapping[str, float] | None = None,
    gate_fn: GateFn | None = None,
    condition_fn: ConditionFn | None = None,
    degenerate_notes: Mapping[str, str] | None = None,
    family_size: int | None = FAMILY_SIZE,
    perm_batch: int = PERM_BATCH,
    worst_case: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Both claim levels for one contrast. ``deltas[m]`` is (n, S) for the two-level view, and its
    seed mean is the per-case score. ``models_p`` replaces the group sign-flip p as the "these
    models" superiority decider (type ii: the 252-split p, D-128). Every Holm family has exactly
    ``family_size`` (3) members (plan section 8: "Holm stays at 3 in every family"); a metric that
    can't be tested enters with p := 1, never by shrinking the family."""
    metrics = list(deltas)
    if family_size is not None and len(metrics) != family_size:
        raise StatsError(f"a Holm family has {family_size} members (plan §8), got {metrics}")
    trust = dict.fromkeys(metrics, True) | dict(trusted or {})
    trust_list = [trust[m] for m in metrics]
    dbar = {m: seed_averaged(np.asarray(deltas[m], dtype=float)) for m in metrics}
    res: ContrastResult = paired_contrast(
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
    wc_arms = (
        _eval_worst_case(
            metrics,
            res,
            worst_case,
            groups,
            margins=margins,
            alpha=alpha,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_boot,
            rng_perm=rng_perm,
            trust=trust,
        )
        if worst_case
        else {}
    )
    # Complete-case baseline families (used directly when no worst-case arm is active, and as
    # counterfactual complete-case reference under D-279)
    p_models_cc = {m: (models_p or {}).get(m, res.rows[m].p_perm) for m in metrics}
    sup_models_cc = (
        res.superiority
        if models_p is None
        else holm([p_models_cc[m] for m in metrics], alpha, method="holm", trusted=trust_list)
    )
    p_mom_cc = {m: mom.p_value(moms[m]) for m in metrics}
    # D-209: a degenerate metric's procedure level is undetermined -> p := 1 there, so it can't
    # change another metric's procedure verdict (review C1, research/code_reviews/
    # final_analysis_core.md); its "these models" superiority runs as usual.
    p_proc_cc = [
        1.0 if res.rows[m].degenerate else max(p_models_cc[m], p_mom_cc[m]) for m in metrics
    ]
    sup_proc_cc = holm(p_proc_cc, alpha, method="holm", trusted=trust_list)
    p3_cc = {
        m: dict(res.rows[m].tost_p)
        | {"mom": 1.0 if res.rows[m].degenerate else mom.tost_p(moms[m], margins[m])}
        for m in metrics
    }
    proc_tost_cc = _holm_procedure_tost(p3_cc, alpha, trust_list, metrics)

    if wc_arms:
        p_models_comb = {
            m: (max(p_models_cc[m], wc_arms[m]["p_models_dir"]) if m in wc_arms else p_models_cc[m])
            for m in metrics
        }
        sup_models = holm(
            [p_models_comb[m] for m in metrics], alpha, method="holm", trusted=trust_list
        )
        p_proc_comb = [
            (
                1.0
                if (res.rows[m].degenerate or wc_arms[m]["row"].degenerate)
                else max(
                    p_models_cc[m],
                    p_mom_cc[m],
                    wc_arms[m]["p_models_dir"],
                    wc_arms[m]["p_mom_dir"],
                )
            )
            if m in wc_arms
            else p_proc_cc[j]
            for j, m in enumerate(metrics)
        ]
        sup_proc = holm(p_proc_comb, alpha, method="holm", trusted=trust_list)
        p2_comb = {}
        p3_comb = {}
        for m in metrics:
            row = res.rows[m]
            if m in wc_arms:
                w = wc_arms[m]
                if row.degenerate or w["row"].degenerate:
                    p2_comb[m] = {"studentized": 1.0, "percentile": 1.0}
                    p3_comb[m] = {"studentized": 1.0, "percentile": 1.0, "mom": 1.0}
                else:
                    p2_comb[m] = {k: max(row.tost_p[k], w["row"].tost_p[k]) for k in TOST_METHODS}
                    p3_comb[m] = p2_comb[m] | {"mom": max(p3_cc[m]["mom"], w["tost_mom"])}
            else:
                p2_comb[m] = dict(row.tost_p)
                p3_comb[m] = p3_cc[m]
        tost_models_comb = holm_tost(
            [p2_comb[m] for m in metrics], alpha, method="holm", trusted=trust_list
        )
        proc_tost = _holm_procedure_tost(p3_comb, alpha, trust_list, metrics)
        idx_shared = family_indices(rng_boot, len(np.unique(groups)), n_boot)
    else:
        p_models_comb = p_models_cc
        sup_models = sup_models_cc
        p_proc_comb = p_proc_cc
        sup_proc = sup_proc_cc
        p2_comb = {m: dict(res.rows[m].tost_p) for m in metrics}
        p3_comb = p3_cc
        tost_models_comb = res.tost
        proc_tost = proc_tost_cc
        idx_shared = None

    out: dict[str, Any] = {}
    for j, m in enumerate(metrics):
        row = res.rows[m]
        mt = tost_models_comb[j]
        pt = proc_tost[m]
        tost_verdict_m = "degenerate_undetermined" if row.degenerate else mt.verdict
        level_models, level_proc = mt.level, pt["level"]
        if idx_shared is not None and abs(level_models - row.tost_level) > 1e-12:
            tost_interval_m, n_drop_m = _tost_interval_at(
                dbar[m], groups, idx_shared, level_models, degenerate=row.degenerate
            )
        else:
            tost_interval_m, n_drop_m = row.tost_interval, row.n_dropped_studentized
        # D-279 (G-32): evaluate GREEN's combined gate at the stricter of complete-case and
        # combined Holm levels so a step shift to a laxer level can never create a claim.
        gate_level_m = max(level_models, row.tost_level) if m in wc_arms else level_models
        gate_level_p = max(level_proc, proc_tost_cc[m]["level"]) if m in wc_arms else level_proc
        gate_models = gate_fn(m, gate_level_m) if gate_fn else None
        gate_proc = gate_fn(m, gate_level_p) if gate_fn else None
        mom_ci = mom.interval(moms[m], level_proc)
        within_proc = pt["verdict"] == "equivalent"
        cond_m = condition_fn(m, "models", level_models) if condition_fn else None
        cond_p = condition_fn(m, "procedure", level_proc) if condition_fn else None
        if cond_p is not None and not cond_p["holds"]:
            within_proc = False  # D-242 removes the procedure pass too; it never creates one
        margin = _margin_rows(tost_interval_m, margins[m], strict[m], grids[m])
        comp_models = {f"case_{k}": v for k, v in row.tost_p.items()}
        if cond_m is not None:  # D-242's entity view, where the pass rule applies it
            comp_models |= {f"entity_view_{k}": v for k, v in cond_m["tost"]["p"].items()}
        if m in wc_arms:
            w = wc_arms[m]
            comp_models |= {f"worst_case_case_{k}": v for k, v in w["row"].tost_p.items()}
            comp_proc = comp_models | {"mom": p3_cc[m]["mom"], "worst_case_mom": w["tost_mom"]}
        else:
            comp_proc = comp_models | {"mom": p3_cc[m]["mom"]}
        note = (degenerate_notes or {}).get(m) or row.degenerate_note
        sig_models = bool(sup_models.rejected[j]) and trust[m]
        sig_proc = bool(sup_proc.rejected[j]) and trust[m]
        cond_override = (
            cond_m.get("override") if cond_m is not None and not cond_m["holds"] else None
        )
        words = V.wording(
            m,
            delta=margins[m],
            sig_models=sig_models,
            sig_procedure=sig_proc and not row.degenerate,
            tost_models=tost_verdict_m,
            within_procedure=within_proc,
            gate_models=gate_models,
            gate_procedure=gate_proc,
            strict=margin["strict"],
            degenerate_note=note,
            untrusted=not trust[m],
            override=cond_override,
        )
        if (
            cond_m is not None
            and cond_m["holds"]
            and cond_p is not None
            and not cond_p["holds"]
            and pt["verdict"] == "equivalent"
        ):
            words = dict(words) | {
                "notes": [*words["notes"], "procedure margin not robust to zero-entity references"]
            }
        wc_report = None
        if m in wc_arms:
            w = wc_arms[m]
            wrow = w["row"]
            gate_m_cc = (
                gate_models
                if abs(row.tost_level - gate_level_m) <= 1e-12
                else (gate_fn(m, row.tost_level) if gate_fn else None)
            )
            gate_p_cc = (
                gate_proc
                if abs(proc_tost_cc[m]["level"] - gate_level_p) <= 1e-12
                else (gate_fn(m, proc_tost_cc[m]["level"]) if gate_fn else None)
            )
            margin_cc = _margin_rows(row.tost_interval, margins[m], strict[m], grids[m])
            sig_m_cc = bool(sup_models_cc.rejected[j]) and trust[m]
            sig_p_cc = bool(sup_proc_cc.rejected[j]) and trust[m] and not row.degenerate
            within_p_cc = proc_tost_cc[m]["verdict"] == "equivalent"
            cc_words = V.wording(
                m,
                delta=margins[m],
                sig_models=sig_m_cc,
                sig_procedure=sig_p_cc,
                tost_models=row.tost_verdict,
                within_procedure=within_p_cc,
                gate_models=gate_m_cc,
                gate_procedure=gate_p_cc,
                strict=margin_cc["strict"],
                degenerate_note=note,
                untrusted=not trust[m],
                override=cond_override,
            )
            # Standalone worst-case Holm swap view for co-reporting
            wc_sup_m = holm(
                [w["p_models_raw"] if k == m else p_models_cc[k] for k in metrics],
                alpha,
                method="holm",
                trusted=trust_list,
            )
            wc_sup_p = holm(
                [
                    (1.0 if wrow.degenerate else max(w["p_models_raw"], w["p_mom_raw"]))
                    if k == m
                    else p_proc_cc[idx_k]
                    for idx_k, k in enumerate(metrics)
                ],
                alpha,
                method="holm",
                trusted=trust_list,
            )
            wc_tost_m = holm_tost(
                [
                    ({"studentized": 1.0, "percentile": 1.0} if wrow.degenerate else wrow.tost_p)
                    if k == m
                    else res.rows[k].tost_p
                    for k in metrics
                ],
                alpha,
                method="holm",
                trusted=trust_list,
            )[j]
            wc_p3_swap = p3_cc | {
                m: (
                    {"studentized": 1.0, "percentile": 1.0, "mom": 1.0}
                    if wrow.degenerate
                    else (dict(wrow.tost_p) | {"mom": w["tost_mom"]})
                )
            }
            wc_proc_tost = _holm_procedure_tost(wc_p3_swap, alpha, trust_list, metrics)[m]
            wc_tv = "degenerate_undetermined" if wrow.degenerate else wc_tost_m.verdict
            wc_iv_m, _ = _tost_interval_at(
                w["dbar"], groups, idx_shared, wc_tost_m.level, degenerate=wrow.degenerate
            )
            wc_gate_m = gate_fn(m, wc_tost_m.level) if gate_fn else None
            wc_gate_p = gate_fn(m, wc_proc_tost["level"]) if gate_fn else None
            wc_margin = _margin_rows(wc_iv_m, margins[m], strict[m], grids[m])
            wc_words = V.wording(
                m,
                delta=margins[m],
                sig_models=bool(wc_sup_m.rejected[j]) and trust[m],
                sig_procedure=bool(wc_sup_p.rejected[j]) and trust[m] and not wrow.degenerate,
                tost_models=wc_tv,
                within_procedure=wc_proc_tost["verdict"] == "equivalent",
                gate_models=wc_gate_m,
                gate_procedure=wc_gate_p,
                strict=wc_margin["strict"],
                degenerate_note=wrow.degenerate_note,
                untrusted=not trust[m],
                override=cond_override,
            )
            words = reconcile_verdict(
                cc_words,
                words,
                sig_models_comb=sig_models,
                sig_proc_comb=sig_proc and not row.degenerate,
                within_proc_comb=within_proc,
                sig_proc_cc=sig_p_cc,
                within_proc_cc=within_p_cc,
                same_dir=w["same_dir"],
                sig_models_cc=sig_m_cc,
            )
            wc_report = {
                "n": wrow.n_complete,
                "n_complete": row.n_complete,
                "quantile": w["meta"]["quantile"],
                "n_missing_outputs_image": w["meta"]["n_missing_outputs_image"],
                "n_missing_outputs_comparator": w["meta"]["n_missing_outputs_comparator"],
                "mean_delta": wrow.mean_delta,
                "ci95": list(wrow.ci),
                "same_direction": w["same_dir"],
                "degenerate": wrow.degenerate,
                "these_models": {
                    "p": w["p_models_raw"],
                    "p_directional": w["p_models_dir"],
                    "p_holm_adjusted": float(wc_sup_m.adjusted[j]),
                    "significant": bool(wc_sup_m.rejected[j]) and trust[m],
                    "tost_p": wrow.tost_p,
                    "tost_step": wc_tost_m.step,
                    "tost_level": wc_tost_m.level,
                    "tost_interval": {k: list(v) for k, v in wc_iv_m.items()},
                    "tost_verdict": wc_tv,
                },
                "procedure": {
                    "p_mom": w["p_mom_raw"],
                    "p_mom_directional": w["p_mom_dir"],
                    "p_holm_adjusted": float(wc_sup_p.adjusted[j]),
                    "significant": bool(wc_sup_p.rejected[j]) and trust[m] and not wrow.degenerate,
                    "tost_mom": w["tost_mom"],
                    "tost_step": wc_proc_tost["step"],
                    "tost_level": wc_proc_tost["level"],
                    "tost_verdict": wc_proc_tost["verdict"],
                    "mom_interval": list(mom.interval(w["mom"], wc_proc_tost["level"])),
                },
                "verdict": wc_words,
                "complete_case_verdict": cc_words,
            }
        claimed_models = (
            tost_verdict_m == "equivalent"
            and bool(gate_models and gate_models.get("passed"))
            and (cond_m is None or cond_m["holds"])
            and words["row"] != "overridden"
        )
        claimed_proc = (
            claimed_models
            and within_proc
            and bool(gate_proc and gate_proc.get("passed"))
            and (words["row"] != "sig_within" or (sig_proc and not row.degenerate))
        )
        d268 = {
            "these_models": V.d268_cell(
                comp_models, claimed=claimed_models, level=level_models, degenerate=row.degenerate
            ),
            "procedure": V.d268_cell(
                comp_proc, claimed=claimed_proc, level=level_proc, degenerate=row.degenerate
            ),
        }
        if not wc_arms:
            borderline = row.p_perm_borderline
        else:
            if m in wc_arms:
                w = wc_arms[m]
                if models_p is not None or not w["same_dir"]:
                    mc_se = 0.0
                elif w["p_models_raw"] >= p_models_cc[m]:
                    mc_se = w["row"].p_perm_mc_se
                else:
                    mc_se = row.p_perm_mc_se
            else:
                mc_se = 0.0 if models_p is not None else row.p_perm_mc_se
            cut = alpha / (len(metrics) - sup_models.step[j] + 1)
            borderline = bool(abs(p_models_comb[m] - cut) <= 2 * mc_se)
        out[m] = {
            "n_complete": row.n_complete,
            "n_cases": int(np.asarray(groups).size),
            "mean_delta": row.mean_delta,
            "ci95": list(row.ci),
            "these_models": {
                "p": p_models_cc[m],
                "p_combined": p_models_comb[m],
                "p_sign_flip": row.p_perm,
                "p_mc_se": row.p_perm_mc_se,
                "borderline": borderline,
                "p_holm_adjusted": float(sup_models.adjusted[j]),
                "significant": sig_models,
                "tost_p": row.tost_p,
                "tost_p_combined": p2_comb[m],
                "tost_step": mt.step,
                "tost_level": level_models,
                "tost_interval": {k: list(v) for k, v in tost_interval_m.items()},
                "tost_verdict": tost_verdict_m,
                "gate": gate_models,
                "n_dropped_studentized": n_drop_m,
            },
            "procedure": {
                "p_mom": p_mom_cc[m],
                "p_order": p_proc_comb[j],
                "p_holm_adjusted": float(sup_proc.adjusted[j]),
                "significant": sig_proc and not row.degenerate,
                "tost_p": p3_cc[m],
                "tost_p_combined": p3_comb[m],
                "tost_step": pt["step"],
                "tost_level": level_proc,
                "tost_verdict": pt["verdict"],
                "mom_interval": list(mom_ci),
                "gate": gate_proc,
            },
            "mom": moms[m].as_dict(),
            "per_seed_mean_delta": list(moms[m].seed_means),
            "margins": margin,
            "d268_95_column": d268,
            "tie_rate": row.tie_rate,
            "degenerate": row.degenerate,
            "degenerate_note": note,
            "trusted": trust[m],
            "wording": words,
            "condition": {"models": cond_m, "procedure": cond_p} if condition_fn else None,
            "worst_case": wc_report,
        }
        if rng_two_level is not None:
            out[m]["two_level"] = two_level_interval(
                np.asarray(deltas[m], dtype=float),
                groups,
                copy.deepcopy(rng_two_level),
                n_boot,
                0.95,
            )
    return {"metrics": out, "alpha": alpha, "provenance": res.provenance}


def _holm_procedure_tost(
    p3: Mapping[str, Mapping[str, float]], alpha: float, trusted: list[bool], metrics: list[str]
) -> dict[str, dict[str, Any]]:
    """Holm over the procedure-level TOST family, ordered by max of 3 (D-145, D-211); a metric
    passes at step j iff all three p <= alpha_j (D-130); otherwise it is not rejected and Holm
    stops, with the reason."""
    m = len(metrics)
    keys = [max(p3[x].values()) if trusted[i] else 1.0 for i, x in enumerate(metrics)]
    order = np.lexsort((~np.array(trusted), np.array(keys)))
    out: dict[str, dict[str, Any]] = {}
    stopped = False
    for j, i in enumerate(order, start=1):
        x = metrics[i]
        a_j = alpha / (m - j + 1)
        passes = {k: float(v) <= a_j for k, v in p3[x].items()}
        if not trusted[i]:
            verdict, stopped = "untrusted_not_rejected", True
        elif stopped:
            verdict = "not_tested_holm_stopped"
        elif all(passes.values()):
            verdict = "equivalent"
        elif passes["studentized"] and passes["percentile"]:
            verdict, stopped = "equivalent_these_models_undetermined_procedure", True
        elif passes["studentized"] != passes["percentile"]:
            verdict, stopped = "undetermined_method_disagreement", True
        else:
            verdict, stopped = "not_shown_equivalent", True
        out[x] = {
            "step": j,
            "alpha_step": a_j,
            "level": 1 - 2 * a_j,
            "passes": passes,
            "verdict": verdict,
        }
    return out


def type_i(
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
    rng_two_level: np.random.Generator | None,
    comparator: Cell = NO_IMAGE,
    image: Cell = IMAGE,
    form: str | None = None,
    trusted: Mapping[str, bool] | None = None,
    gate_fn: GateFn | None = None,
    condition_fn: ConditionFn | None = None,
    family_size: int | None = FAMILY_SIZE,
    perm_batch: int = PERM_BATCH,
    worst_case_quantile: float = DEFAULT_QUANTILE,
) -> dict[str, Any]:
    """The type (i) table (or any within-model contrast with another comparator cell, e.g. a
    view): Delta = image - comparator per seed, oriented (D-077)."""
    groups = table.cases.group
    deltas = {m: oriented_delta(table, m, image, comparator, form) for m in metrics}
    notes = degenerate_notes_for(table, deltas, image, comparator)
    moms = {}
    for m in metrics:
        ok = complete_cases(deltas[m])
        if ok.sum() < 2:
            raise StatsError(f"{m}: fewer than 2 complete cases")
        moms[m] = mom.mom_type_i(deltas[m][ok], groups[ok])
    worst_case: dict[str, Mapping[str, Any]] = {}
    if GREEN_METRIC in metrics:
        wc_data = green_worst_case_data(
            table, image, comparator, form=form, quantile=worst_case_quantile
        )
        if wc_data is not None:
            worst_case[GREEN_METRIC] = wc_data | {
                "mom": mom.mom_type_i(wc_data["delta"], groups),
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
        rng_two_level=rng_two_level,
        moms=moms,
        trusted=trusted,
        gate_fn=gate_fn,
        condition_fn=condition_fn,
        degenerate_notes=notes,
        family_size=family_size,
        perm_batch=perm_batch,
        worst_case=worst_case or None,
    )
    out["contrast"] = {
        "image": list(image),
        "comparator": list(comparator),
        "form": form or table.primary_form,
        "seeds": list(table.seeds),
    }
    out["d240_note"] = (
        "Type (i) measures the effect of withholding the image, breakage included (D-240): a "
        "significant verdict is worded 'withholding the image changes (worsens) the Impression', "
        "never 'the model uses the X-ray's content'."
    )
    return out


def degenerate_notes_for(
    table: Table, deltas: Mapping[str, np.ndarray], image: Cell, comparator: Cell
) -> dict[str, str]:
    """D-209's wording for each metric whose seed-averaged Delta is one constant over its complete
    cases: "Δ = c on [metric] in all k complete cases (G groups); x% string-identical output
    pairs", G counting the groups that hold a complete case; x over the complete cases' output
    pairs (all seeds), when both cells have generation rows."""
    out = {}
    same = None
    if table.has_gen(image) and table.has_gen(comparator):
        from vlsft.analysis.labels import identical

        same = identical(table.outputs(image), table.outputs(comparator))
    for m, d in deltas.items():
        dbar = seed_averaged(np.asarray(d, dtype=float))
        ok = np.isfinite(dbar)
        if not ok.any():
            continue
        vals = dbar[ok]
        if np.ptp(vals) > 1e-12 * max(1.0, float(np.abs(vals).max())):
            continue
        g = len(np.unique(table.cases.group[ok]))
        text = f"Δ = {float(vals[0]):g} on {m} in all {int(ok.sum())} complete cases ({g} groups)"
        if same is not None:
            pairs = same[ok]
            x = 100.0 * float(np.nanmean(pairs)) if np.isfinite(pairs).any() else float("nan")
            text += f"; {x:.1f}% string-identical output pairs"
        out[m] = text + " (D-209)"
    return out
