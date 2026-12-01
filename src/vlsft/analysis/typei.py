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
from vlsft.stats import mom
from vlsft.stats.contrast import ContrastResult, paired_contrast
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.multiplicity import TOST_METHODS, holm
from vlsft.stats.resample import draw_indices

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
    # "these models" superiority: Holm on the decider p (sign-flip, or the 252-split for type ii)
    p_models = {m: (models_p or {}).get(m, res.rows[m].p_perm) for m in metrics}
    sup_models = (
        res.superiority
        if models_p is None
        else holm(
            [p_models[m] for m in metrics],
            alpha,
            method="holm",
            trusted=[trust[m] for m in metrics],
        )
    )
    # procedure superiority: Holm on max(p_models, p_MoM) (D-130)
    p_mom = {m: mom.p_value(moms[m]) for m in metrics}
    # D-209: a degenerate metric's procedure level is undetermined -> p := 1 there, so it can't
    # change another metric's procedure verdict (review C1, research/code_reviews/
    # final_analysis_core.md); its "these models" superiority runs as usual.
    p_proc = [1.0 if res.rows[m].degenerate else max(p_models[m], p_mom[m]) for m in metrics]
    sup_proc = holm(p_proc, alpha, method="holm", trusted=[trust[m] for m in metrics])
    # procedure TOST: Holm on max of 3 (D-145, D-211); the MoM leg is p := 1 when degenerate (D-209)
    p3 = {}
    for m in metrics:
        row = res.rows[m]
        p3[m] = dict(row.tost_p) | {
            "mom": 1.0 if row.degenerate else mom.tost_p(moms[m], margins[m])
        }
    proc_tost = _holm_procedure_tost(p3, alpha, [trust[m] for m in metrics], metrics)

    out: dict[str, Any] = {}
    for j, m in enumerate(metrics):
        row = res.rows[m]
        pt = proc_tost[m]
        level_models, level_proc = row.tost_level, pt["level"]
        gate_models = gate_fn(m, level_models) if gate_fn else None
        gate_proc = gate_fn(m, level_proc) if gate_fn else None
        mom_ci = mom.interval(moms[m], level_proc)
        within_proc = pt["verdict"] == "equivalent"
        cond_m = condition_fn(m, "models", level_models) if condition_fn else None
        cond_p = condition_fn(m, "procedure", level_proc) if condition_fn else None
        if cond_p is not None and not cond_p["holds"]:
            within_proc = False  # D-242 removes the procedure pass too; it never creates one
        margin = _margin_rows(row.tost_interval, margins[m], strict[m], grids[m])
        comp_models = {f"case_{k}": v for k, v in row.tost_p.items()}
        if cond_m is not None:  # D-242's entity view, where the pass rule applies it
            comp_models |= {f"entity_view_{k}": v for k, v in cond_m["tost"]["p"].items()}
        comp_proc = comp_models | {"mom": p3[m]["mom"]}
        claimed_models = (
            row.tost_verdict == "equivalent"
            and bool(gate_models and gate_models.get("passed"))
            and (cond_m is None or cond_m["holds"])
        )
        claimed_proc = (
            claimed_models and within_proc and bool(gate_proc and gate_proc.get("passed"))
        )
        d268 = {
            "these_models": V.d268_cell(
                comp_models, claimed=claimed_models, level=level_models, degenerate=row.degenerate
            ),
            "procedure": V.d268_cell(
                comp_proc, claimed=claimed_proc, level=level_proc, degenerate=row.degenerate
            ),
        }
        note = (degenerate_notes or {}).get(m) or row.degenerate_note
        sig_models = bool(sup_models.rejected[j]) and trust[m]
        sig_proc = bool(sup_proc.rejected[j]) and trust[m]
        words = V.wording(
            m,
            delta=margins[m],
            sig_models=sig_models,
            sig_procedure=sig_proc,
            tost_models=row.tost_verdict,
            within_procedure=within_proc,
            gate_models=gate_models,
            gate_procedure=gate_proc,
            strict=margin["strict"],
            degenerate_note=note,
            untrusted=not trust[m],
            override=cond_m.get("override") if cond_m is not None and not cond_m["holds"] else None,
        )
        out[m] = {
            "n_complete": row.n_complete,
            "n_cases": int(np.asarray(groups).size),
            "mean_delta": row.mean_delta,
            "ci95": list(row.ci),
            "these_models": {
                "p": p_models[m],
                "p_sign_flip": row.p_perm,
                "p_mc_se": row.p_perm_mc_se,
                "borderline": row.p_perm_borderline,
                "p_holm_adjusted": float(sup_models.adjusted[j]),
                "significant": sig_models,
                "tost_p": row.tost_p,
                "tost_step": row.tost_step,
                "tost_level": level_models,
                "tost_interval": {k: list(v) for k, v in row.tost_interval.items()},
                "tost_verdict": row.tost_verdict,
                "gate": gate_models,
                "n_dropped_studentized": row.n_dropped_studentized,
            },
            "procedure": {
                "p_mom": p_mom[m],
                "p_order": p_proc[j],
                "p_holm_adjusted": float(sup_proc.adjusted[j]),
                "significant": sig_proc and not row.degenerate,
                "tost_p": p3[m],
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
