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
from vlsft.analysis.table import (
    DONOR_OPP,
    DONOR_SAME,
    IMAGE,
    Cell,
    Table,
    complete_cases,
    oriented_delta,
)
from vlsft.analysis.typei import FAMILY_SIZE, PERM_BATCH, _margin_rows, seed_averaged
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
) -> dict[str, Any]:
    """The whole §7.4 section. ``gate_fn(metric, level, case_mask, direction_mask)`` runs D-147's
    gate on the opposite-label donor outputs: ``case_mask`` = the TOST's case set, and
    ``direction_mask`` (None when pooled) restricts the one pooled perturbation run to a direction,
    whose dose is then counted against that direction's own n_inj (D-245)."""
    groups = table.cases.group
    if family_size is not None and len(metrics) != family_size:
        raise StatsError(f"a Holm family has {family_size} members (plan §8), got {metrics}")
    trust = dict.fromkeys(metrics, True) | dict(trusted or {})
    donors = donor_clusters(table, DONOR_OPP)
    deltas = {m: oriented_delta(table, m, IMAGE, DONOR_OPP) for m in metrics}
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
    moms = {}
    for m in metrics:
        ok = complete_cases(deltas[m])
        moms[m] = mom.mom_type_i(deltas[m][ok], groups[ok])
    # superiority, both levels (D-134 decided per D-130)
    p_perm = [pooled.rows[m].p_perm for m in metrics]
    sup = holm(p_perm, alpha, method="holm", trusted=[trust[m] for m in metrics])
    p_proc = [  # D-209: a degenerate metric's procedure level is undetermined (p := 1)
        1.0 if pooled.rows[m].degenerate else max(pooled.rows[m].p_perm, mom.p_value(moms[m]))
        for m in metrics
    ]
    sup_proc = holm(p_proc, alpha, method="holm", trusted=[trust[m] for m in metrics])

    # per-direction TOSTs on donor-cluster bootstraps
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

    def p_all(m: str, with_mom: bool) -> dict[str, float]:
        row = pooled.rows[m]
        ps = {f"pooled_{k}": v for k, v in row.tost_p.items()}
        for d, r in dirs[m].items():
            ps |= {f"{d}_{k}": v for k, v in r["p"].items()}
        if with_mom:
            ps["pooled_mom"] = 1.0 if row.degenerate else mom.tost_p(moms[m], margins[m])
        return ps

    tl = [trust[m] for m in metrics]
    fam_models = _holm(
        [max(p_all(m, False).values()) for m in metrics],
        [p_all(m, False) for m in metrics],
        alpha,
        tl,
    )
    fam_proc = _holm(
        [max(p_all(m, True).values()) for m in metrics],
        [p_all(m, True) for m in metrics],
        alpha,
        tl,
    )

    out: dict[str, Any] = {}
    for j, m in enumerate(metrics):
        row = pooled.rows[m]
        fm, fp = fam_models[j], fam_proc[j]
        pooled_cases = np.isfinite(dbar[m])

        def gates_at(level: float, m: str = m, pooled_cases=pooled_cases) -> dict[str, Any]:
            if gate_fn is None:
                return {}
            g = {"pooled": gate_fn(m, level, pooled_cases, None)}
            for d, r in dirs[m].items():
                g[d] = gate_fn(m, level, pooled_cases & r["mask"], r["mask"])
            return g

        gates_m = gates_at(fm["level"])
        # the procedure claim has its own Holm step, so its own gate level (R-3 as for type (i))
        gates_p = gates_m if fp["level"] == fm["level"] else gates_at(fp["level"])
        ok_m = bool(gates_m) and all(g.get("passed") for g in gates_m.values())
        ok_p = bool(gates_p) and all(g.get("passed") for g in gates_p.values())
        intervals = {f"pooled_{k}": v for k, v in row.tost_interval.items()}
        for d, r in dirs[m].items():
            intervals |= {
                f"{d}_{k}": tuple(v) for k, v in _interval(r["draws"], fm["level"]).items()
            }
        margin = _margin_rows(
            intervals, margins[m], (strict or {}).get(m, float("nan")), (grids or {}).get(m, ())
        )
        margin["strict"]["label"] = "analogy"  # D-245: the 0.0025 tier is "analogy" here
        pooled_disagree = (
            row.tost_p["studentized"] <= fm["alpha_step"] < row.tost_p["percentile"]
            or row.tost_p["percentile"] <= fm["alpha_step"] < row.tost_p["studentized"]
        )
        if row.degenerate:
            tost_models = "degenerate_undetermined"
        elif fm["verdict"] == "not_shown_equivalent" and pooled_disagree:
            tost_models = "undetermined_method_disagreement"
        else:
            tost_models = fm["verdict"]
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
        words = V.wording(
            m,
            delta=margins[m],
            sig_models=bool(sup.rejected[j]) and trust[m],
            sig_procedure=bool(sup_proc.rejected[j]) and trust[m],
            tost_models=tost_models,
            within_procedure=fp["verdict"] == "equivalent",
            gate_models=gate_models,
            gate_procedure={"passed": ok_p},
            strict=margin["strict"],
            degenerate_note=row.degenerate_note,
            untrusted=not trust[m],
        )
        name = V.metric_name(m)
        text = words["text"].replace(
            f"mean {name} changes by",
            f"with another patient's opposite-label X-ray, mean {name} changes by",
        )
        text = text.replace(
            f"{name} differed with vs without the image", f"{name}: {SUPERIORITY_WORDING}"
        )
        if words["row"] == "gate_fail" and failing_m:
            text += f" (gate failed: {', '.join(failing_m)})"
        words = words | {"text": text}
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
                "gate": gates_m.get(d),
                "gate_procedure_step": gates_p.get(d),
                "label": "descriptive (D-134); its TOST is part of the pass rule (D-245)",
            }
        claimed_models = tost_models == "equivalent" and ok_m
        d268 = {
            "these_models": V.d268_cell(
                dict(p_all(m, False)),
                claimed=claimed_models,
                level=fm["level"],
                degenerate=row.degenerate,
            ),
            "procedure": V.d268_cell(
                p_all(m, True),
                claimed=claimed_models and fp["verdict"] == "equivalent" and ok_p,
                level=fp["level"],
                degenerate=row.degenerate,
            ),
        }
        out[m] = {
            "d268_95_column": d268,
            "n_complete": row.n_complete,
            "mean_delta": row.mean_delta,
            "ci95": list(row.ci),
            "these_models": {
                "p": row.p_perm,
                "p_mc_se": row.p_perm_mc_se,
                "borderline": row.p_perm_borderline,
                "p_holm_adjusted": float(sup.adjusted[j]),
                "significant": bool(sup.rejected[j]) and trust[m],
                "tost_pooled_p": row.tost_p,
                "tost": fm,
                "gates": gates_m or None,
            },
            "procedure": {
                "p_mom": mom.p_value(moms[m]),
                "p_holm_adjusted": float(sup_proc.adjusted[j]),
                "significant": bool(sup_proc.rejected[j]) and trust[m] and not row.degenerate,
                "tost": fp,
                "mom_interval": list(mom.interval(moms[m], fp["level"])),
                "gates": gates_p or None,
            },
            "mom": moms[m].as_dict(),
            "per_direction": per_dir,
            "margins": margin,
            "wording": words,
            "degenerate": row.degenerate,
            "degenerate_note": row.degenerate_note,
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
