"""The positive-control (assay-sensitivity) gate (plan section 10; D-147, D-164, D-197-D-200, D-211,
D-212; binding spec ``research/d147_lexicon_choice.md`` v2.2 section 5 items 9-13).

- **Statistic (item 9, D-164):** per case and seed, the degradation for each primary:
  original - perturbed for ROUGE-L and ``radgraph_partial`` (higher is better), perturbed -
  original for the GREEN significant-error count (fewer is better). A case not edited in a seed
  contributes 0 in that seed. Then averaged over seeds. Missing values (a GREEN parse failure,
  D-080) follow the main analysis's complete cases: the gate's case set is the contrast's
  complete-case set (the same case set as its TOST, D-245 wording), minus any case whose edited
  seed has no perturbed score; the number dropped is reported.
- **Gate (item 10):** the lower bound of the metric's studentized bootstrap interval (D-038,
  D-037 groups, D-100) at the family's own Holm-step level (D-211) must be >= delta; it never
  enters Holm. The bootstrap uses the family's shared index draw (I-R2).
- **Wording (item 11):** pass -> "positive control: k injected errors per 100 cases, x% of them
  generic normal-statement flips" (k, x pooled over seeds; per seed in the table); fail ->
  "undetermined / insensitive at δ" (plan §7.2a writes "undetermined: insensitive at δ").
- **Always reported (item 12):** calibration (per-error shift by type and tier; δ in injected
  errors per 100), the specific-dose reading (n_inj / N x the equal-weight mean of the FP1, FN and
  laterality per-error shifts, percentile bootstrap at the Holm-step level, lower bound vs δ,
  descriptive; a type with < 10 pooled edits is "too few"), the achieved-mix-weighted version,
  and "carried by generic flips" when the gate passes but the specific-dose lower bound is < δ.
- **Dose shortfall (item 13):** any seed with fewer than n_inj edits; a pass stands; a fail reads
  "undetermined (dose not reached: min k_s and mean k over seeds)".

Coding readings (plan section 9.1): a zero-spread degradation (every case equal, the spec's open
point) gives the constant as both bounds, so the gate passes only if that constant is >= delta.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vlsft.analysis.table import LOWER_IS_BETTER, Cell, Table
from vlsft.positive_control import quotas
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval, studentized_interval
from vlsft.stats.resample import bootstrap_draws, cluster_sums

KINDS = ("fp1", "fn", "lat", "fp2")  # fp2 = the generic tier (D-198)
SPECIFIC = ("fp1", "fn", "lat")
TOO_FEW = 10  # item 12: a type with fewer than 10 pooled edits is printed "too few"
PAIR_LABEL = "d147-"


@dataclass(frozen=True)
class Perturbed:
    """The perturbed scores of one comparator (one arm and condition), case x seed."""

    values: np.ndarray  # (n, S) float, NaN where not edited or not scored
    edited: np.ndarray  # (n, S) bool
    kind: np.ndarray  # (n, S) object: fp1 / fn / lat / fp2 / None
    n_inj: int
    N: int
    pools: Mapping[int, Mapping[str, int]] | None = None


def perturbed_from_rows(
    table: Table,
    rows: Iterable[Mapping[str, Any]],
    metric: str,
    *,
    rate: float,
    form: str,
    comparator: Cell,
    assignments: Mapping[int, Sequence[Mapping[str, Any]]],
    summaries: Mapping[int, Mapping[str, Any]] | None = None,
) -> Perturbed:
    """One comparator's perturbed scores, case x seed.

    ``assignments[seed]`` = the rows of that (arm, seed) perturbation run's ``assignment.jsonl``
    (``vlsft.perturb``): it fixes which cells were edited and how. Each edit's ``original`` must
    equal the comparator's own output for that case and seed, which ties the perturbation run to
    the comparator whose original scores are used (review M3,
    ``research/code_reviews/final_analysis_gate_malformed.md``). ``rows`` = the
    ``score.py pairs --what d147`` score rows (label ``d147-<kind>``) of those runs; rows of another
    arm, a row for an edit not in the assignment and an assigned edit with no score row all
    refuse (a missing row is never read as "not edited", review M2). A score row whose metric is
    missing (a GREEN parse failure) stays missing (NaN, D-080)."""
    idx, sidx = table.cases.index(), {s: j for j, s in enumerate(table.seeds)}
    n, S = table.cases.n, len(table.seeds)
    if set(assignments) != set(table.seeds):
        raise StatsError(f"assignments cover seeds {sorted(assignments)}, need {list(table.seeds)}")
    outs = table.outputs(comparator)
    vals = np.full((n, S), np.nan)
    edited = np.zeros((n, S), dtype=bool)
    scored = np.zeros((n, S), dtype=bool)
    kind = np.full((n, S), None, dtype=object)
    for seed, recs in assignments.items():
        j = sidx[int(seed)]
        for rec in recs:
            c = str(rec["uid"])
            if c not in idx:
                raise StatsError(f"assignment for case {c} outside the table")
            i = idx[c]
            if edited[i, j]:
                raise StatsError(f"case {c} seed {seed} edited twice")
            if rec["type"] not in KINDS:
                raise StatsError(f"unknown edit kind {rec['type']!r}")
            if outs[i, j] is None or rec["original"] != outs[i, j]:
                raise StatsError(
                    f"case {c} seed {seed}: the assignment's original output is not the "
                    f"comparator {list(comparator)}'s output"
                )
            edited[i, j], kind[i, j] = True, rec["type"]
    for r in rows:
        if r.get("form") != form or not str(r.get("label", "")).startswith(PAIR_LABEL):
            continue
        if r.get("arm") != comparator[0]:
            raise StatsError(f"perturbed score row of arm {r.get('arm')}, comparator {comparator}")
        c, sd = str(r["case_id"]), int(r["seed"])
        if c not in idx or sd not in sidx:
            raise StatsError(f"perturbed row for case {c} seed {sd} outside the table")
        i, j = idx[c], sidx[sd]
        if not edited[i, j]:
            raise StatsError(f"score row for case {c} seed {sd}, which the assignment didn't edit")
        if str(r["label"])[len(PAIR_LABEL) :] != kind[i, j]:
            raise StatsError(f"case {c} seed {sd}: score label {r['label']} != {kind[i, j]}")
        if scored[i, j]:
            raise StatsError(f"case {c} seed {sd} scored twice")
        scored[i, j] = True
        v = r.get(metric)
        vals[i, j] = np.nan if v is None else float(v)
    missing = edited & ~scored
    if missing.any():
        raise StatsError(f"{int(missing.sum())} assigned edits have no perturbed score row")
    n_inj, _ = quotas(n, rate)
    pools = (
        {
            int(s): dict(summaries[s]["pools"])
            for s in table.seeds
            if s in summaries and "pools" in summaries[s]
        }
        if summaries is not None
        else None
    )
    return Perturbed(vals, edited, kind, n_inj, n, pools=pools)


def degradation(
    original: np.ndarray, perturbed: np.ndarray, edited: np.ndarray, metric: str
) -> np.ndarray:
    """(n, S) per-seed degradation (item 9, D-164). Unedited cells are 0; an edited cell with a
    missing original or perturbed score is NaN."""
    o, p = np.asarray(original, dtype=float), np.asarray(perturbed, dtype=float)
    e = np.asarray(edited, dtype=bool)
    if not (o.shape == p.shape == e.shape):
        raise StatsError("original, perturbed and edited must have one shape")
    d = (p - o) if metric in LOWER_IS_BETTER else (o - p)
    return np.where(e, d, 0.0)


def gate_case_set(contrast_complete: np.ndarray, degr: np.ndarray) -> tuple[np.ndarray, int]:
    """The contrast's complete cases, minus cases with a NaN edited cell (counted)."""
    finite = np.all(np.isfinite(degr), axis=1)
    keep = np.asarray(contrast_complete, dtype=bool) & finite
    return keep, int(np.sum(np.asarray(contrast_complete, dtype=bool) & ~finite))


def _studentized_lower(dbar: np.ndarray, groups: np.ndarray, idx: np.ndarray, level: float):
    sums = cluster_sums(dbar, None, groups)
    if idx.shape[1] != sums.n_clusters:
        raise StatsError(f"index draw has {idx.shape[1]} groups, the table {sums.n_clusters}")
    draws = bootstrap_draws(sums, idx)
    m = float(draws.m_hat[0])
    if draws.degenerate[0]:
        return m, m, m, True, 0
    si = studentized_interval(
        draws.m_hat[0], draws.se_hat[0], draws.rstar[:, 0], draws.sestar[:, 0], level
    )
    return m, si.low, si.high, False, si.n_dropped


def _per_error(d: np.ndarray, kind: np.ndarray, kinds: Iterable[str]):
    """Item 12: pooled per-error shift = sum of d over edited cells with a finite d / their count,
    pair by pair, whatever the gate's case set (GREEN: complete pairs only)."""
    mask = np.isin(kind, list(kinds)) & np.isfinite(d)
    cnt = int(mask.sum())
    return (float(d[mask].sum() / cnt) if cnt else float("nan")), cnt


def _ratio_interval(d, kind, kinds, inv, G, W, level):
    """Percentile group-bootstrap interval of a pooled per-error shift (D-199 item 2)."""
    mask = np.isin(kind, list(kinds)) & np.isfinite(d)
    num = np.bincount(inv, weights=np.where(mask, d, 0.0).sum(axis=1), minlength=G)
    den = np.bincount(inv, weights=mask.sum(axis=1).astype(float), minlength=G)
    if den.sum() == 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (W @ num) / (W @ den)
    return list(percentile_interval(r[np.isfinite(r)], level))


def gate(
    metric: str,
    original: np.ndarray,
    pert: Perturbed,
    contrast_complete: np.ndarray,
    groups: np.ndarray,
    idx: np.ndarray,
    *,
    delta: float,
    level: float,
) -> dict[str, Any]:
    """The gate for one metric at one Holm-step level, plus the item 12 readings."""
    d = degradation(original, pert.values, pert.edited, metric)
    keep, dropped = gate_case_set(contrast_complete, d)
    if keep.sum() == 0:
        raise StatsError(f"{metric}: no case left for the gate")
    dbar = np.where(keep, np.nanmean(np.where(keep[:, None], d, 0.0), axis=1), np.nan)
    mean, lower, upper, degenerate, n_drop_stud = _studentized_lower(dbar, groups, idx, level)
    passed = bool(lower >= delta)

    S = pert.edited.shape[1]
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = int(inv.max()) + 1
    W = np.stack([np.bincount(r, minlength=G) for r in idx]).astype(float)
    edits_s = pert.edited.sum(axis=0)
    generic_s = (pert.kind == "fp2").sum(axis=0)
    k_pooled = 100.0 * edits_s.sum() / (S * pert.N)
    x_pooled = 100.0 * generic_s.sum() / edits_s.sum() if edits_s.sum() else float("nan")
    shortfall = bool(np.any(edits_s < pert.n_inj))

    per_type = {}
    for k in KINDS:
        shift, cnt = _per_error(d, pert.kind, [k])
        per_type[k] = {
            "shift_per_error": shift,
            "n_edits": cnt,
            "too_few": cnt < TOO_FEW,
            "achieved_per_seed": [int(x) for x in (pert.kind == k).sum(axis=0)],
        }
    tiers = {}
    for tier, kinds in (("specific", SPECIFIC), ("generic", ("fp2",))):
        shift, cnt = _per_error(d, pert.kind, kinds)
        tiers[tier] = {
            "shift_per_error": shift,
            "n_edits": cnt,
            "ci95": _ratio_interval(d, pert.kind, kinds, inv, G, W, 0.95),
        }
    n_pairs_missing = int(np.sum(pert.edited & ~np.isfinite(d)))
    spec = _specific_dose(d, pert, groups, idx, level)
    pass_wording = (
        f"positive control: {k_pooled:.1f} injected errors per 100 cases, {x_pooled:.0f}% of them "
        "generic normal-statement flips"
    )
    if passed:
        fail_wording = None
    elif shortfall:
        fail_wording = (
            f"undetermined (dose not reached: min {int(edits_s.min())} of {pert.n_inj}; mean k "
            f"{100.0 * edits_s.mean() / pert.N:.1f} per 100)"
        )
    else:
        fail_wording = "undetermined: insensitive at δ"  # δ's value is filled by the wording step
    all_shift, _ = _per_error(d, pert.kind, KINDS)
    return {
        "metric": metric,
        "level": level,
        "delta": delta,
        "mean_degradation": mean,
        "lower": lower,
        "upper": upper,
        "passed": passed,
        "degenerate": degenerate,
        "n_cases": int(keep.sum()),
        "n_dropped_missing": dropped,
        "n_dropped_studentized": n_drop_stud,
        "edits_per_seed": [int(x) for x in edits_s],
        "generic_per_seed": [int(x) for x in generic_s],
        "x_generic_pct_per_seed": [
            (100.0 * float(g) / float(e)) if e else None
            for g, e in zip(generic_s, edits_s, strict=True)
        ],
        "n_edited_pairs_missing": n_pairs_missing,
        "k_per_seed": [100.0 * float(x) / pert.N for x in edits_s],
        "k_pooled": k_pooled,
        "x_generic_pct": x_pooled,
        "n_inj": pert.n_inj,
        "N": pert.N,
        "dose_shortfall": shortfall,
        "per_type": per_type,
        "per_tier": tiers,
        "calibration": {
            "shift_per_error": all_shift,
            "delta_in_errors_per_100": (100.0 * delta / all_shift) if all_shift > 0 else None,
        },
        "specific_dose": spec,
        "carried_by_generic": bool(passed and not spec["lower"] >= delta),
        "pass_wording": pass_wording if passed else None,
        "fail_wording": fail_wording,
        **({"pools_per_seed": pert.pools} if pert.pools is not None else {}),
    }


def _specific_dose(
    d: np.ndarray,
    pert: Perturbed,
    groups: np.ndarray,
    idx: np.ndarray,
    level: float,
) -> dict[str, Any]:
    """Item 12: (n_inj / N) x the equal-weight mean of the FP1, FN, LAT per-error shifts (types
    with >= 10 pooled edits), with a percentile group bootstrap recomputing the pooled ratios in
    each resample; the achieved-mix-weighted version beside it."""
    g = np.asarray(groups)
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    used, sums, cnts = [], {}, {}
    for k in SPECIFIC:
        mask = (pert.kind == k) & np.isfinite(d)
        sums[k] = np.bincount(inv, weights=np.where(mask, d, 0.0).sum(axis=1), minlength=G)
        cnts[k] = np.bincount(inv, weights=mask.sum(axis=1).astype(float), minlength=G)
        if cnts[k].sum() >= TOO_FEW:
            used.append(k)
    scale = pert.n_inj / pert.N
    if not used:
        return {
            "value": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "types_used": [],
            "too_few": list(SPECIFIC),
            "mix_weighted": float("nan"),
        }
    W = np.stack([np.bincount(r, minlength=G) for r in idx]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = scale * np.mean([(W @ sums[k]) / (W @ cnts[k]) for k in used], axis=0)
    point = scale * float(np.mean([sums[k].sum() / cnts[k].sum() for k in used]))
    lo, hi = percentile_interval(boot[np.isfinite(boot)], level)
    n_dropped_resamples = int(np.sum(~np.isfinite(boot)))
    tot_s = sum(sums[k].sum() for k in used)
    tot_c = sum(cnts[k].sum() for k in used)
    return {
        "value": point,
        "lower": lo,
        "upper": hi,
        "level": level,
        "types_used": used,
        "too_few": [k for k in SPECIFIC if k not in used],
        "mix_weighted": scale * float(tot_s / tot_c),
        "n_dropped_resamples": n_dropped_resamples,
    }


def make_gate_fn(
    originals: Mapping[str, np.ndarray],
    perturbed: Mapping[str, Perturbed],
    completes: Mapping[str, np.ndarray],
    groups: np.ndarray,
    idx: np.ndarray,
    margins: Mapping[str, float],
    *,
    extra_case_mask: Mapping[str, np.ndarray] | None = None,
) -> Callable[[str, float], dict[str, Any]]:
    """A ``gate_fn(metric, level)`` for ``vlsft.analysis.typei.contrast_core``. ``extra_case_mask``
    restricts a metric's case set further (D-242's conditional view, D-245's directions)."""
    cache: dict[tuple[str, float], dict[str, Any]] = {}

    def fn(metric: str, level: float) -> dict[str, Any]:
        key = (metric, round(level, 12))
        if key not in cache:
            comp = np.asarray(completes[metric], dtype=bool)
            if extra_case_mask and metric in extra_case_mask:
                comp = comp & np.asarray(extra_case_mask[metric], dtype=bool)
            cache[key] = gate(
                metric,
                originals[metric],
                perturbed[metric],
                comp,
                groups,
                idx,
                delta=margins[metric],
                level=level,
            )
        return cache[key]

    return fn


def restrict(pert: Perturbed, mask: np.ndarray, *, rate: float) -> Perturbed:
    """The pooled perturbation run restricted to a subset of cases (D-245: one perturbation run,
    restricted to each direction): edits outside the subset are dropped, N is the subset's size
    and n_inj = ceil(rate x N) for the per-direction "dose not reached" (§10)."""
    m = np.asarray(mask, dtype=bool)
    keep = m[:, None]
    n = int(m.sum())
    n_inj, _ = quotas(n, rate)
    return Perturbed(
        values=np.where(keep, pert.values, np.nan),
        edited=pert.edited & keep,
        kind=np.where(keep, pert.kind, None),
        n_inj=n_inj,
        N=n,
        pools=pert.pools,
    )


def make_masked_gate_fn(
    originals: Mapping[str, np.ndarray],
    perturbed: Mapping[str, Perturbed],
    groups: np.ndarray,
    idx: np.ndarray,
    margins: Mapping[str, float],
    *,
    rate: float,
) -> Callable[[str, float, np.ndarray, np.ndarray | None], dict[str, Any]]:
    """``gate_fn(metric, level, case_mask, subset_mask)`` for the mismatched family (D-245, D-280).

    When ``subset_mask`` is provided (a direction or a D-280 conditional subset), the pooled
    perturbation run is restricted to ``subset_mask`` so ``N``, ``n_inj``, and dose shortfall apply
    per subset."""

    def fn(metric: str, level: float, case_mask: np.ndarray, subset_mask: np.ndarray | None):
        pert = perturbed[metric]
        if subset_mask is not None:
            pert = restrict(pert, subset_mask, rate=rate)
        return gate(
            metric,
            originals[metric],
            pert,
            case_mask,
            groups,
            idx,
            delta=margins[metric],
            level=level,
        )

    return fn
