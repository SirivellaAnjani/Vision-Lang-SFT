"""Cross-metric sign agreement on the image's effect (plan section 7.5a; D-184, D-244): a main
descriptive analysis on type (i), no hypothesis test, outside every Holm and BH family.

- **Population:** type (i) cases where >= 2 primaries have a D-127 consensus label of helped or
  hurt ("moved"). Mixed and missing count as not moved; a GREEN parse failure casts no vote (its
  Delta is missing, ``labels.per_seed_labels``). Orientation as D-127 (helped = better with the
  image; GREEN's Delta per D-077).
- **Headline, per metric pair:** on cases where both metrics moved, the sign agreement and the
  opposite-sign rate, each beside its chance value (p_a p_b + (1 - p_a)(1 - p_b) for agreement,
  its complement for the opposite-sign rate; p = the metric's helped share on those cases), as
  x of n, with D-037 cluster-bootstrap 95% intervals on the shared type (i) indices. No p-values.
- **Single number:** the share of population cases with no opposite-sign pair, as x of n and as a
  share of changed cases (text changed in >= 1 seed), split into 2-metric and 3-metric cases with
  the count per pair, beside its chance value (per case, the probability of no opposite-sign pair
  if signs were independent, Π p_m + Π (1 - p_m) over the case's moved metrics with p_m = the
  metric's helped share among population cases where it moved, averaged over population cases).
- **Supporting:** the "one moves, the other doesn't" row per pair; a per-seed row (per-pair rates on
  each seed's own output pair, D-127 item 1 labels, on the same population cases; the mean over
  seeds with a non-zero denominator, with that number shown); pairwise 3 x 3 tables of the
  consensus labels on all changed cases with specific agreement and κ, and a low-κ note; Spearman
  of the seed-averaged Delta on changed cases; counts of 1-2-seed cases, mixed / missing per metric
  and GREEN parse failures per condition.
- **Sensitivities (D-127 item 6):** >= 4/5, ">= 3 and no opposite seed", the ε grid.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft.analysis import labels as L
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.resample import bootstrap_draws, cluster_sums

NAME = "cross-metric sign agreement"
CATS = (L.HELPED, L.HURT, L.NO_CHANGE)
LOW_KAPPA_NOTE = (
    "κ is low although raw agreement is high: the low-κ paradox of skewed marginals "
    "(Feinstein & Cicchetti 1990); read raw and specific agreement beside it"
)


def _moved(c: np.ndarray) -> np.ndarray:
    return (c == L.HELPED) | (c == L.HURT)


def _ratio_ci(num: np.ndarray, den: np.ndarray, groups: np.ndarray, idx: np.ndarray):
    sums = cluster_sums(np.where(den > 0, num, np.nan), np.where(den > 0, den, np.nan), groups)
    if sums.N.sum() == 0:
        return None
    dr = bootstrap_draws(sums, idx)
    r = dr.rstar[:, 0]
    return list(percentile_interval(r[np.isfinite(r)], 0.95))


def pair_rates(
    cons: Mapping[str, np.ndarray],
    groups: np.ndarray,
    idx: np.ndarray | None,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per pair, on cases (within ``mask``) where both metrics moved."""
    metrics = list(cons)
    n_cases = len(next(iter(cons.values())))
    keep = np.ones(n_cases, bool) if mask is None else np.asarray(mask, bool)
    out = {}
    for a, b in itertools.combinations(metrics, 2):
        both = keep & _moved(cons[a]) & _moved(cons[b])
        n = int(both.sum())
        agree = both & (cons[a] == cons[b])
        x = int(agree.sum())
        if n == 0:
            out[f"{a}|{b}"] = {"n": 0, "agree": 0, "agreement": None, "opposite": None}
            continue
        pa = float(np.mean(cons[a][both] == L.HELPED))
        pb = float(np.mean(cons[b][both] == L.HELPED))
        chance = pa * pb + (1 - pa) * (1 - pb)
        row = {
            "n": n,
            "agree": x,
            "opposite_n": n - x,
            "agreement": x / n,
            "opposite": (n - x) / n,
            "chance_agreement": chance,
            "chance_opposite": 1 - chance,
            "p_helped": {a: pa, b: pb},
        }
        if idx is not None:
            ci = _ratio_ci(agree.astype(float), both.astype(float), groups, idx)
            row["agreement_ci95"] = ci
            row["opposite_ci95"] = None if ci is None else [1 - ci[1], 1 - ci[0]]
        out[f"{a}|{b}"] = row
    return out


def single_number(cons: Mapping[str, np.ndarray], changed: np.ndarray) -> dict[str, Any]:
    metrics = list(cons)
    moved = np.stack([_moved(cons[m]) for m in metrics], axis=1)
    pop = moved.sum(axis=1) >= 2
    helped = np.stack([cons[m] == L.HELPED for m in metrics], axis=1)
    hurt = np.stack([cons[m] == L.HURT for m in metrics], axis=1)
    no_opp = pop & ~(np.any(helped & moved, axis=1) & np.any(hurt & moved, axis=1))
    p_m = np.array(
        [
            float(np.mean(helped[pop & moved[:, k], k])) if (pop & moved[:, k]).any() else np.nan
            for k in range(len(metrics))
        ]
    )
    chance = []
    for i in np.nonzero(pop)[0]:
        ps = p_m[moved[i]]
        chance.append(float(np.prod(ps) + np.prod(1 - ps)))
    n_pop = int(pop.sum())
    split = {}
    for size in (2, 3):
        sel = pop & (moved.sum(axis=1) == size)
        split[f"{size}_metric"] = {"n": int(sel.sum()), "no_opposite": int((sel & no_opp).sum())}
    per_pair = {}
    for (ia, a), (ib, b) in itertools.combinations(enumerate(metrics), 2):
        sel = pop & moved[:, ia] & moved[:, ib]
        per_pair[f"{a}|{b}"] = int(sel.sum())
    n_changed = int(np.sum(changed))
    return {
        "n_population": n_pop,
        "no_opposite": int(no_opp.sum()),
        "share_of_population": (no_opp.sum() / n_pop) if n_pop else None,
        "n_changed": n_changed,
        "share_of_changed": (no_opp.sum() / n_changed) if n_changed else None,
        "chance": float(np.mean(chance)) if chance else None,
        "split": split,
        "cases_per_pair": per_pair,
        "p_helped": {
            m: (None if np.isnan(p) else float(p)) for m, p in zip(metrics, p_m, strict=True)
        },
    }


def kappa_table(ca: np.ndarray, cb: np.ndarray) -> dict[str, Any]:
    """3 x 3 table of consensus labels (helped / hurt / no change), specific agreement, κ."""
    sel = np.isin(ca, CATS) & np.isin(cb, CATS)
    t = np.array([[int(np.sum(sel & (ca == r) & (cb == c))) for c in CATS] for r in CATS])
    n = int(t.sum())
    if n == 0:
        return {"table": t.tolist(), "n": 0, "kappa": None}
    po = np.trace(t) / n
    pe = float((t.sum(axis=1) @ t.sum(axis=0)) / n**2)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    specific = {}
    for k, cat in enumerate(CATS):
        den = t[k].sum() + t[:, k].sum()
        specific[cat] = (2 * t[k, k] / den) if den else None
    note = LOW_KAPPA_NOTE if (kappa is not None and po >= 0.8 and kappa < 0.4) else None
    return {
        "categories": list(CATS),
        "table": t.tolist(),
        "n": n,
        "raw_agreement": po,
        "kappa": kappa,
        "specific_agreement": specific,
        "low_kappa_note": note,
    }


def agreement(
    deltas: Mapping[str, np.ndarray],
    same_text: np.ndarray,
    epsilon: Mapping[str, float],
    groups: np.ndarray,
    idx: np.ndarray,
    *,
    green_parse_failures: Mapping[str, int] | None = None,
    eps_grid: Sequence[float] = (0.0, 1.0, 2.0),
) -> dict[str, Any]:
    """The whole §7.5a. ``deltas`` = type (i) oriented (n, S) Delta per primary; ``epsilon`` per
    primary (F5); ``eps_grid`` = multiples of ε for the `08` grid (0, ε, 2ε)."""
    metrics = list(deltas)
    same = np.asarray(same_text, dtype=float)
    changed = np.any(same == 0.0, axis=1)

    def labels(k: int = 3, no_opp: bool = False, mult: float = 1.0):
        per = {m: L.per_seed_labels(deltas[m], same, mult * epsilon[m]) for m in metrics}
        cons = {m: L.consensus(per[m], k, no_opposite=no_opp) for m in metrics}
        return per, cons

    per, cons = labels()
    moved = np.stack([_moved(cons[m]) for m in metrics], axis=1)
    pop = moved.sum(axis=1) >= 2
    headline = pair_rates(cons, groups, idx, pop)
    single = single_number(cons, changed)

    # supporting rows
    one_moves = {}
    for a, b in itertools.combinations(metrics, 2):
        ma, mb = _moved(cons[a]), _moved(cons[b])
        one_moves[f"{a}|{b}"] = {
            f"{a}_only": int((ma & ~mb).sum()),
            f"{b}_only": int((mb & ~ma).sum()),
        }
    per_seed = {}
    S = same.shape[1]
    for a, b in itertools.combinations(metrics, 2):
        rates = []
        for s in range(S):
            la, lb = per[a][:, s], per[b][:, s]
            both = pop & np.isin(la, (L.HELPED, L.HURT)) & np.isin(lb, (L.HELPED, L.HURT))
            if both.sum():
                rates.append(float(np.mean(la[both] == lb[both])))
        per_seed[f"{a}|{b}"] = {
            "mean_agreement": float(np.mean(rates)) if rates else None,
            "n_seeds_used": len(rates),
        }
    kappas = {
        f"{a}|{b}": kappa_table(cons[a][changed], cons[b][changed])
        for a, b in itertools.combinations(metrics, 2)
    }
    spearman = {}
    for a, b in itertools.combinations(metrics, 2):
        da = np.nanmean(np.where(np.isfinite(deltas[a]), deltas[a], np.nan), axis=1)
        db = np.nanmean(np.where(np.isfinite(deltas[b]), deltas[b], np.nan), axis=1)
        ok = (
            changed
            & np.all(np.isfinite(deltas[a]), axis=1)
            & np.all(np.isfinite(deltas[b]), axis=1)
        )
        if ok.sum() >= 3:
            rho = sps.spearmanr(da[ok], db[ok]).statistic
            spearman[f"{a}|{b}"] = {"rho": float(rho), "n": int(ok.sum())}
        else:
            spearman[f"{a}|{b}"] = {"rho": None, "n": int(ok.sum())}
    n_changed_seeds = np.sum(same == 0.0, axis=1)
    counts = {
        "cases_changed_in_1_or_2_seeds": int(
            np.sum((n_changed_seeds >= 1) & (n_changed_seeds <= 2))
        ),
        "mixed": {m: int(np.sum(cons[m] == L.MIXED)) for m in metrics},
        "missing": {m: int(np.sum(cons[m] == L.MISSING)) for m in metrics},
        "green_parse_failures": dict(green_parse_failures or {}),
    }
    sens = {}
    for name, kw in (("k4", {"k": 4}), ("no_opposite", {"no_opp": True})):
        _, c2 = labels(**kw)
        m2 = np.stack([_moved(c2[m]) for m in metrics], axis=1).sum(axis=1) >= 2
        sens[name] = {
            "pairs": pair_rates(c2, groups, None, m2),
            "single": single_number(c2, changed),
        }
    for mult in eps_grid:
        _, c3 = labels(mult=mult)
        m3 = np.stack([_moved(c3[m]) for m in metrics], axis=1).sum(axis=1) >= 2
        sens[f"eps_x{mult:g}"] = {
            "pairs": pair_rates(c3, groups, None, m3),
            "single": single_number(c3, changed),
        }
    return {
        "name": NAME,
        "status": "main descriptive analysis; no hypothesis test; outside every Holm and BH "
        "family (D-244)",
        "population_n": int(pop.sum()),
        "headline": headline,
        "single_number": single,
        "one_moves_other_does_not": one_moves,
        "per_seed": per_seed,
        "kappa_tables_changed_cases": kappas,
        "spearman_changed_cases": spearman,
        "counts": counts,
        "sensitivities": sens,
    }
