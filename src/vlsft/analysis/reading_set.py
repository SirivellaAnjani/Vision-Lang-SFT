"""The error-analysis reading set (TA Step 4): D-165 (``research/reading_set_choice.md`` §5, R1-R7;
plan section 15) and D-243's coder-2 order.

- **Scope (R1):** type (i) (A1 with vs without its image) and D-039 pass 1 are hand-read.
- **Changed (R2):** per case and seed, the two outputs differ after D-104 Level 0; k_i = changed
  seeds; k_i = 0 cases are counted (G0), never read.
- **Strata (R3), disjoint, in precedence order:** L (the reference or any of the case's 10 outputs
  names a side, and k_i >= 1; every flagged pair read + one random unflagged changed pair) -> CG
  (D-127 consensus helped/hurt on GREEN's count) -> CR (consensus on RadGraph partial, not GREEN)
  -> X (consensus on ROUGE-L only) -> O (every other case with k_i >= 1).
- **Sizes (R4):** cost(L) = pair minutes x (flagged + unflagged recall pairs); B' = max(B - cost(L),
  floor); n_h = min(N_h, floor(share_h B' / minutes_h)); a stratum read in full passes its unspent
  budget on in order CG -> CR -> X -> O; within CG and CR the sample is stratified by consensus
  direction (helped / hurt / conflicting across GREEN and RadGraph) with proportional allocation.
- **Seed rule (R2):** one changed seed drawn uniformly; in CG and CR a seeded 25% of read cases get
  a second changed seed without replacement.
- **Weights (R6):** case weight N_cell / n_cell (L: 1); pair weight 1/π_pair with π = 1 (flagged
  L), 1/u_i (the unflagged L read), (n/N)(1/k_i) (X, O), (n/N)(1.25/k_i) (CG, CR).
- **Estimator (R2):** a_iE = (k_i/5) 1[E] for one read, (k_i/5) x the mean of two reads, and for L
  (1/5)[Σ_flagged 1[E] + u_i 1[E in the unflagged read]]; totals Σ w_i â_iE with within-stratum
  case-resampling intervals (R6).
- **Mismatched pass (R5):** m_i = seeds where the donor output differs from the real-image output;
  m_i = 0 counted; side pairs take-all first (donor reference names a side and the side sets
  differ in >= 1 seed), removed from the bins; m_i >= 3 -> n = min(N, high), m_i = 1-2 ->
  n = min(N, low), stratified by donor direction, one random changed seed per case.
- **Coder 2 (D-243):** every type (i) read case is double-coded; order = L first in its own seeded
  order, then the non-L read cases interleaved by key (r - U_h) / n_h (r = rank in the stratum's
  seeded order, U_h one seeded uniform per stratum).

The judgement values (B, floor, shares, minutes, 25%, the R5 bins) come from
``analysis.final.reading_set`` (candidate, frozen at F4) and are passed in; nothing is hard-coded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vlsft.analysis import labels as L
from vlsft.analysis import sides
from vlsft.stats.errors import StatsError

STRATA = ("L", "CG", "CR", "X", "O")
SAMPLED = ("CG", "CR", "X", "O")
S_SEEDS = 5  # the estimator's 1/5 (R2): five main seeds


@dataclass(frozen=True)
class Values:
    budget_min: float
    floor_min: float
    shares: Mapping[str, float]
    minutes_per_case: Mapping[str, float]
    pair_minutes: float
    replication: float
    mismatch_bins: Mapping[str, int]

    @classmethod
    def from_config(cls, v: Mapping[str, Any]) -> Values:
        return cls(
            budget_min=float(v["budget_min"]),
            floor_min=float(v["floor_min"]),
            shares={k: float(x) for k, x in v["shares"].items()},
            minutes_per_case={k: float(x) for k, x in v["minutes_per_case"].items()},
            pair_minutes=float(v["pair_minutes"]),
            replication=float(v["replication"]),
            mismatch_bins={k: int(x) for k, x in v["mismatch_bins"].items()},
        )


def changed_matrix(same_text: np.ndarray) -> np.ndarray:
    """(n, S) bool: Level-0 changed; a missing pair is not changed (it can't be read)."""
    return np.asarray(same_text, dtype=float) == 0.0


def assign_strata(
    ids: Sequence[str],
    changed: np.ndarray,
    cons: Mapping[str, np.ndarray],
    side_named: np.ndarray,
) -> np.ndarray:
    """(n,) stratum per case (R3): L, CG, CR, X, O, or G0 (k_i = 0)."""
    k = changed.sum(axis=1)
    moved = {m: np.isin(cons[m], (L.HELPED, L.HURT)) for m in cons}
    out = np.empty(len(ids), dtype=object)
    for i in range(len(ids)):
        if k[i] == 0:
            out[i] = "G0"
        elif side_named[i]:
            out[i] = "L"
        elif moved["green_sig_count"][i]:
            out[i] = "CG"
        elif moved["radgraph_partial"][i]:
            out[i] = "CR"
        elif moved["rougeL_f1"][i]:
            out[i] = "X"
        else:
            out[i] = "O"
    return out


def direction_cell(stratum: str, i: int, cons: Mapping[str, np.ndarray]) -> str:
    """R4: within CG / CR, the consensus direction; "conflicting" when GREEN and RadGraph move in
    opposite directions (CG only; in CR GREEN has no consensus label)."""
    if stratum == "CG":
        g, r = cons["green_sig_count"][i], cons["radgraph_partial"][i]
        if r in (L.HELPED, L.HURT) and r != g:
            return "conflicting"
        return str(g)
    if stratum == "CR":
        return str(cons["radgraph_partial"][i])
    return "all"


def sizes(N: Mapping[str, int], cost_l: float, v: Values) -> dict[str, Any]:
    """R4: B' and n_h with the in-order rollover from strata read in full."""
    b_prime = max(v.budget_min - cost_l, v.floor_min)
    n, carry = {}, 0.0
    for h in SAMPLED:
        avail = v.shares[h] * b_prime + carry
        cap = int(np.floor(avail / v.minutes_per_case[h] + 1e-9))
        if N[h] <= cap:
            n[h] = N[h]
            carry = avail - N[h] * v.minutes_per_case[h]
        else:
            n[h], carry = cap, 0.0
    total = cost_l + sum(n[h] * v.minutes_per_case[h] for h in SAMPLED)
    return {
        "B_prime": b_prime,
        "n": n,
        "floor_fired": v.budget_min - cost_l < v.floor_min,
        "coder1_minutes": total,
        "overrun": total > v.budget_min,
    }


def _proportional(counts: Mapping[str, int], n: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of n over cells (R4)."""
    tot = sum(counts.values())
    if tot == 0 or n == 0:
        return dict.fromkeys(counts, 0)
    raw = {c: n * k / tot for c, k in counts.items()}
    base = {c: int(np.floor(x)) for c, x in raw.items()}
    rest = n - sum(base.values())
    for c in sorted(raw, key=lambda c: (-(raw[c] - base[c]), c))[:rest]:
        base[c] += 1
    return base


def draw(
    ids: Sequence[str],
    strata: np.ndarray,
    changed: np.ndarray,
    flagged: np.ndarray,
    cons: Mapping[str, np.ndarray],
    v: Values,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """The reading set: read pairs with π and weights, strata sizes, cost. ``flagged`` (n, S) =
    the side flagger on the with- vs without-image outputs (only used in L)."""
    n_case = len(ids)
    k = changed.sum(axis=1)
    pairs: list[dict[str, Any]] = []
    # L: census
    cost_l_pairs = 0
    for i in np.nonzero(strata == "L")[0]:
        fl = [j for j in range(changed.shape[1]) if changed[i, j] and flagged[i, j]]
        unfl = [j for j in range(changed.shape[1]) if changed[i, j] and not flagged[i, j]]
        for j in fl:
            pairs.append(
                {
                    "case": ids[i],
                    "seed_col": j,
                    "stratum": "L",
                    "cell": "flagged",
                    "pi": 1.0,
                    "case_weight": 1.0,
                    "k": int(k[i]),
                    "u": len(unfl),
                }
            )
        if unfl:
            j = int(rng.choice(unfl))
            pairs.append(
                {
                    "case": ids[i],
                    "seed_col": j,
                    "stratum": "L",
                    "cell": "unflagged",
                    "pi": 1.0 / len(unfl),
                    "case_weight": 1.0,
                    "k": int(k[i]),
                    "u": len(unfl),
                }
            )
        cost_l_pairs += len(fl) + (1 if unfl else 0)
    cost_l = v.pair_minutes * cost_l_pairs
    N = {h: int(np.sum(strata == h)) for h in SAMPLED}
    sz = sizes(N, cost_l, v)
    cells_out: dict[str, Any] = {}
    for h in SAMPLED:
        members = [i for i in range(n_case) if strata[i] == h]
        by_cell: dict[str, list[int]] = {}
        for i in members:
            by_cell.setdefault(direction_cell(h, i, cons), []).append(i)
        alloc = _proportional({c: len(x) for c, x in by_cell.items()}, sz["n"][h])
        rep = h in ("CG", "CR")
        for c in sorted(by_cell):
            pool, nc = by_cell[c], alloc[c]
            cells_out[f"{h}/{c}"] = {"N": len(pool), "n": nc}
            if nc == 0:
                continue
            chosen = sorted(int(x) for x in rng.choice(pool, size=nc, replace=False))
            n_rep = round(v.replication * nc) if rep else 0
            rep_set = (
                {int(x) for x in rng.choice(chosen, size=n_rep, replace=False)} if n_rep else set()
            )
            for i in chosen:
                ch = [j for j in range(changed.shape[1]) if changed[i, j]]
                cw = len(pool) / nc
                factor = (1.0 + v.replication) if rep else 1.0
                pi = (nc / len(pool)) * factor / len(ch)
                two = i in rep_set and len(ch) >= 2
                picked = [int(x) for x in rng.choice(ch, size=2 if two else 1, replace=False)]
                for r_ix, j in enumerate(picked):
                    pairs.append(
                        {
                            "case": ids[i],
                            "seed_col": j,
                            "stratum": h,
                            "cell": c,
                            "pi": pi,
                            "case_weight": cw,
                            "k": int(k[i]),
                            "replicate": r_ix == 1,
                            "two_reads": two,
                        }
                    )
    return {
        "pairs": pairs,
        "N": N | {"L": int(np.sum(strata == "L")), "G0": int(np.sum(strata == "G0"))},
        "cells": cells_out,
        "cost_L_minutes": cost_l,
        "sizes": sz,
        "mean_k": float(k[k > 0].mean()) if np.any(k > 0) else 0.0,
    }


def case_estimate(stratum: str, k: int, reads: Sequence[tuple[str, bool]], u: int = 0) -> float:
    """R2: the unbiased seed-averaged share a_iE from this case's read pairs, given as (cell, E)
    with cell "flagged" / "unflagged" in L, anything in the sampled strata."""
    if stratum == "L":
        fl = sum(1.0 for c, e in reads if c == "flagged" and e)
        un = [e for c, e in reads if c == "unflagged"]
        return (fl + (u * float(un[0]) if un else 0.0)) / S_SEEDS
    if not reads:
        raise StatsError("a read case needs at least one read")
    return (k / S_SEEDS) * float(np.mean([float(e) for _, e in reads]))


def weighted_total(
    estimates: Mapping[str, float],
    weights: Mapping[str, float],
    strata_of: Mapping[str, str],
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """R6: Σ w_i â_iE with a 95% interval from resampling cases within strata."""
    cases = sorted(estimates)
    tot = float(sum(weights[c] * estimates[c] for c in cases))
    by: dict[str, list[str]] = {}
    for c in cases:
        by.setdefault(strata_of[c], []).append(c)
    boots = np.zeros(n_boot)
    for _h, cs in sorted(by.items()):
        vals = np.array([weights[c] * estimates[c] for c in cs])
        draws = rng.integers(0, len(cs), (n_boot, len(cs)))
        boots += vals[draws].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"total": tot, "ci95": [float(lo), float(hi)], "n_cases": len(cases)}


def mismatched_pass(
    ids: Sequence[str],
    real_out: np.ndarray,
    donor_out: np.ndarray,
    donor_ref_names_side: np.ndarray,
    directions: Sequence[str],
    v: Values,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """R5 for D-039 pass 1."""
    same = L.identical(real_out, donor_out)
    ch = same == 0.0
    m = ch.sum(axis=1)
    side_pairs, in_side = [], set()
    for i in range(len(ids)):
        if not donor_ref_names_side[i]:
            continue
        diff = [
            j
            for j in range(ch.shape[1])
            if ch[i, j] and sides.flagged(real_out[i, j], donor_out[i, j])
        ]
        if diff:
            in_side.add(i)
            side_pairs += [
                {"case": ids[i], "seed_col": j, "bin": "side_take_all", "pi": 1.0} for j in diff
            ]
    pairs = list(side_pairs)
    bins = {
        "high": [i for i in range(len(ids)) if m[i] >= 3 and i not in in_side],
        "low": [i for i in range(len(ids)) if 1 <= m[i] <= 2 and i not in in_side],
    }
    summary = {"m0_identical_all_seeds": int(np.sum(m == 0)), "side_take_all_cases": len(in_side)}
    for b, pool in bins.items():
        n_b = min(len(pool), v.mismatch_bins[b])
        by_dir: dict[str, list[int]] = {}
        for i in pool:
            by_dir.setdefault(directions[i], []).append(i)
        alloc = _proportional({d: len(x) for d, x in by_dir.items()}, n_b)
        summary[b] = {"N": len(pool), "n": n_b, "by_direction": alloc}
        for d in sorted(by_dir):
            if alloc[d] == 0:
                continue
            for i in sorted(int(x) for x in rng.choice(by_dir[d], size=alloc[d], replace=False)):
                chs = [j for j in range(ch.shape[1]) if ch[i, j]]
                j = int(rng.choice(chs))
                pairs.append(
                    {
                        "case": ids[i],
                        "seed_col": j,
                        "bin": b,
                        "direction": d,
                        "pi": (alloc[d] / len(by_dir[d])) / len(chs),
                    }
                )
    return {"pairs": pairs, "summary": summary}


def coder2_order(read_cases: Mapping[str, str], rng: np.random.Generator) -> list[str]:
    """D-243: L first in its own seeded order; then the non-L read cases interleaved by
    (r - U_h)/n_h, r = 1..n_h the rank in the stratum's seeded order, U_h ~ U(0, 1) per stratum."""
    lcases = sorted(c for c, h in read_cases.items() if h == "L")
    order = [lcases[i] for i in rng.permutation(len(lcases))] if lcases else []
    keyed = []
    for h in SAMPLED:
        cs = sorted(c for c, s in read_cases.items() if s == h)
        if not cs:
            continue
        perm = [cs[i] for i in rng.permutation(len(cs))]
        u = float(rng.random())
        keyed += [((r - u) / len(cs), h, c) for r, c in enumerate(perm, start=1)]
    order += [c for _, _, c in sorted(keyed)]
    return order
