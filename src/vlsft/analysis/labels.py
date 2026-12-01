"""Helped / hurt / no change (D-127, with D-104's Level 0 and D-073's epsilon; plan section 7.5).

- **Changed (D-104 item 2, Level 0):** two outputs are unchanged when their whitespace-normalised
  strings are equal (``vlsft.data.text.model_input_text`` = M5's ``normalize_ws``).
- **Per seed (D-127 item 1):** identical text -> no change; else |Delta| <= epsilon -> no change;
  else helped (Delta > 0) or hurt (Delta < 0). Delta is oriented so positive = the image helped
  (``vlsft.analysis.table.oriented_delta``). A seed whose Delta is missing (a GREEN parse failure,
  D-080) or whose output is missing casts no vote (D-127 item 2).
- **Per case (D-127 item 2, D-130):** a label needs ``k`` (3) actual votes for it; otherwise
  "mixed". A case with fewer than 3 actual votes (absolute, D-130) can't reach a label and is
  counted "missing" (coding reading, `planning/coding_plan_of_action.md` §9.1 row "final analysis:
  D-127 consensus with < 3 votes"; `research/stats_5seeds_C_helped_hurt.md` l.29).
- **Sensitivities (D-127 item 6):** k = 4; "k = 3 and no opposite seed"; the epsilon grid.
- **Test (D-127 item 4):** a cluster sign-flip on each D-037 group's net (helped - hurt), secondary,
  outside Holm. **Binary outcomes (item 5):** a per-condition >= 3/5 consensus, then a mid-p
  McNemar.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft.data.text import model_input_text
from vlsft.stats.errors import StatsError
from vlsft.stats.permutation import group_sign_flip

HELPED, HURT, NO_CHANGE, MIXED, MISSING = "helped", "hurt", "no_change", "mixed", "missing"
CONSENSUS_LABELS = (HELPED, HURT, NO_CHANGE, MIXED, MISSING)
MIN_VOTES = 3  # D-127 item 2 / D-130: a label needs 3 actual votes


def normalize_ws(text: str) -> str:
    """D-104 Level 0 normalisation (whitespace only)."""
    return model_input_text(text)


def identical(out_a: np.ndarray, out_b: np.ndarray) -> np.ndarray:
    """(n, S) float: 1.0 identical after Level 0, 0.0 changed, NaN where an output is missing."""
    a, b = np.asarray(out_a, dtype=object), np.asarray(out_b, dtype=object)
    if a.shape != b.shape:
        raise StatsError(f"output arrays differ in shape: {a.shape} vs {b.shape}")
    out = np.full(a.shape, np.nan)
    for ij in np.ndindex(a.shape):
        x, y = a[ij], b[ij]
        if x is not None and y is not None:
            out[ij] = float(normalize_ws(x) == normalize_ws(y))
    return out


def per_seed_labels(delta: np.ndarray, same_text: np.ndarray, eps: float) -> np.ndarray:
    """(n, S) object array of helped / hurt / no_change, None = no vote (D-127 item 1)."""
    d = np.asarray(delta, dtype=float)
    same = np.asarray(same_text, dtype=float)
    if d.shape != same.shape:
        raise StatsError(f"delta {d.shape} and same_text {same.shape} differ in shape")
    if not eps >= 0:
        raise StatsError(f"epsilon must be >= 0, got {eps}")
    out = np.full(d.shape, None, dtype=object)
    for ij in np.ndindex(d.shape):
        if not np.isfinite(d[ij]) or not np.isfinite(same[ij]):
            continue  # a missing score or output casts no vote
        if same[ij] == 1.0 or abs(d[ij]) <= eps:
            out[ij] = NO_CHANGE
        else:
            out[ij] = HELPED if d[ij] > 0 else HURT
    return out


def consensus(labels: np.ndarray, k: int = 3, *, no_opposite: bool = False) -> np.ndarray:
    """(n,) consensus label per case (D-127 item 2; sensitivities of item 6 via k, no_opposite)."""
    lab = np.asarray(labels, dtype=object)
    out = np.empty(lab.shape[0], dtype=object)
    for i, row in enumerate(lab):
        votes = [x for x in row if x is not None]
        if len(votes) < MIN_VOTES:  # D-130: absolute 3-vote counts, whatever the sensitivity k
            out[i] = MISSING
            continue
        counts = {x: votes.count(x) for x in (HELPED, HURT, NO_CHANGE)}
        win = [x for x, c in counts.items() if c >= k]
        if len(win) != 1:
            out[i] = MIXED
            continue
        w = win[0]
        if no_opposite and w in (HELPED, HURT):
            opposite = HURT if w == HELPED else HELPED
            if counts[opposite] > 0:
                out[i] = MIXED
                continue
        out[i] = w
    return out


def table_counts(cons: np.ndarray, same_text: np.ndarray) -> dict[str, int]:
    """The TA's table (D-127 item 3): the five columns plus identical-in-all and changed-in-any.

    "Identical text in all 5 seeds" counts cases whose every seed has both outputs and all are
    identical; "changed in >= 1 seed" counts cases with any changed seed."""
    same = np.asarray(same_text, dtype=float)
    out = {lab: int(np.sum(cons == lab)) for lab in CONSENSUS_LABELS}
    out["identical_all_seeds"] = int(np.sum(np.all(same == 1.0, axis=1)))
    out["changed_any_seed"] = int(np.sum(np.any(same == 0.0, axis=1)))
    out["n_cases"] = int(cons.shape[0])
    return out


def helped_hurt_test(
    cons: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    *,
    n_resamples: int,
    batch: int,
) -> dict[str, Any]:
    """D-127 item 4: two-sided cluster sign-flip on each D-037 group's net (helped - hurt)."""
    c = np.asarray(cons, dtype=object)
    g = np.asarray(groups)
    if c.shape != g.shape:
        raise StatsError("one consensus label per case is needed")
    net_case = np.where(c == HELPED, 1.0, np.where(c == HURT, -1.0, 0.0))
    _, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=net_case)
    helped, hurt = int(np.sum(c == HELPED)), int(np.sum(c == HURT))
    if not np.any(sums != 0):
        return {"helped": helped, "hurt": hurt, "net": 0, "p": 1.0, "mc_se": 0.0, "exact": True}
    res = group_sign_flip(sums, c.size, n_resamples, rng, batch=batch)
    return {
        "helped": helped,
        "hurt": hurt,
        "net": helped - hurt,
        "p": res.p,
        "mc_se": res.mc_se,
        "exact": res.exact,
        "label": "secondary; outside the Holm family (D-127 item 4)",
    }


def mcnemar_midp(b: int, c: int) -> float:
    """Two-sided mid-p McNemar on the discordant counts b and c (D-127 item 5)."""
    if b < 0 or c < 0:
        raise StatsError("discordant counts must be >= 0")
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p = 2.0 * (sps.binom.cdf(m, n, 0.5) - 0.5 * sps.binom.pmf(m, n, 0.5))
    return float(min(1.0, p))


def binary_consensus(flags: np.ndarray, k: int = 3) -> np.ndarray:
    """(n,) per-case >= k-of-S consensus of a binary per-seed outcome: True / False / None.

    Missing seeds (NaN) cast no vote; neither value reaching k gives None."""
    f = np.asarray(flags, dtype=float)
    out = np.full(f.shape[0], None, dtype=object)
    for i, row in enumerate(f):
        ok = row[np.isfinite(row)]
        if np.sum(ok == 1.0) >= k:
            out[i] = True
        elif np.sum(ok == 0.0) >= k:
            out[i] = False
    return out


def mcnemar_from_consensus(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Mid-p McNemar on two conditions' per-case consensus outcomes; cases with a None in either
    condition are left out and counted."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    keep = np.array([x is not None and y is not None for x, y in zip(a, b, strict=True)])
    aa, bb = a[keep].astype(bool), b[keep].astype(bool)
    n10, n01 = int(np.sum(aa & ~bb)), int(np.sum(~aa & bb))
    return {
        "a_only": n10,
        "b_only": n01,
        "n": int(keep.sum()),
        "left_out": int((~keep).sum()),
        "p_midp": mcnemar_midp(n10, n01),
    }


def labels_for(
    delta: np.ndarray, same_text: np.ndarray, eps: float, k: int = 3
) -> Mapping[str, np.ndarray]:
    """Per-seed labels and the main consensus in one call."""
    per = per_seed_labels(delta, same_text, eps)
    return {"per_seed": per, "consensus": consensus(per, k)}
