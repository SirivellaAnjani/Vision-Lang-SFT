"""Tier-1 exploratory statistical analysis (N8, N3a, N5, N1; post-Stage-T, outside main Holm).

Runs strictly on CPU (zero torch imports), reading:
- frozen ``split-v1/{split.csv,references.jsonl}`` (``N = 962``, ``G = 729`` D-037 groups);
- archived Stage-T main results (``main-mgent-*``: 5-seed A1 real/no_image/medoid/donors + Bt);
- archived Stage-V main results (``main-mgenv-*``: D-073 ``-r2`` noise floor for N5);
- one or more finished ``tier1-driver-*`` analysis folders (``N1``, ``N8``, ``N3a``, ``N5``).

Writes ``analysis/tier1-eval-<timestamp>/{tier1_eval_result.json, tier1_eval_report.md, SOURCES}``.
All outputs strictly obey D-143 (numbers, counts, SHA-256 hashes, run IDs only; zero raw Open-i
Findings, Impressions, or template string literals).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft import frozen, main_gen, manifest, paths, runs, seeds
from vlsft.analysis import bh as BH
from vlsft.analysis import labels as L
from vlsft.analysis import sides
from vlsft.analysis import table as T
from vlsft.config import Config, load_config
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

REPO = Path(__file__).resolve().parents[3]
log = logging.getLogger("tier1_analysis")
PHASE = "tier1"

PRIMARIES = T.PRIMARIES
GREEN_SUBCATS = tuple(f"green_sig_{x}" for x in "abcdef")
GREEN_LOCATION_COL = "green_sig_c"  # GREEN (c): misidentification of anatomic location/position
SECONDARIES = (
    "green_score",
    "green_total_count",
    "green_matched",
    *GREEN_SUBCATS,
    "radgraph_simple",
    "radgraph_complete",
    "radgraph_relation_f1",
    "bertscore_f1",
    "radeval_bertscore",
    "chexbert_acc_all",
    "chexbert_acc_top5",
    "ratescore",
    "srrbert",
)

_LEFT_WORD = re.compile(r"\bleft\b", re.IGNORECASE)
_RIGHT_WORD = re.compile(r"\bright\b", re.IGNORECASE)
_MIRROR_ARTIFACT_RE = re.compile(
    r"\b(?:dextrocardia|situs\s+inversus|mirror(?:ed)?|reversed)\b", re.IGNORECASE
)


class Tier1AnalysisError(RuntimeError):
    """Missing, incomplete, or inconsistent Tier-1 inputs."""


# ----- JSON & proportion statistics helpers (D-119) -----


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Wilson score CI for a binomial proportion ``k / n`` (D-119 §2)."""
    if n <= 0:
        return (math.nan, math.nan)
    z = float(sps.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Clopper-Pearson exact binomial CI for ``k / n`` (D-119 §2)."""
    if n <= 0:
        return (math.nan, math.nan)
    lo = 0.0 if k <= 0 else float(sps.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(sps.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def zero_event_upper_bound(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided ``1 - alpha`` upper bound when ``k = 0`` (rule-of-three ≈ 3/n; D-119 §2)."""
    if n <= 0:
        return math.nan
    return float(1.0 - (alpha ** (1.0 / n)))


def newcombe_diff_ci(
    k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Newcombe (1998) hybrid-score CI for independent proportion diff ``p1 - p2`` (D-119 §3.1)."""
    if n1 <= 0 or n2 <= 0:
        return (math.nan, math.nan)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1, alpha)
    l2, u2 = wilson_ci(k2, n2, alpha)
    diff = p1 - p2
    lo = max(-1.0, diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    hi = min(1.0, diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return (lo, hi)


def proportion_summary(k: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    rate = (k / n) if n > 0 else math.nan
    w_lo, w_hi = wilson_ci(k, n, alpha)
    cp_lo, cp_hi = clopper_pearson_ci(k, n, alpha)
    return {
        "k": int(k),
        "n": int(n),
        "rate": rate,
        "wilson_ci95": [w_lo, w_hi],
        "clopper_pearson_ci95": [cp_lo, cp_hi],
        "one_sided_95_upper_if_zero": zero_event_upper_bound(n, alpha) if k == 0 else None,
    }


# ----- D-037 cluster bootstrap + sign-flip permutation -----


def cluster_mean_and_test(
    vals: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    run_perm: bool = True,
) -> dict[str, Any]:
    """D-037-clustered mean, 95% percentile bootstrap CI, and optional group sign-flip p-value."""
    arr = np.asarray(vals, dtype=float)
    ok = np.isfinite(arr)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return {
            "n": n_ok,
            "n_groups": int(np.unique(groups[ok]).size) if n_ok else 0,
            "mean": float(arr[ok][0]) if n_ok == 1 else None,
            "se": None,
            "ci95": None,
            "p": None,
            "p_mc_se": None,
            "insufficient_groups": True,
        }
    x = arr[ok]
    g = np.asarray(groups)[ok]
    sums = cluster_sums(x, None, g)
    keep = sums.N[:, 0] > 0
    n_groups = int(keep.sum())
    if n_groups < 2:
        return {
            "n": n_ok,
            "n_groups": n_groups,
            "mean": float(x.mean()),
            "se": None,
            "ci95": None,
            "p": None,
            "p_mc_se": None,
            "insufficient_groups": True,
        }
    if np.ptp(x) <= 1e-12 * max(1.0, float(np.abs(x).max())):
        is_zero = abs(float(x[0])) <= 1e-12
        if run_perm and not is_zero:
            pr = group_sign_flip(
                sums.S[keep, 0], n_ok, n_perm, copy.deepcopy(rng_perm), batch=perm_batch
            )
            p_val: float | None = pr.p
            p_se: float | None = pr.mc_se
        else:
            p_val = 1.0 if run_perm else None
            p_se = 0.0 if run_perm else None
        return {
            "n": n_ok,
            "n_groups": n_groups,
            "mean": float(x[0]),
            "se": 0.0,
            "ci95": [float(x[0]), float(x[0])],
            "p": p_val,
            "p_mc_se": p_se,
            "degenerate": True,
        }
    idx = draw_indices(copy.deepcopy(rng_boot), sums.n_clusters, n_boot)
    dr = bootstrap_draws(sums, idx)
    rstar = dr.rstar[:, 0]
    fin = rstar[np.isfinite(rstar)]
    se = float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
    out: dict[str, Any] = {
        "n": n_ok,
        "n_groups": n_groups,
        "mean": float(dr.m_hat[0]),
        "se": se,
        "ci95": list(percentile_interval(fin, 0.95)) if fin.size else None,
        "degenerate": False,
    }
    if run_perm:
        pr = group_sign_flip(
            sums.S[keep, 0], n_ok, n_perm, copy.deepcopy(rng_perm), batch=perm_batch
        )
        out["p"] = pr.p
        out["p_mc_se"] = pr.mc_se
    else:
        out["p"] = None
        out["p_mc_se"] = None
    return out


def paired_contrast_summary(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    groups: np.ndarray,
    *,
    metric: str,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Oriented paired contrast (positive = ``a`` better than ``b``), D-037 clustered.

    Supports equal seed counts ``(n, S)`` vs ``(n, S)`` or broadcasting ``(n, 1)`` vs ``(n, S)``.
    """
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape[0] != b.shape[0]:
        raise Tier1AnalysisError(f"{metric}: row count mismatch {a.shape} vs {b.shape}")
    if a.shape[1] != b.shape[1]:
        if b.shape[1] == 1:
            b = np.broadcast_to(b, a.shape)
        elif a.shape[1] == 1:
            a = np.broadcast_to(a, b.shape)
        else:
            raise Tier1AnalysisError(f"{metric}: incompatible seed dims {a.shape} vs {b.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        a, b, groups = a[m], b[m], np.asarray(groups)[m]
    delta = (b - a) if metric in T.LOWER_IS_BETTER else (a - b)
    ok = T.complete_cases(delta)
    dbar = np.full(delta.shape[0], np.nan)
    dbar[ok] = delta[ok].mean(axis=1)
    stat = cluster_mean_and_test(
        dbar,
        groups,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_boot,
        rng_perm=rng_perm,
        run_perm=True,
    )
    per_seed = [
        float(np.nanmean(delta[:, j])) if np.any(np.isfinite(delta[:, j])) else None
        for j in range(delta.shape[1])
    ]
    stat["per_seed_mean_delta"] = per_seed
    stat["n_total"] = int(delta.shape[0])
    stat["n_missing_cases"] = int(delta.shape[0] - int(ok.sum()))
    stat["mean_a"] = float(np.nanmean(a[ok])) if ok.any() else None
    stat["mean_b"] = float(np.nanmean(b[ok])) if ok.any() else None
    return stat


def cell_metrics_summary(
    table: T.Table,
    cell: T.Cell,
    *,
    metrics: Sequence[str],
    form: str = "stripped",
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-metric seed mean ± SD (or single-run mean) + missing/cap/empty telemetry."""
    out: dict[str, Any] = {"cell": list(cell), "form": form, "metrics": {}}
    m = None if mask is None else np.asarray(mask, dtype=bool)
    for col in metrics:
        arr = table.values(col, cell, form)
        if m is not None:
            arr = arr[m]
        per_seed = [
            float(np.nanmean(arr[:, j])) if np.any(np.isfinite(arr[:, j])) else None
            for j in range(arr.shape[1])
        ]
        finite_seeds = [v for v in per_seed if v is not None]
        mean = float(np.mean(finite_seeds)) if finite_seeds else None
        sd = float(np.std(finite_seeds, ddof=1)) if len(finite_seeds) > 1 else None
        out["metrics"][col] = {
            "mean": mean,
            "sd_across_seeds": sd,
            "per_seed": per_seed,
            "missing_cells": int(np.sum(~np.isfinite(arr))),
            "total_cells": int(arr.size),
        }
    if table.has_gen(cell):
        outs = table.outputs(cell)
        caps = table.gen_field("hit_cap", cell)
        prefixes = table.gen_field("starts_with_impression_prefix", cell)
        if m is not None:
            outs, caps, prefixes = outs[m], caps[m], prefixes[m]
        flat_outs = [x for x in outs.ravel() if x is not None]
        flat_caps = [bool(x) for x in caps.ravel() if x is not None]
        flat_pref = [bool(x) for x in prefixes.ravel() if x is not None]
        out["telemetry"] = {
            "n_rows": len(flat_outs),
            "empty_count": sum(not str(x).strip() for x in flat_outs),
            "cap_hits": sum(flat_caps),
            "cap_hit_rate": (sum(flat_caps) / len(flat_caps)) if flat_caps else None,
            "prefix_count": sum(flat_pref),
            "mean_words": (
                float(np.mean([len(L.normalize_ws(str(x)).split()) for x in flat_outs]))
                if flat_outs
                else None
            ),
        }
    return out


def change_rate_summary(
    out_a: np.ndarray,
    out_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """D-104 Level-0 output change rate between ``out_a`` and ``out_b`` (per-seed & consensus)."""
    a = np.asarray(out_a, dtype=object)
    b = np.asarray(out_b, dtype=object)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape[1] != b.shape[1]:
        if b.shape[1] == 1:
            b = np.broadcast_to(b, a.shape)
        elif a.shape[1] == 1:
            a = np.broadcast_to(a, b.shape)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        a, b = a[m], b[m]
    same = L.identical(a, b)
    valid = np.isfinite(same)
    changed = valid & (same == 0.0)
    per_seed = []
    for j in range(same.shape[1]):
        nv = int(valid[:, j].sum())
        nc = int(changed[:, j].sum())
        per_seed.append(proportion_summary(nc, nv))
    n_cases = same.shape[0]
    all_same = int(np.sum(np.all(same == 1.0, axis=1)))
    any_changed = int(np.sum(np.any(changed, axis=1)))
    seed_avg = float(np.mean([p["rate"] for p in per_seed if p["n"] > 0])) if per_seed else None
    return {
        "n_cases": int(n_cases),
        "seed_averaged_change_rate": seed_avg,
        "identical_all_seeds_count": all_same,
        "identical_all_seeds_rate": (all_same / n_cases) if n_cases else None,
        "changed_any_seed_count": any_changed,
        "changed_any_seed_rate": (any_changed / n_cases) if n_cases else None,
        "per_seed": per_seed,
    }


# ----- N5 side-word classifier & D-119 statistics -----


def simple_side(text: str | None) -> str:
    """D-119 §1 l.85 primary whole-word case-insensitive left/right classifier."""
    if not text:
        return "none"
    has_l = bool(_LEFT_WORD.search(text))
    has_r = bool(_RIGHT_WORD.search(text))
    if has_l and has_r:
        return "both"
    if has_l:
        return "left"
    if has_r:
        return "right"
    return "none"


def clinical_side(text: str | None) -> str:
    """Secondary sensitivity classifier using ``vlsft.analysis.sides.side_set``."""
    ss = sides.side_set(text)
    if not ss:
        return "none"
    if ss == frozenset({"L"}):
        return "left"
    if ss == frozenset({"R"}):
        return "right"
    return "both"


def classify_side_transition(unflipped_side: str, perturbed_side: str) -> str:
    """Classify a perturbed output relative to a single-side unflipped output (D-119 §1)."""
    if unflipped_side not in ("left", "right"):
        raise ValueError(f"unflipped_side must be left or right, got {unflipped_side!r}")
    if perturbed_side == unflipped_side:
        return "kept"
    opposite = "right" if unflipped_side == "left" else "left"
    if perturbed_side == opposite:
        return "swapped"
    if perturbed_side == "both":
        return "both"
    return "dropped"


def _n5_analysis_for_classifier(
    *,
    name: str,
    classifier: Any,
    cases: T.Cases,
    refs_by_id: Mapping[str, str],
    real_outs: np.ndarray,
    flip_outs: np.ndarray,
    donor_same_outs: np.ndarray | None,
    donor_opp_outs: np.ndarray | None,
    seeds_list: Sequence[int],
    rng_control: np.random.Generator,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
) -> dict[str, Any]:
    """Full D-119 swap-rate, control, and paired donor analysis for one side classifier."""
    n_cases, n_seeds = real_outs.shape
    ref_sides = [classifier(refs_by_id[cid]) for cid in cases.ids]
    ref_single_idx = [i for i, s in enumerate(ref_sides) if s in ("left", "right")]
    non_lat_idx = [i for i, s in enumerate(ref_sides) if s == "none"]

    # Non-lateral control: 1 case drawn uniformly per D-037 duplicate group (D-119 §3.1)
    by_group: dict[int, list[int]] = {}
    for i in non_lat_idx:
        by_group.setdefault(int(cases.group_id[i]), []).append(i)
    control_idx = sorted(
        int(by_group[g][int(rng_control.integers(0, len(by_group[g])))]) for g in sorted(by_group)
    )

    real_side = np.empty((n_cases, n_seeds), dtype=object)
    flip_side = np.empty((n_cases, n_seeds), dtype=object)
    same_side = np.empty((n_cases, n_seeds), dtype=object) if donor_same_outs is not None else None
    opp_side = np.empty((n_cases, n_seeds), dtype=object) if donor_opp_outs is not None else None
    for i in range(n_cases):
        for j in range(n_seeds):
            real_side[i, j] = classifier(real_outs[i, j])
            flip_side[i, j] = classifier(flip_outs[i, j])
            if same_side is not None and donor_same_outs is not None:
                same_side[i, j] = classifier(donor_same_outs[i, j])
            if opp_side is not None and donor_opp_outs is not None:
                opp_side[i, j] = classifier(donor_opp_outs[i, j])

    # Per-seed breakdown on eligible cases + non-lateral control Newcombe CI
    per_seed_rows: list[dict[str, Any]] = []
    # Per-case arrays for 5-seed case-unit headline (D-119 §4)
    elig_count = np.zeros(n_cases, dtype=int)
    swap_count = np.zeros(n_cases, dtype=int)
    any_side_chg_count = np.zeros(n_cases, dtype=int)
    donor_same_swap_count = np.zeros(n_cases, dtype=int)
    donor_opp_swap_count = np.zeros(n_cases, dtype=int)

    for j, seed_val in enumerate(seeds_list):
        cats = {"kept": 0, "swapped": 0, "both": 0, "dropped": 0}
        unflipped_not_single = 0
        lat_text_changed = 0
        # Discordant tables vs donors
        b_same = c_same = same_swaps = 0
        b_opp = c_opp = opp_swaps = 0
        for i in ref_single_idx:
            rs = real_side[i, j]
            if rs not in ("left", "right"):
                unflipped_not_single += 1
                continue
            elig_count[i] += 1
            tr = classify_side_transition(rs, flip_side[i, j])
            cats[tr] += 1
            sw_flip = tr == "swapped"
            if sw_flip:
                swap_count[i] += 1
            if tr != "kept":
                any_side_chg_count[i] += 1
            if L.normalize_ws(str(real_outs[i, j])) != L.normalize_ws(str(flip_outs[i, j])):
                lat_text_changed += 1
            if same_side is not None:
                sw_d = classify_side_transition(rs, same_side[i, j]) == "swapped"
                if sw_d:
                    same_swaps += 1
                    donor_same_swap_count[i] += 1
                if sw_flip and not sw_d:
                    b_same += 1
                elif sw_d and not sw_flip:
                    c_same += 1
            if opp_side is not None:
                sw_o = classify_side_transition(rs, opp_side[i, j]) == "swapped"
                if sw_o:
                    opp_swaps += 1
                    donor_opp_swap_count[i] += 1
                if sw_flip and not sw_o:
                    b_opp += 1
                elif sw_o and not sw_flip:
                    c_opp += 1

        n_elig = sum(cats.values())
        ctrl_changed = sum(
            L.normalize_ws(str(real_outs[i, j])) != L.normalize_ws(str(flip_outs[i, j]))
            for i in control_idx
        )
        n_ctrl = len(control_idx)
        nw_lo, nw_hi = newcombe_diff_ci(cats["swapped"], n_elig, ctrl_changed, n_ctrl)
        swap_prop = proportion_summary(cats["swapped"], n_elig)
        any_side_prop = proportion_summary(cats["swapped"] + cats["both"] + cats["dropped"], n_elig)
        ctrl_prop = proportion_summary(ctrl_changed, n_ctrl)

        donor_cmp: dict[str, Any] = {}
        if same_side is not None:
            donor_cmp["same_label"] = {
                "donor_swap_rate": proportion_summary(same_swaps, n_elig),
                "b_flip_only": b_same,
                "c_donor_only": c_same,
                "mcnemar_midp": L.mcnemar_midp(b_same, c_same),
                "b_share_wilson_ci95": list(wilson_ci(b_same, b_same + c_same))
                if (b_same + c_same) > 0
                else None,
            }
        if opp_side is not None:
            donor_cmp["opposite_label"] = {
                "donor_swap_rate": proportion_summary(opp_swaps, n_elig),
                "b_flip_only": b_opp,
                "c_donor_only": c_opp,
                "mcnemar_midp": L.mcnemar_midp(b_opp, c_opp),
                "b_share_wilson_ci95": list(wilson_ci(b_opp, b_opp + c_opp))
                if (b_opp + c_opp) > 0
                else None,
            }
        per_seed_rows.append(
            {
                "seed": int(seed_val),
                "n_ref_single_side": len(ref_single_idx),
                "n_eligible": n_elig,
                "unflipped_no_single_side": unflipped_not_single,
                "categories": cats,
                "swap_rate": swap_prop,
                "side_changed_any": any_side_prop,
                "lateral_any_text_change": proportion_summary(lat_text_changed, n_elig),
                "non_lateral_control_any_change": ctrl_prop,
                "swap_minus_control_diff": (
                    (swap_prop["rate"] - ctrl_prop["rate"]) if (n_elig > 0 and n_ctrl > 0) else None
                ),
                "swap_minus_control_newcombe_ci95": [nw_lo, nw_hi],
                "vs_donor": donor_cmp,
            }
        )

    # 5-seed case-level headline (D-119 §4: unit is the case, NEVER 5 x n)
    elig_cases = [i for i in ref_single_idx if elig_count[i] >= 1]
    complete5_cases = [i for i in ref_single_idx if elig_count[i] == n_seeds]
    n_elig_cases = len(elig_cases)
    n_elig_groups = len({int(cases.group_id[i]) for i in elig_cases})
    fracs = np.array([swap_count[i] / elig_count[i] for i in elig_cases], dtype=float)
    any_chg_fracs = np.array(
        [any_side_chg_count[i] / elig_count[i] for i in elig_cases], dtype=float
    )
    elig_groups = np.array([cases.group[i] for i in elig_cases], dtype=np.int64)

    total_swaps = int(swap_count[elig_cases].sum()) if elig_cases else 0
    any_seed_swapped = int(sum(swap_count[i] >= 1 for i in elig_cases))
    majority_swapped = int(
        sum(
            swap_count[i] >= math.ceil(elig_count[i] / 2.0) and swap_count[i] >= 3
            for i in elig_cases
        )
    )

    if total_swaps == 0:
        headline_ci: dict[str, Any] = {
            "method": "all_zero_case_bound_D119",
            **proportion_summary(0, n_elig_cases),
        }
    else:
        boot_stat = cluster_mean_and_test(
            fracs,
            elig_groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=copy.deepcopy(rng_boot),
            rng_perm=copy.deepcopy(rng_perm),
            run_perm=False,
        )
        headline_ci = {
            "method": "cluster_bootstrap_on_per_case_fractions",
            "mean": boot_stat["mean"],
            "ci95": boot_stat["ci95"],
            "se": boot_stat["se"],
        }

    # 5-seed paired donor comparison: sign-flip permutation on per-case seed-averaged Delta
    donor_5seed: dict[str, Any] = {}
    p_entries: list[tuple[str, float]] = []
    for dlabel, d_counts in (
        ("same_label", donor_same_swap_count if same_side is not None else None),
        ("opposite_label", donor_opp_swap_count if opp_side is not None else None),
    ):
        if d_counts is None or not elig_cases:
            continue
        d_fracs = np.array([d_counts[i] / elig_count[i] for i in elig_cases], dtype=float)
        diff = fracs - d_fracs
        res = cluster_mean_and_test(
            diff,
            elig_groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=copy.deepcopy(rng_boot),
            rng_perm=copy.deepcopy(rng_perm),
            run_perm=True,
        )
        res["flip_seed_avg_rate"] = float(fracs.mean())
        res["donor_seed_avg_rate"] = float(d_fracs.mean())
        donor_5seed[dlabel] = res
        if res.get("p") is not None:
            p_entries.append((dlabel, float(res["p"])))

    bh_res = None
    if p_entries:
        bh_raw = BH.bh([p for _, p in p_entries], q=0.10)
        bh_res = {
            "q": 0.10,
            "exploratory": True,
            "members": {
                k: {
                    "p_raw": p,
                    "p_bh": bh_raw["adjusted"][idx],
                    "rejected": bh_raw["rejected"][idx],
                }
                for idx, (k, p) in enumerate(p_entries)
            },
        }

    # Seed-averaged non-lateral control change rate
    ctrl_per_case = np.array(
        [
            sum(
                L.normalize_ws(str(real_outs[i, j])) != L.normalize_ws(str(flip_outs[i, j]))
                for j in range(n_seeds)
            )
            / n_seeds
            for i in control_idx
        ],
        dtype=float,
    )

    return {
        "classifier": name,
        "n_ref_single_side": len(ref_single_idx),
        "n_ref_left": sum(s == "left" for s in ref_sides),
        "n_ref_right": sum(s == "right" for s in ref_sides),
        "n_ref_both": sum(s == "both" for s in ref_sides),
        "n_ref_none": len(non_lat_idx),
        "n_eligible_cases_any_seed": n_elig_cases,
        "n_eligible_d037_groups": n_elig_groups,
        "n_complete5_cases": len(complete5_cases),
        "n_non_lateral_control_groups": len(control_idx),
        "headline_5seed": {
            "seed_averaged_swap_rate": float(fracs.mean()) if elig_cases else None,
            "seed_averaged_side_changed_any_rate": float(any_chg_fracs.mean())
            if elig_cases
            else None,
            "complete5_seed_averaged_swap_rate": (
                float(np.mean([swap_count[i] / n_seeds for i in complete5_cases]))
                if complete5_cases
                else None
            ),
            "interval": headline_ci,
            "any_seed_swapped_cases": any_seed_swapped,
            "majority_ge3_swapped_cases_descriptive": majority_swapped,
            "total_swaps_across_seed_pairs": total_swaps,
            "non_lateral_control_seed_avg_change_rate": (
                float(ctrl_per_case.mean()) if control_idx else None
            ),
        },
        "paired_vs_donor_5seed": donor_5seed,
        "bh_q10_exploratory": bh_res,
        "per_seed": per_seed_rows,
    }


def _d073_noise_floor(root: Path, v_from: str | None) -> dict[str, Any]:
    """Read Main V D-073 identical-settings ``-r2`` rerun noise floor (D-119 §3.2)."""
    if not v_from:
        return {"status": "not_provided"}
    v_json = root / "analysis" / v_from / "main_gen_result.json"
    if not v_json.is_file():
        return {"status": "v_from_missing", "v_from": v_from}
    v_rec = json.loads(v_json.read_text(encoding="utf-8"))
    real_by_seed: dict[int, str] = {}
    r2_by_seed: dict[int, str] = {}
    for g in v_rec.get("gens", []):
        if g.get("arm") != "A1" or g.get("condition") != "real" or g.get("result") != "done":
            continue
        if g.get("repeat") == 2:
            r2_by_seed[int(g["seed"])] = str(g["gen_run"])
        elif not g.get("repeat"):
            real_by_seed[int(g["seed"])] = str(g["gen_run"])
    seeds_both = sorted(set(real_by_seed) & set(r2_by_seed))
    if not seeds_both:
        return {"status": "no_r2_runs_found", "v_from": v_from}
    total_pairs = 0
    total_diffs = 0
    n_cases_per_seed = 0
    for s in seeds_both:
        p1 = root / "runs" / real_by_seed[s] / "generations.jsonl"
        p2 = root / "runs" / r2_by_seed[s] / "generations.jsonl"
        if not p1.is_file() or not p2.is_file():
            return {"status": "v_gen_files_not_local", "v_from": v_from}
        r1 = {str(r["case_id"]): L.normalize_ws(r["output"]) for r in T._read_jsonl(p1)}
        r2 = {str(r["case_id"]): L.normalize_ws(r["output"]) for r in T._read_jsonl(p2)}
        common = sorted(set(r1) & set(r2))
        n_cases_per_seed = len(common)
        total_pairs += len(common)
        total_diffs += sum(r1[c] != r2[c] for c in common)
    branch = "A_zero_floor" if total_diffs == 0 else "B_nonzero_floor"
    return {
        "status": "measured",
        "v_from": v_from,
        "branch": branch,
        "n_seeds": len(seeds_both),
        "n_v_cases_per_seed": n_cases_per_seed,
        "total_seed_pairs": total_pairs,
        "total_diffs": total_diffs,
        "per_case_wilson_ci95_if_zero": (
            list(wilson_ci(0, n_cases_per_seed))
            if total_diffs == 0 and n_cases_per_seed > 0
            else None
        ),
    }


def _dextrocardia_counts(outs: np.ndarray) -> dict[str, int]:
    flat = [str(x) for x in outs.ravel() if x is not None]
    hits = sum(bool(_MIRROR_ARTIFACT_RE.search(x)) for x in flat)
    return {"matches": hits, "total_outputs": len(flat)}


# ----- Main Tier-1 analysis assembly -----


def _collect_driver_runs(root: Path, driver_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Merge score/gen entries across one or more ``tier1-driver*`` analysis folders."""
    by_track: dict[str, dict[tuple, dict[str, Any]]] = {t: {} for t in ("N1", "N8", "N3a", "N5")}
    for aid in driver_ids:
        folder = root / "analysis" / aid
        path = folder / "tier1_driver_result.json"
        if not path.is_file():
            raise Tier1AnalysisError(f"--driver-from {aid}: missing {path}")
        if not (folder / runs.STATUS_FILE).is_file():
            raise Tier1AnalysisError(f"--driver-from {aid}: missing STATUS file")
        if runs.read_status(folder) != runs.DONE:
            raise Tier1AnalysisError(
                f"--driver-from {aid}: STATUS is {runs.read_status(folder)!r}, expected done"
            )
        rec = json.loads(path.read_text(encoding="utf-8"))
        score_by_gen = {
            str(s["gen_run"]): str(s["score_run"])
            for s in rec.get("scores", [])
            if s.get("result") == "done" and s.get("gen_run") and s.get("score_run")
        }
        for g in rec.get("gens", []):
            if g.get("result") != "done" or not g.get("gen_run"):
                continue
            tr = str(g["track"])
            if tr not in by_track:
                continue
            gid = str(g["gen_run"])
            sid = score_by_gen.get(gid)
            key = (str(g["arm"]), int(g["seed"]), str(g["condition"]))
            prev = by_track[tr].get(key)
            if (
                prev is not None
                and prev.get("gen_run") == gid
                and prev.get("score_run")
                and not sid
            ):
                sid = str(prev["score_run"])
            by_track[tr][key] = {
                "track": tr,
                "arm": str(g["arm"]),
                "seed": int(g["seed"]),
                "condition": str(g["condition"]),
                "gen_run": gid,
                "score_run": sid,
            }
    return {tr: list(v.values()) for tr, v in by_track.items()}


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(L.normalize_ws(text).encode("utf-8")).hexdigest()


def _case_unit_indicator_rate(
    hits_2d: np.ndarray,
    valid_2d: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    rng_boot: np.random.Generator,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Case-unit seed-averaged rate with D-037-clustered bootstrap CI (never pseudo-replicated)."""
    h = np.asarray(hits_2d, dtype=float)
    v = np.asarray(valid_2d, dtype=bool)
    g = np.asarray(groups)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        h, v, g = h[m], v[m], g[m]
    n_cases, n_seeds = h.shape
    denom = v.sum(axis=1)
    case_frac = np.full(n_cases, np.nan, dtype=float)
    ok = denom > 0
    case_frac[ok] = (h[ok] * v[ok]).sum(axis=1) / denom[ok]
    boot = cluster_mean_and_test(
        case_frac,
        g,
        n_boot=n_boot,
        n_perm=1,
        perm_batch=1,
        rng_boot=copy.deepcopy(rng_boot),
        rng_perm=copy.deepcopy(rng_boot),
        run_perm=False,
    )
    per_seed_rates: list[float | None] = []
    for j in range(n_seeds):
        vj = v[:, j]
        per_seed_rates.append(float(h[vj, j].mean()) if vj.any() else None)
    return {
        "n_cases": int(ok.sum()),
        "n_groups": boot["n_groups"],
        "n_seeds": int(n_seeds),
        "rate": boot["mean"],
        "se_d037": boot["se"],
        "ci95_d037": boot["ci95"],
        "per_seed_rates": per_seed_rates,
    }


def _template_collapse_rate(
    outs: np.ndarray,
    target_sha256: str,
    groups: np.ndarray,
    *,
    n_boot: int,
    rng_boot: np.random.Generator,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """D-037 case-unit seed-averaged rate of exact matches to the R-split normal template."""
    arr = np.asarray(outs, dtype=object)
    if arr.ndim == 1:
        arr = arr[:, None]
    valid = np.zeros(arr.shape, dtype=bool)
    hits = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is not None:
                valid[i, j] = True
                if _sha256_norm(str(arr[i, j])) == target_sha256:
                    hits[i, j] = 1.0
    return _case_unit_indicator_rate(
        hits, valid, groups, n_boot=n_boot, rng_boot=rng_boot, mask=mask
    )


def _exact_match_rate(
    outs: np.ndarray,
    ref_texts: Sequence[str],
    groups: np.ndarray,
    *,
    n_boot: int,
    rng_boot: np.random.Generator,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """D-037 case-unit exact Level-0 match rate between model outputs ``(n, S)`` and strings."""
    arr = np.asarray(outs, dtype=object)
    if arr.ndim == 1:
        arr = arr[:, None]
    refs = [L.normalize_ws(x) for x in ref_texts]
    valid = np.zeros(arr.shape, dtype=bool)
    hits = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is not None:
                valid[i, j] = True
                if L.normalize_ws(str(arr[i, j])) == refs[i]:
                    hits[i, j] = 1.0
    return _case_unit_indicator_rate(
        hits, valid, groups, n_boot=n_boot, rng_boot=rng_boot, mask=mask
    )


def analyze_tier1(
    cfg: Config,
    root: Path,
    *,
    t_from: str,
    v_from: str | None,
    driver_ids: Sequence[str],
    n_boot: int | None = None,
    n_perm: int | None = None,
    perm_batch: int = 10_000,
) -> Path:
    """Run all available Tier-1 exploratory analyses (N8, N3a, N5, N1) and write report."""
    n_boot = int(n_boot or cfg.get("stats.bootstrap_resamples"))
    n_perm = int(n_perm or cfg.get("stats.permutation_resamples"))
    perm_batch = math.gcd(n_perm, perm_batch) if n_perm % perm_batch != 0 else perm_batch
    seed_list = tuple(int(s) for s in cfg.get("seeds.main"))

    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    refs_by_id = T.read_references(split_folder)

    # Load main Stage-T pick runs (A1 real/no_image/medoid/donors + Bt no_image)
    t_rec = json.loads(
        (root / "analysis" / t_from / "main_gen_result.json").read_text(encoding="utf-8")
    )
    main_score_ids = main_gen.select_score_runs(t_rec, view="pick", exclude_d055=True)
    by_track = _collect_driver_runs(root, driver_ids)

    # Split tier1 score IDs into 5-seed (A1 N8/N5) and 1-seed (base N3a / N1)
    score_ids_5seed = list(main_score_ids)
    score_ids_s0: list[str] = []
    sources: list[str] = [t_from, *driver_ids]
    if v_from:
        sources.append(v_from)
    for tr, entries in by_track.items():
        for e in entries:
            sources.append(e["gen_run"])
            if not e.get("score_run"):
                raise Tier1AnalysisError(f"{tr} {e['gen_run']} has no finished score_run")
            sid = str(e["score_run"])
            sources.append(sid)
            if tr in ("N8", "N5"):
                score_ids_5seed.append(sid)
            else:
                score_ids_s0.append(sid)

    runs_dir = root / "runs"
    tbl_5 = T.load(runs_dir, split_folder, score_ids_5seed, seed_list, primary_form="stripped")
    tbl_0 = (
        T.load(runs_dir, split_folder, score_ids_s0, (0,), primary_form="stripped")
        if score_ids_s0
        else None
    )
    cases = tbl_5.cases
    groups = cases.group
    mask_norm = cases.label_normal
    mask_abn = ~cases.label_normal
    mask_multi = np.array([d == "multi" for d in cases.dup_stratum], dtype=bool)
    mask_single = np.array([d == "singleton" for d in cases.dup_stratum], dtype=bool)

    aid = runs.build_analysis_id(phase=PHASE, what="eval")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)

    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": str(sp["sha256"])},
            determinism=(
                f"exploratory D-037 bootstrap ({n_boot}) + group sign-flip ({n_perm}); "
                "D-119 N5 statistics; seeds.n5_control=7007"
            ),
            extra_meta={"t_from": t_from, "v_from": v_from, "driver_ids": list(driver_ids)},
        )

        rng_boot = seeds.stream(cfg, "bootstrap", "tier1_eval")
        rng_perm = seeds.stream(cfg, "permutation", "tier1_eval")
        rng_n5_perm = seeds.stream(cfg, "permutation", "n5")
        rng_n5_ctrl = seeds.stream(cfg, "n5_control", "draw")

        result: dict[str, Any] = {
            "analysis_id": aid,
            "exploratory_notice": (
                "All Tier-1 follow-ups (N8, N3a, N5, N1) are post-Stage-T exploratory analyses "
                "outside the 6 pre-specified main confirmatory Holm families."
            ),
            "t_from": t_from,
            "v_from": v_from,
            "driver_ids": list(driver_ids),
            "n_test_cases": cases.n,
            "n_d037_groups": cases.n_groups,
            "n_normal": int(mask_norm.sum()),
            "n_abnormal": int(mask_abn.sum()),
            "n_boot": n_boot,
            "n_perm": n_perm,
            "seeds_main": list(seed_list),
            "main_anchors": {
                name: cell_metrics_summary(tbl_5, cell, metrics=(*PRIMARIES, *SECONDARIES))
                for name, cell in (
                    ("A1_real", T.IMAGE),
                    ("A1_no_image", T.NO_IMAGE),
                    ("A1_medoid", T.MEDOID),
                    ("A1_opposite_label", T.DONOR_OPP),
                    ("A1_same_label", T.DONOR_SAME),
                    ("Bt_no_image", T.BT),
                )
                if tbl_5.has(cell)
            },
        }

        # ----- Section 1: N8 (All-Black Image Pass) -----
        cell_black: T.Cell = ("A1", "black", None)
        if tbl_5.has(cell_black):
            n8_contrasts: dict[str, Any] = {}
            for form in ("stripped", "raw"):
                n8_contrasts[form] = {}
                for cname, ca, cb in (
                    ("real_vs_black", T.IMAGE, cell_black),
                    ("black_vs_no_image", cell_black, T.NO_IMAGE),
                    ("black_vs_medoid", cell_black, T.MEDOID),
                    ("black_vs_bt", cell_black, T.BT),
                ):
                    if not (tbl_5.has(ca, form) and tbl_5.has(cb, form)):
                        continue
                    n8_contrasts[form][cname] = {
                        m: paired_contrast_summary(
                            tbl_5.values(m, ca, form),
                            tbl_5.values(m, cb, form),
                            groups,
                            metric=m,
                            n_boot=n_boot,
                            n_perm=n_perm,
                            perm_batch=perm_batch,
                            rng_boot=copy.deepcopy(rng_boot),
                            rng_perm=copy.deepcopy(rng_perm),
                        )
                        for m in PRIMARIES
                    }
            n8_strata = {}
            for sname, smask in (("normal", mask_norm), ("abnormal", mask_abn)):
                n8_strata[sname] = {
                    "A1_black": cell_metrics_summary(
                        tbl_5, cell_black, metrics=PRIMARIES, mask=smask
                    ),
                    "real_vs_black": {
                        m: paired_contrast_summary(
                            tbl_5.values(m, T.IMAGE, "stripped"),
                            tbl_5.values(m, cell_black, "stripped"),
                            groups,
                            metric=m,
                            n_boot=n_boot,
                            n_perm=n_perm,
                            perm_batch=perm_batch,
                            rng_boot=copy.deepcopy(rng_boot),
                            rng_perm=copy.deepcopy(rng_perm),
                            mask=smask,
                        )
                        for m in PRIMARIES
                    },
                }
            result["N8_black_image"] = {
                "summary_stripped": cell_metrics_summary(
                    tbl_5, cell_black, metrics=(*PRIMARIES, *SECONDARIES), form="stripped"
                ),
                "summary_raw": cell_metrics_summary(
                    tbl_5, cell_black, metrics=PRIMARIES, form="raw"
                ),
                "contrasts": n8_contrasts,
                "stratified": n8_strata,
                "change_rates": {
                    "real_vs_black": change_rate_summary(
                        tbl_5.outputs(T.IMAGE), tbl_5.outputs(cell_black)
                    ),
                    "medoid_vs_black": change_rate_summary(
                        tbl_5.outputs(T.MEDOID), tbl_5.outputs(cell_black)
                    ),
                    "no_image_vs_black": change_rate_summary(
                        tbl_5.outputs(T.NO_IMAGE), tbl_5.outputs(cell_black)
                    ),
                },
            }

        # ----- Section 2: N3a (Zero-Shot Base Model, Before vs After SFT) -----
        base_real: T.Cell = ("base", "real", None)
        base_noimg: T.Cell = ("base", "no_image", None)
        base_medoid: T.Cell = ("base", "medoid", None)
        base_opp: T.Cell = ("base", "donor", "opposite_label")
        if tbl_0 is not None and tbl_0.has(base_real):
            base_cells = {
                "base_real": base_real,
                "base_no_image": base_noimg,
                "base_medoid": base_medoid,
                "base_opposite_label": base_opp,
            }
            n3a_summaries = {
                k: cell_metrics_summary(tbl_0, c, metrics=(*PRIMARIES, *SECONDARIES))
                for k, c in base_cells.items()
                if tbl_0.has(c)
            }
            n3a_contrasts: dict[str, Any] = {}
            for form in ("stripped", "raw"):
                n3a_contrasts[form] = {}
                for cname, ca, cb in (
                    ("base_real_vs_no_image", base_real, base_noimg),
                    ("base_real_vs_medoid", base_real, base_medoid),
                    ("base_real_vs_opposite_label", base_real, base_opp),
                ):
                    if not (tbl_0.has(ca, form) and tbl_0.has(cb, form)):
                        continue
                    n3a_contrasts[form][cname] = {
                        m: paired_contrast_summary(
                            tbl_0.values(m, ca, form),
                            tbl_0.values(m, cb, form),
                            groups,
                            metric=m,
                            n_boot=n_boot,
                            n_perm=n_perm,
                            perm_batch=perm_batch,
                            rng_boot=copy.deepcopy(rng_boot),
                            rng_perm=copy.deepcopy(rng_perm),
                        )
                        for m in PRIMARIES
                    }
            # Before-vs-after SFT (C20): oriented contrast (+ = 1st better than 2nd)
            before_after: dict[str, Any] = {
                "sft_A1_real_vs_base_real": {
                    m: paired_contrast_summary(
                        tbl_5.values(m, T.IMAGE, "stripped"),
                        tbl_0.values(m, base_real, "stripped"),
                        groups,
                        metric=m,
                        n_boot=n_boot,
                        n_perm=n_perm,
                        perm_batch=perm_batch,
                        rng_boot=copy.deepcopy(rng_boot),
                        rng_perm=copy.deepcopy(rng_perm),
                    )
                    for m in PRIMARIES
                }
            }
            if tbl_0.has(base_noimg):
                before_after["sft_Bt_no_image_vs_base_no_image"] = {
                    m: paired_contrast_summary(
                        tbl_5.values(m, T.BT, "stripped"),
                        tbl_0.values(m, base_noimg, "stripped"),
                        groups,
                        metric=m,
                        n_boot=n_boot,
                        n_perm=n_perm,
                        perm_batch=perm_batch,
                        rng_boot=copy.deepcopy(rng_boot),
                        rng_perm=copy.deepcopy(rng_perm),
                    )
                    for m in PRIMARIES
                }
            n3a_change: dict[str, Any] = {}
            for label, c in (
                ("base_real_vs_no_image", base_noimg),
                ("base_real_vs_medoid", base_medoid),
                ("base_real_vs_opposite_label", base_opp),
            ):
                if tbl_0.has_gen(c):
                    n3a_change[label] = {
                        "overall": change_rate_summary(tbl_0.outputs(base_real), tbl_0.outputs(c)),
                        "normal": change_rate_summary(
                            tbl_0.outputs(base_real), tbl_0.outputs(c), mask=mask_norm
                        ),
                        "abnormal": change_rate_summary(
                            tbl_0.outputs(base_real), tbl_0.outputs(c), mask=mask_abn
                        ),
                    }
            result["N3a_zero_shot_base"] = {
                "summaries_stripped": n3a_summaries,
                "contrasts": n3a_contrasts,
                "before_vs_after_sft": before_after,
                "change_rates": n3a_change,
            }

        # ----- Section 3: N5 (Horizontal-Flip Laterality Probe, D-109/D-119/D-122) -----
        cell_flip: T.Cell = ("A1", "flipped", None)
        if tbl_5.has(cell_flip):
            real_outs = tbl_5.outputs(T.IMAGE)
            flip_outs = tbl_5.outputs(cell_flip)
            same_outs = tbl_5.outputs(T.DONOR_SAME) if tbl_5.has_gen(T.DONOR_SAME) else None
            opp_outs = tbl_5.outputs(T.DONOR_OPP) if tbl_5.has_gen(T.DONOR_OPP) else None

            n5_simple = _n5_analysis_for_classifier(
                name="whole_word_left_right_D119",
                classifier=simple_side,
                cases=cases,
                refs_by_id=refs_by_id,
                real_outs=real_outs,
                flip_outs=flip_outs,
                donor_same_outs=same_outs,
                donor_opp_outs=opp_outs,
                seeds_list=seed_list,
                rng_control=copy.deepcopy(rng_n5_ctrl),
                rng_boot=copy.deepcopy(rng_boot),
                rng_perm=copy.deepcopy(rng_n5_perm),
                n_boot=n_boot,
                n_perm=n_perm,
                perm_batch=perm_batch,
            )
            n5_clinical = _n5_analysis_for_classifier(
                name="clinical_clause_sides_py_sensitivity",
                classifier=clinical_side,
                cases=cases,
                refs_by_id=refs_by_id,
                real_outs=real_outs,
                flip_outs=flip_outs,
                donor_same_outs=same_outs,
                donor_opp_outs=opp_outs,
                seeds_list=seed_list,
                rng_control=copy.deepcopy(rng_n5_ctrl),
                rng_boot=copy.deepcopy(rng_boot),
                rng_perm=copy.deepcopy(rng_n5_perm),
                n_boot=n_boot,
                n_perm=n_perm,
                perm_batch=perm_batch,
            )

            ref_single_mask = np.array(
                [simple_side(refs_by_id[cid]) in ("left", "right") for cid in cases.ids], dtype=bool
            )
            n5_metrics = (*PRIMARIES, GREEN_LOCATION_COL, *GREEN_SUBCATS, "green_score")
            n5_metrics_uniq = tuple(dict.fromkeys(n5_metrics))
            n5_score_deltas: dict[str, Any] = {}
            for sname, smask in (
                ("full_test_962", None),
                ("ref_single_side_subset", ref_single_mask),
            ):
                n5_score_deltas[sname] = {
                    m: paired_contrast_summary(
                        tbl_5.values(m, T.IMAGE, "stripped"),
                        tbl_5.values(m, cell_flip, "stripped"),
                        groups,
                        metric=m,
                        n_boot=n_boot,
                        n_perm=n_perm,
                        perm_batch=perm_batch,
                        rng_boot=copy.deepcopy(rng_boot),
                        rng_perm=copy.deepcopy(rng_perm),
                        mask=smask,
                    )
                    for m in n5_metrics_uniq
                }
            result["N5_horizontal_flip"] = {
                "summary_stripped": cell_metrics_summary(
                    tbl_5, cell_flip, metrics=(*PRIMARIES, *SECONDARIES), form="stripped"
                ),
                "summary_raw": cell_metrics_summary(
                    tbl_5, cell_flip, metrics=PRIMARIES, form="raw"
                ),
                "d119_primary_whole_word": n5_simple,
                "d119_sensitivity_sides_py": n5_clinical,
                "d073_noise_floor": _d073_noise_floor(root, v_from),
                "mirror_artifact_mentions": {
                    "A1_real": _dextrocardia_counts(real_outs),
                    "A1_flipped": _dextrocardia_counts(flip_outs),
                },
                "overall_text_change_rate": change_rate_summary(real_outs, flip_outs),
                "real_vs_flipped_metrics": n5_score_deltas,
            }

        # ----- Section 4: N1 (Free Text Baselines + Template-Collapse Rates) -----
        n1_cells = {
            "copy_findings": ("N1copy", "no_image", None),
            "lead1_findings": ("N1lead1", "no_image", None),
            "normal_template": ("N1tmpl", "no_image", None),
        }
        present_n1 = {k: c for k, c in n1_cells.items() if tbl_0 is not None and tbl_0.has(c)}
        if present_n1 and tbl_0 is not None:
            n1_summaries: dict[str, Any] = {}
            n1_vs_models: dict[str, Any] = {}
            for bname, bcell in present_n1.items():
                n1_summaries[bname] = {
                    "overall_stripped": cell_metrics_summary(
                        tbl_0, bcell, metrics=(*PRIMARIES, *SECONDARIES), form="stripped"
                    ),
                    "overall_raw": cell_metrics_summary(
                        tbl_0, bcell, metrics=PRIMARIES, form="raw"
                    ),
                    "normal": cell_metrics_summary(
                        tbl_0, bcell, metrics=(*PRIMARIES, *SECONDARIES), mask=mask_norm
                    ),
                    "abnormal": cell_metrics_summary(
                        tbl_0, bcell, metrics=(*PRIMARIES, *SECONDARIES), mask=mask_abn
                    ),
                    "dup_multi": cell_metrics_summary(
                        tbl_0, bcell, metrics=PRIMARIES, mask=mask_multi
                    ),
                    "dup_singleton": cell_metrics_summary(
                        tbl_0, bcell, metrics=PRIMARIES, mask=mask_single
                    ),
                }
                n1_vs_models[bname] = {}
                for mname, mcell in (("A1_real", T.IMAGE), ("Bt_no_image", T.BT)):
                    if not tbl_5.has(mcell):
                        continue
                    n1_vs_models[bname][f"{mname}_vs_{bname}"] = {
                        sname: {
                            m: paired_contrast_summary(
                                tbl_5.values(m, mcell, "stripped"),
                                tbl_0.values(m, bcell, "stripped"),
                                groups,
                                metric=m,
                                n_boot=n_boot,
                                n_perm=n_perm,
                                perm_batch=perm_batch,
                                rng_boot=copy.deepcopy(rng_boot),
                                rng_perm=copy.deepcopy(rng_perm),
                                mask=smask,
                            )
                            for m in PRIMARIES
                        }
                        for sname, smask in (
                            ("overall", None),
                            ("normal", mask_norm),
                            ("abnormal", mask_abn),
                        )
                    }

            # Template-collapse rates (using SHA-256 of the R-split template; zero raw text!)
            collapse: dict[str, Any] = {}
            tmpl_meta: dict[str, Any] = {}
            tmpl_cell = n1_cells["normal_template"]
            if "normal_template" in present_n1 and tbl_0.has_gen(tmpl_cell):
                tmpl_outs = tbl_0.outputs(tmpl_cell)
                first_tmpl = str(tmpl_outs[0, 0])
                tmpl_sha = _sha256_norm(first_tmpl)
                tmpl_meta = {
                    "template_sha256": tmpl_sha,
                    "template_words": len(L.normalize_ws(first_tmpl).split()),
                }
                # Read R-split frequency metadata from n1_summary.json if available
                for e in by_track.get("N1", []):
                    if e["condition"] == "normal_template":
                        ns_path = runs_dir / e["gen_run"] / "n1_summary.json"
                        if ns_path.is_file():
                            ns = json.loads(ns_path.read_text(encoding="utf-8"))
                            tmpl_meta.update(ns.get("normal_template_r", {}))
                for label, tbl_obj, cell in (
                    ("A1_real", tbl_5, T.IMAGE),
                    ("A1_no_image", tbl_5, T.NO_IMAGE),
                    ("A1_medoid", tbl_5, T.MEDOID),
                    ("A1_black", tbl_5, cell_black),
                    ("A1_flipped", tbl_5, cell_flip),
                    ("Bt_no_image", tbl_5, T.BT),
                    ("base_real", tbl_0, base_real),
                    ("base_no_image", tbl_0, base_noimg),
                ):
                    if tbl_obj.has_gen(cell):
                        collapse[label] = {
                            "overall": _template_collapse_rate(
                                tbl_obj.outputs(cell),
                                tmpl_sha,
                                groups,
                                n_boot=n_boot,
                                rng_boot=copy.deepcopy(rng_boot),
                            ),
                            "normal": _template_collapse_rate(
                                tbl_obj.outputs(cell),
                                tmpl_sha,
                                groups,
                                n_boot=n_boot,
                                rng_boot=copy.deepcopy(rng_boot),
                                mask=mask_norm,
                            ),
                            "abnormal": _template_collapse_rate(
                                tbl_obj.outputs(cell),
                                tmpl_sha,
                                groups,
                                n_boot=n_boot,
                                rng_boot=copy.deepcopy(rng_boot),
                                mask=mask_abn,
                            ),
                        }

            # Exact copy rate vs Findings / Lead-1 Findings (tests TA's copying hypothesis)
            exact_copy: dict[str, Any] = {}
            for bname in ("copy_findings", "lead1_findings"):
                bcell = n1_cells[bname]
                if bname in present_n1 and tbl_0.has_gen(bcell):
                    b_texts = [str(tbl_0.outputs(bcell)[i, 0]) for i in range(cases.n)]
                    exact_copy[bname] = {}
                    for label, tbl_obj, cell in (
                        ("A1_real", tbl_5, T.IMAGE),
                        ("Bt_no_image", tbl_5, T.BT),
                        ("base_real", tbl_0, base_real),
                    ):
                        if tbl_obj.has_gen(cell):
                            exact_copy[bname][label] = _exact_match_rate(
                                tbl_obj.outputs(cell),
                                b_texts,
                                groups,
                                n_boot=n_boot,
                                rng_boot=copy.deepcopy(rng_boot),
                            )

            result["N1_text_baselines"] = {
                "summaries": n1_summaries,
                "vs_trained_models": n1_vs_models,
                "normal_template_meta": tmpl_meta,
                "template_collapse_rates": collapse,
                "exact_copy_rates": exact_copy,
            }

        safe = _json_safe(result)
        (folder / "tier1_eval_result.json").write_text(
            json.dumps(safe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (folder / "tier1_eval_report.md").write_text(render_markdown_report(safe), encoding="utf-8")
        runs.write_sources(folder, list(dict.fromkeys(sources)))
        runs.set_status(folder, runs.DONE)
        print(f"tier1 analysis DONE: analysis/{aid}", flush=True)
    except BaseException as exc:
        runs.set_status(folder, f"failed: {type(exc).__name__}: {exc}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}"


def _fmt_signed(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.{digits}f}"


def _fmt_pct(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "n/a"
    return f"{100.0 * v:.{digits}f}%"


def _fmt_ci(ci: Sequence[float] | None, digits: int = 4, pct: bool = False) -> str:
    if not ci or len(ci) != 2 or ci[0] is None or ci[1] is None:
        return "n/a"
    if pct:
        return f"[{100.0 * ci[0]:.2f}%, {100.0 * ci[1]:.2f}%]"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def render_markdown_report(res: Mapping[str, Any]) -> str:
    """Render a concise, D-143-safe Markdown report (numbers & hashes only; zero Open-i text)."""
    lines = [
        f"# Tier-1 Exploratory Follow-Up Analysis (`{res['analysis_id']}`)",
        "",
        f"> **Exploratory notice:** {res['exploratory_notice']}",
        "",
        f"- **Main Stage-T anchor:** `{res['t_from']}` | **Stage-V:** `{res.get('v_from')}`",
        f"- **Tier-1 driver(s):** `{', '.join(res['driver_ids'])}`",
        f"- **Test set:** `N = {res['n_test_cases']}` (`G = {res['n_d037_groups']}` D-037 groups; "
        f"`{res['n_normal']}` normal / `{res['n_abnormal']}` abnormal); "
        f"`{res['n_boot']}` cluster bootstraps, `{res['n_perm']}` group sign-flip permutations.",
        "",
    ]

    if "N8_black_image" in res:
        n8 = res["N8_black_image"]
        lines += ["## 1. N8 — All-Black Image Pass (Sim et al. 2025 Comparability)", ""]
        lines += [
            "| Condition (`stripped`) | ROUGE-L F1 | RadGraph-XL Partial | GREEN Sig. Errors |",
            "|---|---:|---:|---:|",
        ]
        for label, block in (
            ("A1 `real` (anchor)", res["main_anchors"].get("A1_real")),
            ("A1 `black` (N8)", n8["summary_stripped"]),
            ("A1 `medoid` (anchor)", res["main_anchors"].get("A1_medoid")),
            ("A1 `no_image` (anchor)", res["main_anchors"].get("A1_no_image")),
            ("Bt `no_image` (anchor)", res["main_anchors"].get("Bt_no_image")),
        ):
            if not block:
                continue
            ms = block["metrics"]
            lines.append(
                f"| {label} | {_fmt(ms['rougeL_f1']['mean'])} | "
                f"{_fmt(ms['radgraph_partial']['mean'])} | {_fmt(ms['green_sig_count']['mean'])} |"
            )
        lines += [
            "",
            "| Contrast (`stripped`, + = 1st better) | Metric | Mean Δ | 95% D-037 CI | Perm `p` |",
            "|---|---|---:|---:|---:|",
        ]
        for cname, cblock in n8["contrasts"]["stripped"].items():
            for m in PRIMARIES:
                s = cblock[m]
                lines.append(
                    f"| `{cname}` | `{m}` | {_fmt_signed(s['mean'])} "
                    f"| {_fmt_ci(s['ci95'])} | {_fmt(s['p'])} |"
                )
        lines.append("")

    if "N3a_zero_shot_base" in res:
        n3a = res["N3a_zero_shot_base"]
        lines += [
            "## 2. N3a — Zero-Shot Untuned `Qwen2.5-VL-3B-Instruct` (Before vs After SFT)",
            "",
        ]
        lines += [
            "| Base Condition (`stripped`) | ROUGE-L | RadGraph | GREEN Sig | Cap % | Words |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, block in n3a["summaries_stripped"].items():
            ms = block["metrics"]
            tel = block.get("telemetry", {})
            cap_pct = _fmt_pct(tel.get("cap_hit_rate"))
            lines.append(
                f"| `{k}` | {_fmt(ms['rougeL_f1']['mean'])} "
                f"| {_fmt(ms['radgraph_partial']['mean'])} "
                f"| {_fmt(ms['green_sig_count']['mean'])} "
                f"| {cap_pct} | {_fmt(tel.get('mean_words'), 1)} |"
            )
        lines += [
            "",
            "| Base Contrast (`stripped`) | Metric | Mean Δ | 95% D-037 CI | Perm `p` |",
            "|---|---|---:|---:|---:|",
        ]
        for cname, cblock in n3a["contrasts"]["stripped"].items():
            for m in PRIMARIES:
                s = cblock[m]
                lines.append(
                    f"| `{cname}` | `{m}` | {_fmt_signed(s['mean'])} "
                    f"| {_fmt_ci(s['ci95'])} | {_fmt(s['p'])} |"
                )
        lines.append("")

    if "N5_horizontal_flip" in res:
        n5 = res["N5_horizontal_flip"]
        p = n5["d119_primary_whole_word"]
        hl = p["headline_5seed"]
        nf = n5["d073_noise_floor"]
        nf_label = nf.get("branch", nf.get("status"))
        lines += [
            "## 3. N5 — Test-Time Horizontal-Flip Laterality Probe (`D-109`/`D-119`/`D-122`)",
            "",
        ]
        lines += [
            f"- **Primary classifier (`whole_word_left_right_D119`):** "
            f"`{p['n_ref_single_side']}` ref single-side test cases "
            f"(`{p['n_ref_left']}` left, `{p['n_ref_right']}` right); "
            f"`{p['n_eligible_cases_any_seed']}` eligible cases across "
            f"`{p['n_eligible_d037_groups']}` D-037 groups; "
            f"`{p['n_non_lateral_control_groups']}` non-lateral D-037 control groups.",
            f"- **5-seed headline swap rate (case-unit):** `{_fmt(hl['seed_averaged_swap_rate'])}` "
            f"(any-side-changed: `{_fmt(hl['seed_averaged_side_changed_any_rate'])}`; "
            f"any-seed swapped cases: `{hl['any_seed_swapped_cases']}`; "
            f"descriptive ≥3/5 majority: `{hl['majority_ge3_swapped_cases_descriptive']}`).",
            f"- **Non-lateral control seed-averaged any-change rate:** "
            f"`{_fmt(hl['non_lateral_control_seed_avg_change_rate'])}`.",
            f"- **D-073 noise floor:** `{nf_label}` "
            f"(diffs: `{nf.get('total_diffs')}` / `{nf.get('total_seed_pairs')}`).",
            "",
            "| Seed | Elig `n` | Kept | Swapped | Both | Drop | "
            "Swap Rate (Wilson 95%) | Ctrl Chg | Newcombe 95% CI |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in p["per_seed"]:
            cats = row["categories"]
            sr = row["swap_rate"]
            cr = row["non_lateral_control_any_change"]
            nw_str = _fmt_ci(row["swap_minus_control_newcombe_ci95"], pct=True)
            lines.append(
                f"| `{row['seed']}` | {row['n_eligible']} | {cats['kept']} | {cats['swapped']} | "
                f"{cats['both']} | {cats['dropped']} | "
                f"{_fmt_pct(sr['rate'])} {_fmt_ci(sr['wilson_ci95'], pct=True)} | "
                f"{_fmt_pct(cr['rate'])} | {nw_str} |"
            )
        lines += [
            "",
            "| Subset (`A1 real` vs `A1 flipped`) | Metric | Mean Δ | 95% D-037 CI | Perm `p` |",
            "|---|---|---:|---:|---:|",
        ]
        for sname, sblock in n5["real_vs_flipped_metrics"].items():
            for m in (*PRIMARIES, GREEN_LOCATION_COL):
                s = sblock[m]
                lines.append(
                    f"| `{sname}` | `{m}` | {_fmt_signed(s['mean'])} "
                    f"| {_fmt_ci(s['ci95'])} | {_fmt(s['p'])} |"
                )
        lines.append("")

    if "N1_text_baselines" in res:
        n1 = res["N1_text_baselines"]
        lines += [
            "## 4. N1 — Free Text Baselines (`copy_findings`, `lead1_findings`, `normal_template`)",
            "",
        ]
        lines += [
            "| Baseline / Stratum (`stripped`) | ROUGE-L | RadGraph-XL | GREEN Sig | GREEN Score |",
            "|---|---:|---:|---:|---:|",
        ]
        for bname, bblock in n1["summaries"].items():
            for sname in ("overall_stripped", "normal", "abnormal"):
                ms = bblock[sname]["metrics"]
                slabel = sname.replace("_stripped", "")
                lines.append(
                    f"| `{bname}` ({slabel}) | {_fmt(ms['rougeL_f1']['mean'])} "
                    f"| {_fmt(ms['radgraph_partial']['mean'])} "
                    f"| {_fmt(ms['green_sig_count']['mean'])} "
                    f"| {_fmt(ms['green_score']['mean'])} |"
                )
        if n1.get("template_collapse_rates"):
            tmeta = n1.get("normal_template_meta", {})
            tsha = str(tmeta.get("template_sha256", ""))[:16]
            lines += [
                "",
                f"- **R-split `normal_template` SHA-256:** `{tsha}...` "
                f"(R count `{tmeta.get('r_count')}` / `{tmeta.get('r_total')}`, "
                f"share `{_fmt(tmeta.get('r_share'))}`).",
                "",
                f"| Arm | Template-Collapse Overall | Normal (`n={res['n_normal']}`) "
                f"| Abnormal (`n={res['n_abnormal']}`) |",
                "|---|---:|---:|---:|",
            ]
            for arm_lbl, cblock in n1["template_collapse_rates"].items():
                ov_pct = _fmt_pct(cblock["overall"]["rate"])
                no_pct = _fmt_pct(cblock["normal"]["rate"])
                ab_pct = _fmt_pct(cblock["abnormal"]["rate"])
                lines.append(f"| `{arm_lbl}` | {ov_pct} | {no_pct} | {ab_pct} |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.analysis.tier1", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--t-from", default="main-mgent-20261211-115922")
    p.add_argument("--v-from", default="main-mgenv-20261210-010525")
    p.add_argument(
        "--driver-from",
        nargs="+",
        required=True,
        help="one or more finished tier1-driver-* analysis IDs",
    )
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--n-perm", type=int, default=None)
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)

    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    folder = analyze_tier1(
        cfg,
        root,
        t_from=a.t_from,
        v_from=a.v_from,
        driver_ids=a.driver_from,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
