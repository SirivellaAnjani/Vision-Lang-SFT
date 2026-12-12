"""Official Stage-T final statistical analysis driver (plan ``planning/analysis_plan.md`` v1.3).

Runs strictly on CPU (zero torch imports) reading archived Stage-T generation/scoring runs,
``split-v1/{split.csv,references.jsonl}``, donor maps, Stage-T/V ``vlsft.nll`` outputs, and the
D-255 linear probe. Writes ``final_analysis_result.json`` and ``final_analysis_report.md`` under
``analysis/main-final-<timestamp>/``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft import frozen, main_gen, manifest, paths, runs, seeds
from vlsft.analysis import (
    agreement as AGR,
)
from vlsft.analysis import (
    bh as BH,
)
from vlsft.analysis import (
    labels as L,
)
from vlsft.analysis import (
    malformed as MAL,
)
from vlsft.analysis import (
    mismatch as MM,
)
from vlsft.analysis import (
    table as T,
)
from vlsft.analysis import (
    typei as TI,
)
from vlsft.analysis import (
    typeii as TII,
)
from vlsft.analysis import (
    views as V,
)
from vlsft.config import Config, load_config
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

REPO = Path(__file__).resolve().parents[3]
PRIMARIES = T.PRIMARIES
DEFAULT_SECONDARIES = (
    "bertscore_f1",
    "radeval_bertscore",
    "radgraph_simple",
    "radgraph_complete",
    "radgraph_relation_f1",
    "chexbert_acc_all",
    "chexbert_acc_top5",
    "ratescore",
    "srrbert",
    "green_score",
    "green_insig_count",
    "green_matched",
    "green_total_count",
)
D285_EPS_GRID: Mapping[str, tuple[float, ...]] = {
    "rougeL_f1": (0.0, 0.0025, 0.005, 0.01),
    "radgraph_partial": (0.0, 0.0025, 0.005, 0.01),
    "green_sig_count": (0.0, 1.0),
}
T_CRIT_D129 = float(sps.t.ppf(0.975, 4) * math.sqrt(1.0 + 1.0 / 5.0))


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


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def _rouge_l_f1_tokens(ref: str, hyp: str) -> float:
    """Exact token-level LCS ROUGE-L F1 (alphanumeric lowercase tokens; pure stdlib)."""
    r = re.findall(r"[a-z0-9]+", (ref or "").lower())
    h = re.findall(r"[a-z0-9]+", (hyp or "").lower())
    if not r or not h:
        return 0.0
    if len(r) < len(h):
        a, b = r, h
    else:
        a, b = h, r
    prev = [0] * (len(a) + 1)
    for tok in b:
        cur = [0] * (len(a) + 1)
        for i, at in enumerate(a, 1):
            cur[i] = (
                prev[i - 1] + 1 if tok == at else (prev[i] if prev[i] >= cur[i - 1] else cur[i - 1])
            )
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(h)
    rec = lcs / len(r)
    return 2.0 * prec * rec / (prec + rec)


def _group_boot_and_flip(
    vals: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
) -> dict[str, Any]:
    ok = np.isfinite(vals)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return {
            "n": n_ok,
            "n_groups": int(np.unique(groups[ok]).size) if n_ok else 0,
            "mean": float(vals[ok][0]) if n_ok == 1 else None,
            "ci95": None,
            "ci90": None,
            "se": None,
            "p": None,
            "p_mc_se": None,
            "insufficient_groups": True,
        }
    x = vals[ok]
    g = groups[ok]
    sums = cluster_sums(x, None, g)
    keep = sums.N[:, 0] > 0
    n_groups = int(keep.sum())
    if n_groups < 2:
        return {
            "n": n_ok,
            "n_groups": n_groups,
            "mean": float(x.mean()),
            "ci95": None,
            "ci90": None,
            "se": None,
            "p": None,
            "p_mc_se": None,
            "insufficient_groups": True,
        }
    idx = draw_indices(copy.deepcopy(rng_boot), sums.n_clusters, n_boot)
    dr = bootstrap_draws(sums, idx)
    rstar = dr.rstar[:, 0]
    fin = rstar[np.isfinite(rstar)]
    se = float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
    if np.ptp(x) <= 1e-12 * max(1.0, float(np.abs(x).max())):
        return {
            "n": n_ok,
            "n_groups": n_groups,
            "mean": float(x[0]),
            "se": 0.0,
            "detectable_2p8_se": 0.0,
            "ci95": [float(x[0]), float(x[0])],
            "ci90": [float(x[0]), float(x[0])],
            "p": 1.0,
            "p_mc_se": 0.0,
            "degenerate": True,
        }
    pr = group_sign_flip(sums.S[keep, 0], n_ok, n_perm, copy.deepcopy(rng_perm), batch=perm_batch)
    return {
        "n": n_ok,
        "n_groups": n_groups,
        "mean": float(dr.m_hat[0]),
        "se": se,
        "detectable_2p8_se": 2.8 * se,
        "ci95": list(percentile_interval(fin, 0.95)) if fin.size else None,
        "ci90": list(percentile_interval(fin, 0.90)) if fin.size else None,
        "p": pr.p,
        "p_mc_se": pr.mc_se,
        "degenerate": False,
    }


def _product_weight_boot(
    vals: np.ndarray,
    groups: np.ndarray,
    donors_a: np.ndarray,
    donors_b: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Owen & Eckles (2012) product-weight two-factor bootstrap (recipient group x donor pair)."""
    ok = np.isfinite(vals)
    if int(ok.sum()) < 2:
        return {"n": int(ok.sum()), "ci95": None, "se": None}
    x = vals[ok]
    _, g_inv = np.unique(groups[ok], return_inverse=True)
    G = int(g_inv.max()) + 1
    d_keys = np.array(
        [f"{a}|{b}" for a, b in zip(donors_a[ok], donors_b[ok], strict=True)], dtype=object
    )
    _, d_inv = np.unique(d_keys, return_inverse=True)
    D = int(d_inv.max()) + 1
    if G < 2 or D < 2:
        return {
            "n": int(ok.sum()),
            "n_recipient_groups": G,
            "n_donor_pairs": D,
            "se": None,
            "ci95": None,
            "ci90": None,
            "insufficient_groups": True,
        }
    rng_local = copy.deepcopy(rng)
    draws = np.empty(n_boot, dtype=float)
    # Exponential(1) Bayesian/product weights (mean 1, var 1) per factor -> product weight w_g * w_d
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        wg = rng_local.exponential(1.0, size=(m, G))
        wd = rng_local.exponential(1.0, size=(m, D))
        w = wg[:, g_inv] * wd[:, d_inv]
        draws[start : start + m] = (w @ x) / w.sum(axis=1)
    return {
        "n": int(ok.sum()),
        "n_recipient_groups": G,
        "n_donor_pairs": D,
        "se": float(np.std(draws, ddof=1)),
        "ci95": list(percentile_interval(draws, 0.95)),
        "ci90": list(percentile_interval(draws, 0.90)),
    }


def _token_gap_ols(
    y: np.ndarray,
    tok_gap: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """D-255 §7.12 OLS of y on token gap (opp - same), with D-037-group bootstrap 95% CI."""
    ok = np.isfinite(y) & np.isfinite(tok_gap)
    if int(ok.sum()) < 5:
        return {"n": int(ok.sum()), "slope": None, "intercept": None}
    yy, xx, gg = y[ok], tok_gap[ok], groups[ok]
    q05, q95 = float(np.quantile(xx, 0.05)), float(np.quantile(xx, 0.95))
    zero_in_90 = q05 <= 0.0 <= q95

    def _fit(w: np.ndarray) -> tuple[float, float]:
        ws = float(w.sum())
        mx = float((w @ xx) / ws)
        my = float((w @ yy) / ws)
        dx = xx - mx
        vx = float((w @ (dx * dx)) / ws)
        if vx <= 1e-12:
            return float("nan"), my
        slope = float((w @ (dx * (yy - my))) / (ws * vx))
        return slope, my - slope * mx

    slope_hat, int_hat = _fit(np.ones(len(yy)))
    _, inv = np.unique(gg, return_inverse=True)
    G = int(inv.max()) + 1
    if G < 2:
        return {
            "n": int(ok.sum()),
            "n_groups": G,
            "mean_token_gap": float(xx.mean()),
            "token_gap_q05_q95": [q05, q95],
            "zero_within_central_90": zero_in_90,
            "slope": slope_hat,
            "slope_ci95": None,
            "intercept": int_hat if zero_in_90 else "not estimable without extrapolation",
            "intercept_ci95": None,
            "insufficient_groups": True,
        }
    idx = draw_indices(copy.deepcopy(rng), G, n_boot)
    slopes = np.empty(n_boot, dtype=float)
    ints = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        wg = np.bincount(idx[b], minlength=G).astype(float)
        slopes[b], ints[b] = _fit(wg[inv])
    s_fin = slopes[np.isfinite(slopes)]
    i_fin = ints[np.isfinite(ints)]
    return {
        "n": int(ok.sum()),
        "mean_token_gap": float(xx.mean()),
        "token_gap_q05_q95": [q05, q95],
        "zero_within_central_90": zero_in_90,
        "slope": slope_hat,
        "slope_ci95": list(percentile_interval(s_fin, 0.95)) if s_fin.size else None,
        "intercept": int_hat if zero_in_90 else "not estimable without extrapolation",
        "intercept_ci95": list(percentile_interval(i_fin, 0.95))
        if (zero_in_90 and i_fin.size)
        else None,
    }


def _d055_analysis(
    runs_dir: Path,
    split_folder: Path,
    rec: Mapping[str, Any],
    table_pick: T.Table,
    cfg: Config,
    *,
    n_boot: int,
    rng_boot: np.random.Generator,
) -> dict[str, Any] | None:
    """D-281 §14b descriptive sensitivity check for A1 s1000 mlr=1e-4."""
    score_by_gen = {
        str(x["gen_run"]): str(x["score_run"])
        for x in rec.get("scores", [])
        if x.get("result") == "done" and x.get("gen_run") and x.get("score_run")
    }
    d055_sids = [
        score_by_gen[str(g["gen_run"])]
        for g in rec.get("gens", [])
        if bool(g.get("is_d055")) and g.get("gen_run") in score_by_gen
    ]
    if not d055_sids:
        return None
    tab = T.load(runs_dir, split_folder, d055_sids, [1000], primary_form="stripped")
    margins = dict(cfg.get("analysis.margins.primary"))
    groups = table_pick.cases.group
    out: dict[str, Any] = {"score_runs": d055_sids, "forms": {}}
    mal_d055 = MAL.malformed(tab, T.NO_IMAGE)
    out["malformed_no_image"] = MAL.counts(mal_d055, [1000])
    idx_shared = draw_indices(copy.deepcopy(rng_boot), table_pick.cases.n_groups, n_boot)
    for form in ("stripped", "raw"):
        f_out: dict[str, Any] = {}
        for m in PRIMARIES:
            d_main = T.oriented_delta(table_pick, m, T.IMAGE, T.NO_IMAGE, form)
            ok_main = T.complete_cases(d_main)
            seed_d = d_main[ok_main].mean(axis=0)
            mu_d, sd_d = float(seed_d.mean()), float(seed_d.std(ddof=1))
            pi_d = [mu_d - T_CRIT_D129 * sd_d, mu_d + T_CRIT_D129 * sd_d]

            a_main = table_pick.values(m, T.IMAGE, form)
            ok_a = T.complete_cases(a_main)
            seed_a = a_main[ok_a].mean(axis=0)
            mu_a, sd_a = float(seed_a.mean()), float(seed_a.std(ddof=1))
            pi_a = [mu_a - T_CRIT_D129 * sd_a, mu_a + T_CRIT_D129 * sd_a]

            d_d = T.oriented_delta(tab, m, T.IMAGE, T.NO_IMAGE, form)[:, 0]
            a_d = tab.values(m, T.IMAGE, form)[:, 0]
            ok_d = np.isfinite(d_d)
            val_d = float(d_d[ok_d].mean())
            val_a = float(a_d[np.isfinite(a_d)].mean())

            # Non-gating D-043 paired-case cluster bootstrap vs seed-mate A1-s1000
            d_s1000 = d_main[:, 0]
            ok_pair = ok_d & np.isfinite(d_s1000)
            diff_pair = np.where(ok_pair, d_d - d_s1000, np.nan)
            sums_p = cluster_sums(diff_pair, None, groups)
            dr_p = bootstrap_draws(sums_p, idx_shared)
            ci_vs_s1000 = list(percentile_interval(dr_p.rstar[:, 0], 0.95))

            cm_cw = MAL.contribution(
                d_d[:, None],
                mal_d055["malformed"],
                groups,
                idx_shared,
                significant_models=False,
            )
            outside_pi = val_d < pi_d[0] or val_d > pi_d[1]
            gt_delta = abs(val_d - mu_d) > float(margins[m])
            f_out[m] = {
                "n_complete": int(ok_d.sum()),
                "d055_delta": val_d,
                "main_delta_mean": mu_d,
                "main_delta_sd": sd_d,
                "main_delta_per_seed": [float(x) for x in seed_d],
                "d129_pi95_delta": pi_d,
                "d055_real_mean": val_a,
                "main_real_mean": mu_a,
                "d129_pi95_real": pi_a,
                "vs_s1000_diff": float(dr_p.m_hat[0]),
                "vs_s1000_ci95": ci_vs_s1000,
                "malformed_decomp": cm_cw,
                "outside_pi": outside_pi,
                "abs_diff_gt_delta": gt_delta,
                "flagged_sensitive": bool(outside_pi and gt_delta),
            }
        out["forms"][form] = f_out
    return out


def _d255_readouts(
    root: Path,
    table_pick: T.Table,
    rec: Mapping[str, Any],
    refs: Mapping[str, str],
    cfg: Config,
    *,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
) -> dict[str, Any]:
    """D-255 §7.8-§7.12: exact D-039 normal-recipient P2, P3 (dlogP), P1 ROUGE-L DSP, and probe."""
    cases = table_pick.cases
    groups = cases.group
    norm_mask = cases.label_normal
    abn_mask = ~norm_mask
    n_cases = cases.n
    seed_list = list(table_pick.seeds)

    rng_placebo = seeds.stream(cfg, "ir_analysis", "placebo")
    rng_p1 = seeds.stream(cfg, "ir_analysis", "perm_p1")
    rng_p2 = seeds.stream(cfg, "ir_analysis", "perm_p2")
    rng_p3 = seeds.stream(cfg, "ir_analysis", "perm_p3")
    rng_bm = seeds.stream(cfg, "ir_analysis", "boot_main")
    rng_bd = seeds.stream(cfg, "ir_analysis", "boot_donor")
    rng_pw = seeds.stream(cfg, "ir_analysis", "boot_pw")

    out_real = table_pick.outputs(T.IMAGE)
    out_opp = table_pick.outputs(T.DONOR_OPP)
    out_same = table_pick.outputs(T.DONOR_SAME)
    out_med = table_pick.outputs(T.MEDOID) if table_pick.has_gen(T.MEDOID) else None

    don_opp = MM.donor_clusters(table_pick, T.DONOR_OPP)
    don_same = MM.donor_clusters(table_pick, T.DONOR_SAME)

    c_opp = 1.0 - L.identical(out_real, out_opp)
    c_same = 1.0 - L.identical(out_real, out_same)
    c_med = (1.0 - L.identical(out_real, out_med)) if out_med is not None else None

    # --- P2: swap-specificity ---
    p2_case = (c_opp - c_same).mean(axis=1)
    p2_norm_vals = np.where(norm_mask, p2_case, np.nan)
    p2_primary = _group_boot_and_flip(
        p2_norm_vals,
        groups,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_bm,
        rng_perm=rng_p2,
    )
    p2_pw = _product_weight_boot(p2_norm_vals, groups, don_opp, don_same, n_boot=n_boot, rng=rng_pw)
    c_opp_norm_k = int(np.nansum(c_opp[norm_mask]))
    c_opp_norm_n = int(np.isfinite(c_opp[norm_mask]).sum())
    c_same_norm_k = int(np.nansum(c_same[norm_mask]))
    c_same_norm_n = int(np.isfinite(c_same[norm_mask]).sum())

    # Clean-pair masks (D-255 §7.12, using frozen split-v1 D-102 mesh_stratum):
    # - P1: clean_normal recipient + abnormal_ref opposite-label donor (excludes "unknown")
    # - P2/P3: same plus clean_normal same-label donor
    mesh_by_cid = {cid: cases.mesh_stratum[i] for i, cid in enumerate(cases.ids)}
    clean_p1 = np.array(
        [
            bool(
                norm_mask[i]
                and cases.mesh_stratum[i] == "clean_normal"
                and mesh_by_cid.get(str(don_opp[i]), "") == "abnormal_ref"
            )
            for i in range(n_cases)
        ],
        dtype=bool,
    )
    clean_p2_p3 = np.array(
        [
            bool(clean_p1[i] and mesh_by_cid.get(str(don_same[i]), "") == "clean_normal")
            for i in range(n_cases)
        ],
        dtype=bool,
    )
    p2_clean = _group_boot_and_flip(
        np.where(clean_p2_p3, p2_case, np.nan),
        groups,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_bm,
        rng_perm=rng_p2,
    )

    p2_dict: dict[str, Any] = {
        "n_normal": int(norm_mask.sum()),
        "n_abnormal": int(abn_mask.sum()),
        "primary_normal": p2_primary,
        "product_weight_normal": p2_pw,
        "c_opp_normal": {
            "rate": c_opp_norm_k / c_opp_norm_n,
            "wilson95": _wilson_ci(c_opp_norm_k, c_opp_norm_n),
            "per_seed": [float(np.nanmean(c_opp[norm_mask, j])) for j in range(len(seed_list))],
        },
        "c_same_normal": {
            "rate": c_same_norm_k / c_same_norm_n,
            "wilson95": _wilson_ci(c_same_norm_k, c_same_norm_n),
            "per_seed": [float(np.nanmean(c_same[norm_mask, j])) for j in range(len(seed_list))],
        },
        "c_medoid_normal": (float(np.nanmean(c_med[norm_mask])) if c_med is not None else None),
        "per_seed_diff_normal": [
            float(np.nanmean((c_opp - c_same)[norm_mask, j])) for j in range(len(seed_list))
        ],
        "abnormal_supporting": {
            "c_opp": float(np.nanmean(c_opp[abn_mask])),
            "c_same": float(np.nanmean(c_same[abn_mask])),
            "diff": float(np.nanmean((c_opp - c_same)[abn_mask])),
        },
        "clean_pair_normal": p2_clean,
    }

    # --- P3: Teacher-forced dlogP (from main-nll-A1-s*-T-*) ---
    runs_dir = root / "runs"
    nll_t: dict[str, dict[int, dict[str, tuple[float, int]]]] = {
        "real": {},
        "opposite_label": {},
        "same_label": {},
    }
    grid_t: dict[str, dict[str, int]] = {"real": {}, "opposite_label": {}, "same_label": {}}
    nll_sources: list[str] = []
    for d in sorted(runs_dir.glob("main-nll-A1-s*-T-*")):
        st_f = d / "STATUS"
        if not (st_f.is_file() and st_f.read_text(encoding="utf-8").strip() == runs.DONE):
            continue
        rm = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
        sd = json.loads((d / "seeds.json").read_text(encoding="utf-8"))
        cond = str(rm.get("input_condition", ""))
        seed = int(sd["run_seed"])
        if cond not in nll_t or seed not in seed_list:
            continue
        nll_sources.append(d.name)
        with (d / "nll.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                nll_t[cond].setdefault(seed, {})[str(row["case_id"])] = (
                    float(row["nll_sum"]),
                    int(row["n_tokens"]),
                )
        if not grid_t[cond] and (d / "grid.csv").is_file():
            with (d / "grid.csv").open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    grid_t[cond][str(row["case_id"])] = int(row["n_image_tokens"])

    p3_dict: dict[str, Any] = {"nll_runs": nll_sources}
    if all(len(nll_t[c]) == len(seed_list) for c in ("real", "opposite_label", "same_label")):

        def _ell(cond: str) -> np.ndarray:
            arr = np.full((n_cases, len(seed_list)), np.nan)
            for j, s in enumerate(seed_list):
                m_s = nll_t[cond][s]
                for i, cid in enumerate(cases.ids):
                    if cid in m_s:
                        ns, nt = m_s[cid]
                        arr[i, j] = -(ns / nt)
            return arr

        ell_a, ell_b, ell_c = _ell("real"), _ell("opposite_label"), _ell("same_label")
        drop_opp = (ell_a - ell_b).mean(axis=1)
        drop_same = (ell_a - ell_c).mean(axis=1)
        spec_p3 = (ell_c - ell_b).mean(axis=1)

        p3_norm_vals = np.where(norm_mask, spec_p3, np.nan)
        p3_primary = _group_boot_and_flip(
            p3_norm_vals,
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p3,
        )
        p3_pw = _product_weight_boot(
            p3_norm_vals, groups, don_opp, don_same, n_boot=n_boot, rng=rng_pw
        )
        p3_drop_opp_norm = _group_boot_and_flip(
            np.where(norm_mask, drop_opp, np.nan),
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p3,
        )
        p3_drop_same_norm = _group_boot_and_flip(
            np.where(norm_mask, drop_same, np.nan),
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p3,
        )
        p3_clean = _group_boot_and_flip(
            np.where(clean_p2_p3, spec_p3, np.nan),
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p3,
        )
        tok_gap = np.array(
            [
                float(grid_t["opposite_label"].get(cid, math.nan))
                - float(grid_t["same_label"].get(cid, math.nan))
                for cid in cases.ids
            ],
            dtype=float,
        )
        p2_dict["token_gap_ols_normal"] = _token_gap_ols(
            p2_norm_vals, tok_gap, groups, n_boot=n_boot, rng=rng_bm
        )
        p3_dict |= {
            "primary_normal": p3_primary,
            "primary_normal_exp": (
                math.exp(p3_primary["mean"]) if p3_primary.get("mean") is not None else None
            ),
            "product_weight_normal": p3_pw,
            "drop_opp_normal": p3_drop_opp_norm,
            "drop_same_normal": p3_drop_same_norm,
            "drop_opp_abnormal_mean": float(np.nanmean(drop_opp[abn_mask])),
            "drop_same_abnormal_mean": float(np.nanmean(drop_same[abn_mask])),
            "spec_abnormal_mean": float(np.nanmean(spec_p3[abn_mask])),
            "per_seed_spec_normal": [
                float(np.nanmean((ell_c - ell_b)[norm_mask, j])) for j in range(len(seed_list))
            ],
            "clean_pair_normal": p3_clean,
            "token_gap_ols_normal": _token_gap_ols(
                p3_norm_vals, tok_gap, groups, n_boot=n_boot, rng=rng_bm
            ),
        }

    # --- P1 ROUGE-L DSP (stdlib LCS; RadGraph-XL P1 runs in Step 2 with envs/score) ---
    abn_indices = [i for i in range(n_cases) if not norm_mask[i]]
    grp_by_cid = {cases.ids[i]: int(cases.group_id[i]) for i in range(n_cases)}
    dsp_rl = np.full(n_cases, np.nan)
    dp_rl = np.full(n_cases, np.nan)
    changed_norm_pairs = 0
    changed_norm_cases = 0
    for i in range(n_cases):
        if not norm_mask[i]:
            continue
        cid = cases.ids[i]
        d_cid = str(don_opp[i])
        d_ref = refs.get(d_cid, "")
        d_ref_norm = L.normalize_ws(d_ref)
        rec_grp = grp_by_cid[cid]
        don_grp = grp_by_cid.get(d_cid, -1)
        pool = [
            cases.ids[k]
            for k in abn_indices
            if cases.ids[k] != d_cid
            and cases.ids[k] != cid
            and grp_by_cid[cases.ids[k]] not in (rec_grp, don_grp)
            and L.normalize_ws(refs.get(cases.ids[k], "")) != d_ref_norm
        ]
        # Draw K=5 placebos per recipient in sorted case order (seeds.ir_analysis/placebo)
        chosen = [pool[idx] for idx in rng_placebo.choice(len(pool), size=5, replace=False)]
        seed_dps = []
        seed_dsps = []
        any_ch = False
        for j in range(len(seed_list)):
            o_r, o_o = str(out_real[i, j]), str(out_opp[i, j])
            if L.normalize_ws(o_r) == L.normalize_ws(o_o):
                seed_dps.append(0.0)
                seed_dsps.append(0.0)
                continue
            any_ch = True
            changed_norm_pairs += 1
            dp = _rouge_l_f1_tokens(d_ref, o_o) - _rouge_l_f1_tokens(d_ref, o_r)
            plac = np.mean(
                [
                    _rouge_l_f1_tokens(refs.get(p_id, ""), o_o)
                    - _rouge_l_f1_tokens(refs.get(p_id, ""), o_r)
                    for p_id in chosen
                ]
            )
            seed_dps.append(dp)
            seed_dsps.append(dp - float(plac))
        if any_ch:
            changed_norm_cases += 1
        dp_rl[i] = float(np.mean(seed_dps))
        dsp_rl[i] = float(np.mean(seed_dsps))

    p1_rl_main = _group_boot_and_flip(
        dsp_rl,
        groups,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_bm,
        rng_perm=rng_p1,
    )
    p1_rl_donor = _group_boot_and_flip(
        dsp_rl,
        don_opp,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_bd,
        rng_perm=rng_p1,
    )
    p1_rl_clean = _group_boot_and_flip(
        np.where(clean_p1, dsp_rl, np.nan),
        groups,
        n_boot=n_boot,
        n_perm=n_perm,
        perm_batch=perm_batch,
        rng_boot=rng_bm,
        rng_perm=rng_p1,
    )

    # Probe summary (if available)
    probe_summary = None
    probe_id = rec.get("probe_run")
    if probe_id:
        p_path = root / "analysis" / str(probe_id) / "probe_result.json"
        if p_path.is_file():
            pdata = json.loads(p_path.read_text(encoding="utf-8"))
            probe_summary = {
                "probe_run": str(probe_id),
                "n_test_groups": pdata.get("n_test_groups"),
                "fits_R": {
                    lbl: {
                        "n_test_pos": pdata["fits"]["R"][lbl]["n_test_pos"],
                        "raw_vit": pdata["fits"]["R"][lbl]["raw_vit"]["auroc"],
                        "base_merger": pdata["fits"]["R"][lbl]["base_merger"]["auroc"],
                        "a1_mean": pdata["fits"]["R"][lbl]["a1_mean"]["auroc_mean"],
                        "a1_ci95": pdata["fits"]["R"][lbl]["a1_mean"]["ci95"],
                        "d129_shift": pdata["fits"]["R"][lbl]["a1_mean"]["d129"]["shift"],
                        "wording": pdata["fits"]["R"][lbl]["a1_mean"]["wording"],
                    }
                    for lbl in pdata.get("evaluated_labels", [])
                },
            }

    return {
        "p1_rougeL_stdlib": {
            "note": (
                "Exact stdlib LCS ROUGE-L DSP; official RadGraph-XL P1 DSP runs in Step 2 "
                "with envs/score"
            ),
            "changed_normal_seed_pairs": changed_norm_pairs,
            "changed_normal_cases": changed_norm_cases,
            "dp_mean_normal": float(np.nanmean(dp_rl)),
            "dsp_group": p1_rl_main,
            "dsp_donor_cluster_ci95": p1_rl_donor.get("ci95"),
            "clean_pair_normal": p1_rl_clean,
        },
        "p2_swap_specificity": p2_dict,
        "p3_teacher_forced_dlogp": p3_dict,
        "probe_summary": probe_summary,
    }


def _d056_v_curve(root: Path, seed_list: Sequence[int]) -> dict[str, Any]:
    runs_dir = root / "runs"
    v_real: dict[tuple[int, bool], dict[str, Any]] = {}
    v_noimg: dict[tuple[int, bool], dict[str, Any]] = {}
    for d in sorted(runs_dir.glob("main-nll-A1-s*-V-*")):
        st_f = d / "STATUS"
        if not (st_f.is_file() and st_f.read_text(encoding="utf-8").strip() == runs.DONE):
            continue
        rm = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
        sd = json.loads((d / "seeds.json").read_text(encoding="utf-8"))
        ns = json.loads((d / "nll_summary.json").read_text(encoding="utf-8"))
        if ns.get("slice") != "V":
            continue
        key = (int(sd["run_seed"]), bool("mlr1e-4" in d.name))
        if rm.get("input_condition") == "real":
            v_real[key] = ns
        elif rm.get("input_condition") == "no_image":
            v_noimg[key] = ns
    steps = [0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600]
    by_step = {}
    if all((s, False) in v_real and (s, False) in v_noimg for s in seed_list):
        for st in steps:
            reals = [float(v_real[(s, False)][f"loss_step{st}"]) for s in seed_list]
            noimgs = [float(v_noimg[(s, False)][f"loss_step{st}"]) for s in seed_list]
            gaps = [ni - r for ni, r in zip(noimgs, reals, strict=True)]
            by_step[str(st)] = {
                "real_mean": float(np.mean(reals)),
                "no_image_mean": float(np.mean(noimgs)),
                "gap_noimg_minus_real_mean": float(np.mean(gaps)),
                "gap_sd": float(np.std(gaps, ddof=1)),
            }
    return {"by_step_main_a1": by_step}


def _subgroup_analysis(
    table_pick: T.Table,
    idx_ti: np.ndarray,
    idx_tii: np.ndarray,
    rng_perm: np.random.Generator,
    *,
    n_perm: int,
    perm_batch: int,
) -> dict[str, Any]:
    """Exploratory subgroups aligned with plan §7.6, D-102, and D-118.

    Tested BH (q = 0.10) strata require >= 2 active D-037 groups; D-102's "unknown"
    (No Indexing) bin, D-118's abnormal multi-case cell, and single-cluster big_group
    are reported descriptively outside BH.
    """
    cases = table_pick.cases
    groups = cases.group
    norm = cases.label_normal
    abn = ~norm
    is_multi = np.array([x == "multi" for x in cases.dup_stratum], dtype=bool)
    is_sing = np.array([x == "singleton" for x in cases.dup_stratum], dtype=bool)
    no_big = ~cases.big_group

    tested_strata: dict[str, np.ndarray] = {
        "label_normal=True": norm,
        "label_normal=False": abn,
    }
    for val in ("clean_normal", "no_acute_coded", "abnormal_ref"):
        m_val = np.array([x == val for x in cases.mesh_stratum], dtype=bool)
        if bool(m_val.any()):
            tested_strata[f"mesh_stratum={val}"] = m_val
    if bool((norm & is_multi).any()):
        tested_strata["normal_multi"] = norm & is_multi
    if bool((norm & is_sing).any()):
        tested_strata["normal_singleton"] = norm & is_sing
    if bool(cases.big_group.any()):
        if bool((norm & is_multi & no_big).any()):
            tested_strata["normal_multi_no_big_group"] = norm & is_multi & no_big
        tested_strata["no_big_group"] = no_big

    descriptive_strata: dict[str, tuple[np.ndarray, str]] = {}
    unk_mask = np.array([x == "unknown" for x in cases.mesh_stratum], dtype=bool)
    if bool(unk_mask.any()):
        descriptive_strata["mesh_stratum=unknown"] = (
            unk_mask,
            "D-102 untested No Indexing bin",
        )
    if bool((abn & is_multi).any()):
        descriptive_strata["abnormal_multi"] = (
            abn & is_multi,
            "D-118 abnormal multi-case cell (counts only)",
        )
    if bool(cases.big_group.any()):
        descriptive_strata["big_group=True"] = (
            cases.big_group,
            "D-118 big_group descriptive only (few/1 D-037 cluster)",
        )
    if bool(is_multi.any()):
        descriptive_strata["dup_stratum=multi"] = (is_multi, "overall multi-case descriptive")
    if bool(is_sing.any()):
        descriptive_strata["dup_stratum=singleton"] = (is_sing, "overall singleton descriptive")

    out: dict[str, Any] = {}
    for cname, cmp_cell, idx in (
        ("type_i", T.NO_IMAGE, idx_ti),
        ("type_ii", T.BT, idx_tii),
    ):
        tested_rows: dict[str, Any] = {}
        desc_rows: dict[str, Any] = {}
        p_keys: list[tuple[str, str]] = []
        p_vals: list[float] = []
        dbars = {
            m: TI.seed_averaged(T.oriented_delta(table_pick, m, T.IMAGE, cmp_cell, "stripped"))
            for m in PRIMARIES
        }
        for sname, mask in tested_strata.items():
            n_cases = int(mask.sum())
            n_grp_mask = int(np.unique(groups[mask]).size) if n_cases else 0
            if n_cases < 10 or n_grp_mask < 2:
                desc_rows[sname] = {
                    "n_cases": n_cases,
                    "n_groups": n_grp_mask,
                    "reason": "below minimum size (need >=10 cases and >=2 D-037 groups)",
                    "metrics": {
                        m: {
                            "n": int(np.isfinite(dbars[m][mask]).sum()),
                            "mean_delta": (
                                float(np.nanmean(dbars[m][mask]))
                                if np.isfinite(dbars[m][mask]).any()
                                else None
                            ),
                        }
                        for m in PRIMARIES
                    },
                }
                continue
            s_out: dict[str, Any] = {"n_cases": n_cases, "n_groups": n_grp_mask}
            for m in PRIMARIES:
                sub = np.where(mask, dbars[m], np.nan)
                fin_mask = np.isfinite(sub)
                n_fin = int(fin_mask.sum())
                n_grp_fin = int(np.unique(groups[fin_mask]).size) if n_fin else 0
                if n_fin < 5 or n_grp_fin < 2:
                    s_out[m] = {
                        "n": n_fin,
                        "n_groups": n_grp_fin,
                        "mean_delta": float(np.nanmean(sub)) if n_fin else None,
                        "untested_reason": "insufficient_groups_or_cases",
                    }
                    continue
                res = V.paired_test(
                    sub, groups, idx, copy.deepcopy(rng_perm), n_perm, batch=perm_batch
                )
                s_out[m] = res
                p_keys.append((sname, m))
                p_vals.append(float(res["p"]))
            tested_rows[sname] = s_out
        if p_vals:
            b = BH.bh(p_vals, 0.10)
            for k_idx, (sname, m) in enumerate(p_keys):
                tested_rows[sname][m]["bh_q10_rejected"] = bool(b["rejected"][k_idx])
                tested_rows[sname][m]["bh_adjusted"] = float(b["adjusted"][k_idx])
        for sname, (mask, reason) in descriptive_strata.items():
            n_cases = int(mask.sum())
            n_grp_mask = int(np.unique(groups[mask]).size) if n_cases else 0
            desc_rows[sname] = {
                "n_cases": n_cases,
                "n_groups": n_grp_mask,
                "reason": reason,
                "metrics": {
                    m: {
                        "n": int(np.isfinite(dbars[m][mask]).sum()),
                        "mean_delta": (
                            float(np.nanmean(dbars[m][mask]))
                            if np.isfinite(dbars[m][mask]).any()
                            else None
                        ),
                    }
                    for m in PRIMARIES
                },
            }
        out[cname] = {"tested_bh_q10": tested_rows, "descriptive_untested": desc_rows}
    return out


def _format_report(res: Mapping[str, Any]) -> str:
    lines = [
        "# Official Stage-T Final Statistical Analysis Report (DRAC Fir)",
        "",
        f"- **Stage-T driver:** `{res['t_from']}` (F6 tag `{res['f6_tag']}`)",
        f"- **Stage-V driver:** `{res['v_from']}`",
        f"- **Test cases:** `N = {res['n_cases']}` (`G = {res['n_groups']}` D-037 groups; "
        f"normal = `{res['n_normal']}`, abnormal = `{res['n_abnormal']}`)",
        f"- **Resamples:** `n_boot = {res['n_boot']}`, `n_perm = {res['n_perm']}` (D-037 groups)",
        "- **Positive-control gate (D-147):** `not yet run (Step 2 GPU job)` — TOST intervals and "
        "p-values below are exact; equivalence certification wording awaits Step 2 D-147.",
        "",
    ]

    def _fmt_f(v: Any, spec: str = "+.5f") -> str:
        return "n/a" if v is None else format(float(v), spec)

    def _fmt_iv(iv: Any, spec: str = "+.4f") -> str:
        if not iv or len(iv) != 2 or iv[0] is None or iv[1] is None:
            return "n/a"
        return f"[{float(iv[0]):{spec}}, {float(iv[1]):{spec}}]"

    def _add_primary_table(title: str, block: Mapping[str, Any]) -> None:
        lines.extend(
            [
                f"## {title}",
                "| Metric | Mean Δ | 95% D-037 CI | `p_models` (Holm) | "
                "`p_proc` (Holm) | TOST CI (stud / perc) | Verdict |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for m in PRIMARIES:
            r = block["metrics"][m]
            tm, pr = r["these_models"], r["procedure"]
            ci = r.get("ci95")
            iv_m = tm.get("tost_interval") or tm.get("tost_pooled_interval") or {}
            iv_s = _fmt_iv(iv_m.get("studentized"))
            iv_p = _fmt_iv(iv_m.get("percentile"))
            w = r.get("wording", {}).get("text", "")
            pm_str = _fmt_f(pr.get("p_mom"), ".4g")
            ph_str = _fmt_f(pr.get("p_holm_adjusted"), ".4g")
            lines.append(
                f"| `{m}` | `{_fmt_f(r.get('mean_delta'))}` | `{_fmt_iv(ci, '+.5f')}` | "
                f"`{_fmt_f(tm.get('p'), '.4g')}` (`{_fmt_f(tm.get('p_holm_adjusted'), '.4g')}`) | "
                f"`{pm_str}` (`{ph_str}`) | `{iv_s}` / `{iv_p}` | {w} |"
            )
        lines.append("")

    _add_primary_table(
        "1. Type (i) — A1 `real` vs A1 `no_image` (Pick `c240`, `stripped`)",
        res["type_i_pick_stripped"],
    )
    _add_primary_table(
        "2. Type (ii) — A1 `real` vs Bt `no_image` (Pick `c240`, `stripped`)",
        res["type_ii_pick_stripped"],
    )
    _add_primary_table(
        "3. Medoid — A1 `real` vs A1 `medoid` (Pick `c240`, `stripped`)",
        res["medoid_pick_stripped"],
    )
    _add_primary_table(
        "4. Mismatched §7.4 — A1 `real` vs A1 `opposite_label` (Pick `c240`, `stripped`)",
        res["mismatched_pick_stripped"],
    )
    _add_primary_table(
        "5. Type (i) Epoch 5 (`c600`, D-238 §14a, `stripped`)", res["type_i_e5_stripped"]
    )
    _add_primary_table(
        "6. Type (ii) Epoch 5 (`c600`, D-238 §14a, `stripped`)", res["type_ii_e5_stripped"]
    )

    # D-255 summary
    ir = res["d255"]
    p2 = ir["p2_swap_specificity"]
    p3 = ir["p3_teacher_forced_dlogp"]
    p1r = ir["p1_rougeL_stdlib"]
    p2m = p2["primary_normal"]
    p2_mean_pp = None if p2m.get("mean") is None else p2m["mean"] * 100
    p2_ci = [x * 100 for x in p2m["ci95"]] if p2m.get("ci95") else None
    c_opp_r = p2["c_opp_normal"]["rate"] * 100
    c_same_r = p2["c_same_normal"]["rate"] * 100
    c_med_r = (p2["c_medoid_normal"] or 0.0) * 100
    lines.extend(
        [
            "## 7. D-255 Image-Reliance Readouts (Exact D-039 Normal Recipients `n = "
            f"{p2['n_normal']}`)",
            f"- **P1 ROUGE-L DSP (stdlib LCS):** `mean = {_fmt_f(p1r['dsp_group'].get('mean'))}`, "
            f"95% D-037 CI `{_fmt_iv(p1r['dsp_group'].get('ci95'), '+.5f')}`, "
            f"`p = {_fmt_f(p1r['dsp_group'].get('p'), '.4g')}` "
            f"(changed pairs=`{p1r['changed_normal_seed_pairs']}`, "
            f"cases=`{p1r['changed_normal_cases']}`)",
            f"- **P2 Swap-Specificity (`c_opp - c_same`):** "
            f"`mean = {_fmt_f(p2_mean_pp, '+.3f')} pp`, "
            f"95% D-037 CI `{_fmt_iv(p2_ci, '+.3f')} pp`, `p = {_fmt_f(p2m.get('p'), '.4g')}` "
            f"(`c_opp={c_opp_r:.2f}%`, `c_same={c_same_r:.2f}%`, `c_medoid={c_med_r:.2f}%`)",
        ]
    )
    if "primary_normal" in p3:
        pm = p3["primary_normal"]
        lines.append(
            f"- **P3 Teacher-Forced dlogP (`ell_same - ell_opp`):** "
            f"`mean = {_fmt_f(pm.get('mean'), '+.6f')}` "
            f"(`e^x = {_fmt_f(p3.get('primary_normal_exp'), '.5f')}`), "
            f"95% D-037 CI `{_fmt_iv(pm.get('ci95'), '+.6f')}`, "
            f"`p = {_fmt_f(pm.get('p'), '.4g')}` "
            f"(`drop_opp = {_fmt_f(p3['drop_opp_normal'].get('mean'), '+.6f')}`, "
            f"`drop_same = {_fmt_f(p3['drop_same_normal'].get('mean'), '+.6f')}`)"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_final_analysis(
    cfg: Config,
    root: Path,
    *,
    t_from: str,
    v_from: str,
    n_boot: int | None = None,
    n_perm: int | None = None,
    perm_batch: int = 5000,
) -> Path:
    runs_dir = root / "runs"
    t_rec = json.loads(
        (root / "analysis" / t_from / "main_gen_result.json").read_text(encoding="utf-8")
    )
    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    refs = T.read_references(split_folder)

    n_b = int(n_boot if n_boot is not None else cfg.get("stats.bootstrap_resamples"))
    n_p = int(n_perm if n_perm is not None else cfg.get("stats.permutation_resamples"))
    alpha = float(cfg.get("analysis.alpha"))
    margins = {m: float(v) for m, v in cfg.get("analysis.margins.primary").items()}
    strict = {m: float(v) for m, v in cfg.get("analysis.margins.strict_tier").items()}
    grids = {m: [float(x) for x in v] for m, v in cfg.get("analysis.margins.grid").items()}
    wc_q = float(cfg.get("analysis.final.worst_case_quantile"))
    eps_val = float(cfg.get("analysis.final.helped_hurt_epsilon"))
    epsilon = dict.fromkeys(PRIMARIES, eps_val)
    seed_list = [int(s) for s in cfg.get("seeds.main")]

    pick_sids = main_gen.select_score_runs(
        t_rec, view="pick", exclude_d055=True, require_complete=True
    )
    e5_sids = main_gen.select_score_runs(t_rec, view="e5", exclude_d055=True, require_complete=True)
    tab_pick = T.load(runs_dir, split_folder, pick_sids, seed_list, primary_form="stripped")
    tab_e5 = T.load(runs_dir, split_folder, e5_sids, seed_list, primary_form="stripped")

    aid = runs.build_analysis_id(phase="main", what="final")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split-v1": str(sp["sha256"])},
            determinism="SeedSequence streams (D-158)",
            extra_meta={"t_from": t_from, "v_from": v_from, "n_boot": n_b, "n_perm": n_p},
        )
        rng_boot_ti = seeds.stream(cfg, "bootstrap", "final_intervals")
        rng_boot_tii = seeds.stream(cfg, "bootstrap", "type_ii")
        rng_boot_mm = seeds.stream(cfg, "bootstrap", "mismatched")
        rng_boot_mmd = seeds.stream(cfg, "bootstrap", "mismatched_donor")
        rng_two_lvl = seeds.stream(cfg, "bootstrap", "two_level")
        rng_perm_conf = seeds.stream(cfg, "permutation", "sign_flip_confirmatory")
        rng_perm_hh = seeds.stream(cfg, "permutation", "helped_hurt")
        rng_perm_mm = seeds.stream(cfg, "permutation", "mismatched_family")

        groups = tab_pick.cases.group
        idx_ti = TI.family_indices(copy.deepcopy(rng_boot_ti), tab_pick.cases.n_groups, n_b)
        idx_tii = TI.family_indices(copy.deepcopy(rng_boot_tii), tab_pick.cases.n_groups, n_b)
        idx_mm = TI.family_indices(copy.deepcopy(rng_boot_mm), tab_pick.cases.n_groups, n_b)

        def _cond_fn(tab: T.Table, cmp_cell: T.Cell, idx: np.ndarray, form: str) -> Any:
            deltas = {m: T.oriented_delta(tab, m, T.IMAGE, cmp_cell, form) for m in PRIMARIES}
            return V.make_entity_condition_fn(
                tab, deltas, tab.cases.group, idx, margins=margins, gate_fn=None, form=form
            )

        ti_pick_s = TI.type_i(
            tab_pick,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_ti),
            rng_perm=copy.deepcopy(rng_perm_conf),
            rng_two_level=copy.deepcopy(rng_two_lvl),
            comparator=T.NO_IMAGE,
            form="stripped",
            condition_fn=_cond_fn(tab_pick, T.NO_IMAGE, idx_ti, "stripped"),
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        ti_pick_r = TI.type_i(
            tab_pick,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_ti),
            rng_perm=copy.deepcopy(rng_perm_conf),
            rng_two_level=copy.deepcopy(rng_two_lvl),
            comparator=T.NO_IMAGE,
            form="raw",
            condition_fn=_cond_fn(tab_pick, T.NO_IMAGE, idx_ti, "raw"),
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        tii_pick_s = TII.type_ii(
            tab_pick,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_tii),
            rng_perm=copy.deepcopy(rng_perm_conf),
            form="stripped",
            condition_fn=_cond_fn(tab_pick, T.BT, idx_tii, "stripped"),
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        tii_pick_r = TII.type_ii(
            tab_pick,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_tii),
            rng_perm=copy.deepcopy(rng_perm_conf),
            form="raw",
            condition_fn=_cond_fn(tab_pick, T.BT, idx_tii, "raw"),
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        med_pick_s = TI.type_i(
            tab_pick,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_ti),
            rng_perm=copy.deepcopy(rng_perm_conf),
            rng_two_level=copy.deepcopy(rng_two_lvl),
            comparator=T.MEDOID,
            form="stripped",
            condition_fn=_cond_fn(tab_pick, T.MEDOID, idx_ti, "stripped"),
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        ent_s = V.entity_mask(tab_pick, T.IMAGE, "stripped")["mask"]
        mm_pick_s = MM.mismatched(
            tab_pick,
            PRIMARIES,
            margins=margins,
            epsilon=epsilon,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_mm),
            rng_donor=copy.deepcopy(rng_boot_mmd),
            rng_perm=copy.deepcopy(rng_perm_mm),
            strict=strict,
            grids=grids,
            perm_batch=perm_batch,
            entity_mask=ent_s,
            worst_case_quantile=wc_q,
        )
        ti_e5_s = TI.type_i(
            tab_e5,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_ti),
            rng_perm=copy.deepcopy(rng_perm_conf),
            rng_two_level=copy.deepcopy(rng_two_lvl),
            comparator=T.NO_IMAGE,
            form="stripped",
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )
        tii_e5_s = TII.type_ii(
            tab_e5,
            PRIMARIES,
            margins=margins,
            strict=strict,
            grids=grids,
            alpha=alpha,
            n_boot=n_b,
            n_perm=n_p,
            rng_boot=copy.deepcopy(rng_boot_tii),
            rng_perm=copy.deepcopy(rng_perm_conf),
            form="stripped",
            perm_batch=perm_batch,
            worst_case_quantile=wc_q,
        )

        # D-238 e5 - pick shift S with D-037-cluster 95% CI
        e5_shift: dict[str, Any] = {}
        for cname, cmp_cell, idx in (("type_i", T.NO_IMAGE, idx_ti), ("type_ii", T.BT, idx_tii)):
            e5_shift[cname] = {}
            for m in PRIMARIES:
                d_pick = TI.seed_averaged(
                    T.oriented_delta(tab_pick, m, T.IMAGE, cmp_cell, "stripped")
                )
                d_e5 = TI.seed_averaged(T.oriented_delta(tab_e5, m, T.IMAGE, cmp_cell, "stripped"))
                diff = d_e5 - d_pick
                e5_shift[cname][m] = V.paired_test(
                    diff, groups, idx, copy.deepcopy(rng_perm_conf), n_p, batch=perm_batch
                )

        # Helped/Hurt (D-127), Sign Agreement (D-244), Malformed (D-240) on Type (i) pick
        same_ti = L.identical(tab_pick.outputs(T.IMAGE), tab_pick.outputs(T.NO_IMAGE))
        deltas_ti = {
            m: T.oriented_delta(tab_pick, m, T.IMAGE, T.NO_IMAGE, "stripped") for m in PRIMARIES
        }
        hh_out: dict[str, Any] = {}
        for m in PRIMARIES:
            per = L.per_seed_labels(deltas_ti[m], same_ti, epsilon[m])
            cons = L.consensus(per, k=3)
            sens_eps = {}
            for ev in D285_EPS_GRID[m]:
                c_ev = L.consensus(L.per_seed_labels(deltas_ti[m], same_ti, ev), k=3)
                sens_eps[str(ev)] = L.table_counts(c_ev, same_ti)
            hh_out[m] = {
                "counts": L.table_counts(cons, same_ti),
                "test": L.helped_hurt_test(
                    cons, groups, copy.deepcopy(rng_perm_hh), n_resamples=n_p, batch=perm_batch
                ),
                "k4_counts": L.table_counts(L.consensus(per, k=4), same_ti),
                "no_opposite_counts": L.table_counts(
                    L.consensus(per, k=3, no_opposite=True), same_ti
                ),
                "eps_grid_counts": sens_eps,
            }
        agr_out = AGR.agreement(deltas_ti, same_ti, epsilon, groups, idx_ti, eps_grid=(0.0,))
        # PR #2 Minor 2: explicit D-285 non-zero epsilon sensitivity pairs on agreement
        agr_eps_sens = {}
        for idx_g, label_g in enumerate(("primary_0", "quarter_delta", "half_delta", "full_delta")):
            e_map = {
                "rougeL_f1": D285_EPS_GRID["rougeL_f1"][idx_g],
                "radgraph_partial": D285_EPS_GRID["radgraph_partial"][idx_g],
                "green_sig_count": 0.0 if idx_g == 0 else 1.0,
            }
            c_map = {
                m: L.consensus(L.per_seed_labels(deltas_ti[m], same_ti, e_map[m]), k=3)
                for m in PRIMARIES
            }
            moved = np.stack([AGR._moved(c_map[m]) for m in PRIMARIES], axis=1).sum(axis=1) >= 2
            changed = np.any(same_ti == 0.0, axis=1)
            agr_eps_sens[label_g] = {
                "eps": e_map,
                "pairs": AGR.pair_rates(c_map, groups, None, moved),
                "single": AGR.single_number(c_map, changed),
            }
        agr_out["d285_explicit_eps_sensitivity"] = agr_eps_sens

        mal_img = MAL.malformed(tab_pick, T.IMAGE)
        mal_noimg = MAL.malformed(tab_pick, T.NO_IMAGE)
        mal_bt = MAL.malformed(tab_pick, T.BT)
        wf_mask = MAL.well_formed_mask(mal_img["malformed"], mal_noimg["malformed"])
        mal_out = {
            "counts": {
                "A1_real": MAL.counts(mal_img, seed_list),
                "A1_no_image": MAL.counts(mal_noimg, seed_list),
                "Bt_no_image": MAL.counts(mal_bt, seed_list),
            },
            "type_i_contribution": {
                m: MAL.contribution(
                    deltas_ti[m],
                    mal_noimg["malformed"],
                    groups,
                    idx_ti,
                    significant_models=bool(ti_pick_s["metrics"][m]["these_models"]["significant"]),
                )
                for m in PRIMARIES
            },
            "well_formed_only_n": int(wf_mask.sum()),
            "well_formed_only_type_i": {
                m: (
                    V.paired_test(
                        np.where(wf_mask, TI.seed_averaged(deltas_ti[m]), np.nan),
                        groups,
                        idx_ti,
                        copy.deepcopy(rng_perm_conf),
                        n_p,
                        batch=perm_batch,
                    )
                    if int(
                        np.unique(
                            groups[wf_mask & np.isfinite(TI.seed_averaged(deltas_ti[m]))]
                        ).size
                    )
                    >= 2
                    else {
                        "n": int((wf_mask & np.isfinite(TI.seed_averaged(deltas_ti[m]))).sum()),
                        "untested_reason": "insufficient_groups (< 2 D-037 groups)",
                    }
                )
                for m in PRIMARIES
            },
            "retention_green": MAL.retention(
                tab_pick, "green_sig_count", [T.IMAGE, T.NO_IMAGE, T.BT], "stripped"
            ),
        }

        # Secondary metrics (D-079 BH q=0.10) + D-241 BERTScore views
        sec_avail = []
        for m in DEFAULT_SECONDARIES:
            ok_sec = (
                T.complete_cases(tab_pick.values(m, T.IMAGE, "stripped"))
                & T.complete_cases(tab_pick.values(m, T.NO_IMAGE, "stripped"))
                & T.complete_cases(tab_pick.values(m, T.BT, "stripped"))
                & T.complete_cases(tab_pick.values(m, T.DONOR_OPP, "stripped"))
            )
            if int(np.unique(groups[ok_sec]).size) >= 2:
                sec_avail.append(m)
        sec_ti = V.secondary_family(
            tab_pick,
            sec_avail,
            T.IMAGE,
            T.NO_IMAGE,
            idx_ti,
            copy.deepcopy(rng_perm_conf),
            n_perm=n_p,
            q=0.10,
            form="stripped",
            batch=perm_batch,
        )
        sec_tii = V.secondary_family(
            tab_pick,
            sec_avail,
            T.IMAGE,
            T.BT,
            idx_tii,
            copy.deepcopy(rng_perm_conf),
            n_perm=n_p,
            q=0.10,
            form="stripped",
            batch=perm_batch,
        )
        sec_mm = V.secondary_family(
            tab_pick,
            sec_avail,
            T.IMAGE,
            T.DONOR_OPP,
            idx_mm,
            copy.deepcopy(rng_perm_mm),
            n_perm=n_p,
            q=0.10,
            form="stripped",
            batch=perm_batch,
        )
        bs_views = {
            "type_i": V.bertscore_views(
                tab_pick,
                T.IMAGE,
                T.NO_IMAGE,
                sec_ti,
                idx_ti,
                copy.deepcopy(rng_perm_conf),
                n_perm=n_p,
                form="stripped",
                batch=perm_batch,
            ),
            "type_ii": V.bertscore_views(
                tab_pick,
                T.IMAGE,
                T.BT,
                sec_tii,
                idx_tii,
                copy.deepcopy(rng_perm_conf),
                n_perm=n_p,
                form="stripped",
                batch=perm_batch,
            ),
        }

        subgroups = _subgroup_analysis(
            tab_pick, idx_ti, idx_tii, rng_perm_conf, n_perm=n_p, perm_batch=perm_batch
        )
        d055 = _d055_analysis(
            runs_dir, split_folder, t_rec, tab_pick, cfg, n_boot=n_b, rng_boot=rng_boot_ti
        )
        d255 = _d255_readouts(
            root, tab_pick, t_rec, refs, cfg, n_boot=n_b, n_perm=n_p, perm_batch=perm_batch
        )
        d056 = _d056_v_curve(root, seed_list)

        result: dict[str, Any] = {
            "t_from": t_from,
            "v_from": v_from,
            "f6_tag": t_rec.get("f6_tag"),
            "n_cases": tab_pick.cases.n,
            "n_groups": tab_pick.cases.n_groups,
            "n_normal": int(tab_pick.cases.label_normal.sum()),
            "n_abnormal": int((~tab_pick.cases.label_normal).sum()),
            "n_boot": n_b,
            "n_perm": n_p,
            "type_i_pick_stripped": ti_pick_s,
            "type_i_pick_raw": ti_pick_r,
            "type_ii_pick_stripped": tii_pick_s,
            "type_ii_pick_raw": tii_pick_r,
            "medoid_pick_stripped": med_pick_s,
            "mismatched_pick_stripped": mm_pick_s,
            "type_i_e5_stripped": ti_e5_s,
            "type_ii_e5_stripped": tii_e5_s,
            "e5_minus_pick_shift": e5_shift,
            "helped_hurt_type_i": hh_out,
            "agreement_type_i": agr_out,
            "malformed": mal_out,
            "secondary_metrics": {"type_i": sec_ti, "type_ii": sec_tii, "mismatched": sec_mm},
            "bertscore_views": bs_views,
            "subgroups": subgroups,
            "d055_sensitivity": d055,
            "d255": d255,
            "d056_v_curve": d056,
        }
        safe = _json_safe(result)
        (folder / "final_analysis_result.json").write_text(
            json.dumps(safe, indent=2) + "\n", encoding="utf-8"
        )
        (folder / "final_analysis_report.md").write_text(_format_report(safe), encoding="utf-8")
        runs.write_sources(
            folder,
            [
                t_from,
                v_from,
                *pick_sids,
                *e5_sids,
                *d255["p3_teacher_forced_dlogp"].get("nll_runs", []),
            ],
        )
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        import logging

        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.analysis.main", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None, help="override server root")
    p.add_argument(
        "--t-from", default="main-mgent-20261211-115922", help="Stage-T main_gen analysis ID"
    )
    p.add_argument(
        "--v-from", default="main-mgenv-20261210-010525", help="Stage-V main_gen analysis ID"
    )
    p.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="override bootstrap resamples (default: config 10000)",
    )
    p.add_argument(
        "--n-perm",
        type=int,
        default=None,
        help="override permutation resamples (default: config 100000)",
    )
    p.add_argument(
        "--perm-batch", type=int, default=5000, help="sign-flip batch size (must divide n-perm)"
    )
    p.add_argument(
        "--out-file", type=Path, default=None, help="write finished analysis folder path here"
    )
    a = p.parse_args(argv)

    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    folder = run_final_analysis(
        cfg,
        root,
        t_from=a.t_from,
        v_from=a.v_from,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
        perm_batch=a.perm_batch,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    print(f"final_analysis done: analysis/{folder.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
