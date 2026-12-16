"""Ablation A27 (frontal + lateral two-view arm): CPU statistical analysis & report (D-252).

Reads a completed A27 Stage-T evaluation job (``a27-evalt-*``) and the completed Main Stage-T
evaluation job (``main-mgent-*``) plus frozen ``split-v1`` (N = 962, G = 729 D-037 groups).

Readouts (``planning/ablations.md`` §A27; ``planning/analysis_plan.md`` §16; exploratory):
1. **A27 real vs Main Bt** (seed-paired on exact N = 962 test cases, G = 729 groups).
2. **A27 real vs Main frontal-only A1 real** (seed-paired on exact N = 962 test cases).
3. **A27 Type (i): A27 real vs A27 no_image** (descriptive, reported with D-240 withholding
   caveats; no medoid triad per D-252).
4. **Three cuts reported side-by-side** (for both ``stripped`` primary and ``raw`` XXXX forms):
   - ``all``: full test set (N = 962, split-v1 unchanged);
   - ``two_view``: cases with lateral view (``has_lateral == True``, ~92%);
   - ``one_view``: frontal-only cases (``has_lateral == False``, ~8%, descriptive).

Statistical estimators (exploratory; ablation seeds never merge into main tables, D-088):
- Primary decider (D-128): two-sided exact 252-split unpaired permutation p on the 5 + 5 seed
  means, Holm-3 adjusted across the 3 primaries (``rougeL_f1``, ``radgraph_partial``,
  ``green_sig_count``).
- Secondary seed-paired (D-128): paired-t 95% CI on the 5 seed-paired differences.
- Case-level D-037 cluster-bootstrap paired contrast (``vlsft.stats.contrast.paired_contrast``:
  10,000 draws, 100,000 group sign-flip permutations, 95% percentile CI, studentized + percentile
  TOST vs +/- delta, D-209 degenerate guard, BUG-FIR-19 G >= 2 cluster guard).
- Secondary metrics (13 RadEval metrics, BH q = 0.10 exploratory) on ``all`` and ``two_view``.

    python -m vlsft.analysis.a27 --server-root "$JOB_ROOT" \\
        --a27-eval <a27-evalt-...> --main-t main-mgent-20261211-115922
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import a27_eval, main_gen, manifest, paths, runs, seeds
from vlsft import model as M
from vlsft import train as T
from vlsft.aft_analysis import exact_252, paired_t
from vlsft.analysis import bh as BH
from vlsft.analysis import table as TAB
from vlsft.analysis.main import DEFAULT_SECONDARIES
from vlsft.analysis.typei import PERM_BATCH, seed_averaged
from vlsft.stats.contrast import paired_contrast
from vlsft.stats.multiplicity import TOST_METHODS, holm

REPO = Path(__file__).resolve().parents[3]
log = logging.getLogger("analysis.a27")
PHASE = "a27"
ARM = "A27"
PRIMARIES = TAB.PRIMARIES
FORMS = ("stripped", "raw")
A27_REAL: TAB.Cell = ("A27", "real", None)
A27_NOIMG: TAB.Cell = ("A27", "no_image", None)
MAIN_A1_REAL: TAB.Cell = TAB.IMAGE
MAIN_BT: TAB.Cell = TAB.BT

CONTRASTS: tuple[tuple[str, str, TAB.Cell, TAB.Cell], ...] = (
    ("A27_real_vs_Bt", "Two-view A27 real vs Main Bt (text-only)", A27_REAL, MAIN_BT),
    (
        "A27_real_vs_A1_real",
        "Two-view A27 real vs Main frontal-only A1 real",
        A27_REAL,
        MAIN_A1_REAL,
    ),
    (
        "A27_type_i",
        "A27 Type (i): A27 real vs A27 no_image (descriptive, D-240)",
        A27_REAL,
        A27_NOIMG,
    ),
)


class A27AnalysisError(RuntimeError):
    """An A27 analysis input is missing, unfinished, or misaligned."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def extract_has_lateral(table: TAB.Table) -> np.ndarray:
    """Derive boolean ``has_lateral`` per test case from A27 ``real`` schema-v2 generation rows.

    Asserts 100% agreement across all 5 seeds so a corrupted or single-view generation file fails
    closed instead of silently misclassifying strata.
    """
    gen_rows = table.gen_rows(A27_REAL)
    n_cases, n_seeds = gen_rows.shape
    out = np.zeros(n_cases, dtype=bool)
    for i in range(n_cases):
        seen: set[bool] = set()
        for j in range(n_seeds):
            r = gen_rows[i, j]
            if r is None:
                raise A27AnalysisError(
                    f"case {table.cases.ids[i]} seed {table.seeds[j]}: missing A27 real gen row"
                )
            if "n_views" in r:
                nv = int(r["n_views"])
                if nv not in (1, 2):
                    raise A27AnalysisError(f"case {table.cases.ids[i]}: unexpected n_views={nv}")
                seen.add(nv == 2)
            elif "lateral_image_id" in r:
                seen.add(r["lateral_image_id"] is not None)
            else:
                raise A27AnalysisError(
                    f"case {table.cases.ids[i]}: A27 real row lacks n_views/lateral_image_id"
                )
        if len(seen) != 1:
            raise A27AnalysisError(
                f"case {table.cases.ids[i]}: has_lateral disagrees across A27 seeds"
            )
        out[i] = seen.pop()
    return out


def _cell_summary(
    table: TAB.Table,
    cell: TAB.Cell,
    mask: np.ndarray,
    form: str,
    metrics: Sequence[str] = PRIMARIES,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metrics:
        vals = table.values(m, cell, form)[mask]
        per_seed = [
            float(np.nanmean(vals[:, j])) if np.isfinite(vals[:, j]).any() else math.nan
            for j in range(vals.shape[1])
        ]
        arr = np.asarray(per_seed, dtype=float)
        n_missing = int((~np.isfinite(vals)).sum())
        out[m] = {
            "mean": float(np.nanmean(arr)) if np.isfinite(arr).any() else math.nan,
            "sd": float(np.nanstd(arr, ddof=1)) if np.isfinite(arr).sum() >= 2 else math.nan,
            "per_seed": per_seed,
            "n_missing": n_missing,
            "n_total": int(vals.size),
        }
    return out


def _perm_batch(n_perm: int) -> int:
    """Largest divisor of ``n_perm`` <= ``PERM_BATCH`` (matches ``aft_analysis.py``)."""
    if n_perm <= 0:
        raise A27AnalysisError(f"n_perm must be positive, got {n_perm}")
    if n_perm <= PERM_BATCH:
        return n_perm
    if n_perm % PERM_BATCH == 0:
        return PERM_BATCH
    for b in range(PERM_BATCH, 0, -1):
        if n_perm % b == 0:
            return b
    return 1


def _analyze_contrast(
    table: TAB.Table,
    image: TAB.Cell,
    comparator: TAB.Cell,
    mask: np.ndarray,
    *,
    form: str,
    margins: Mapping[str, float],
    strict_margins: Mapping[str, float],
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
) -> dict[str, Any]:
    groups_all = table.cases.group[mask]
    n_cases_cut = int(mask.sum())
    n_groups_cut = len(np.unique(groups_all)) if n_cases_cut else 0

    per_metric: dict[str, Any] = {}
    raw_p252: list[float] = []
    dbar_all: dict[str, np.ndarray] = {}
    zeros_all: dict[str, np.ndarray] = {}
    margins_all: dict[str, float] = {}
    trusted_map: dict[str, bool] = {}

    for m in PRIMARIES:
        a_raw = table.values(m, image, form)[mask]
        b_raw = table.values(m, comparator, form)[mask]
        delta_mat = TAB.oriented_delta(table, m, image, comparator, form)[mask]
        ok = TAB.complete_cases(a_raw, b_raw)
        n_ok = int(ok.sum())
        ok_groups = groups_all[ok]
        n_ok_groups = len(np.unique(ok_groups)) if n_ok else 0

        if n_ok == 0:
            per_metric[m] = {
                "n_complete": 0,
                "n_groups": 0,
                "insufficient_groups": True,
                "p_exact_252": math.nan,
                "cluster_contrast": None,
            }
            raw_p252.append(1.0)
            dbar_all[m] = np.zeros(n_cases_cut, dtype=float)
            zeros_all[m] = np.zeros(n_cases_cut, dtype=float)
            margins_all[m] = float(margins[m])
            trusted_map[m] = False
            continue

        a_ok, b_ok, d_ok = a_raw[ok], b_raw[ok], delta_mat[ok]
        # Orient per-seed means so positive difference = image side better
        if m in TAB.LOWER_IS_BETTER:
            seed_a = (-a_ok).mean(axis=0)
            seed_b = (-b_ok).mean(axis=0)
        else:
            seed_a = a_ok.mean(axis=0)
            seed_b = b_ok.mean(axis=0)
        seed_diff = d_ok.mean(axis=0)

        p252 = exact_252(seed_a, seed_b)
        pt = paired_t(seed_diff, level=0.95)
        raw_p252.append(p252)

        dbar = seed_averaged(delta_mat)
        assessable = n_ok_groups >= 2
        entry: dict[str, Any] = {
            "n_complete": n_ok,
            "n_dropped": n_cases_cut - n_ok,
            "n_groups": n_ok_groups,
            "mean_delta": float(np.nanmean(dbar)),
            "per_seed_delta": [float(x) for x in seed_diff],
            "p_exact_252": p252,
            "paired_t_ci95": pt,
            "delta_margin": float(margins[m]),
            "strict_margin": float(strict_margins[m]),
            "insufficient_groups": not assessable,
            "cluster_contrast": None,
        }
        dbar_all[m] = dbar if assessable else np.zeros(n_cases_cut, dtype=float)
        zeros_all[m] = np.zeros(n_cases_cut, dtype=float)
        margins_all[m] = float(margins[m])
        trusted_map[m] = assessable
        per_metric[m] = entry

    # Keep Holm family size fixed at 3 (SAP §8): untrusted primaries enter with trusted=False
    if n_groups_cut >= 2 and any(trusted_map.values()):
        pc_res = paired_contrast(
            dbar_all,
            zeros_all,
            clusters=groups_all,
            margins=margins_all,
            alpha=0.05,
            ci_level=0.95,
            ci_method="percentile",
            tost_methods=TOST_METHODS,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=_perm_batch(n_perm),
            rng_boot=rng_boot,
            rng_perm=rng_perm,
            trusted=trusted_map,
        )
        for m, row in pc_res.rows.items():
            if not trusted_map[m]:
                continue
            ci95 = [float(row.ci[0]), float(row.ci[1])]
            tost_stud = [
                float(row.tost_interval["studentized"][0]),
                float(row.tost_interval["studentized"][1]),
            ]
            tost_perc = [
                float(row.tost_interval["percentile"][0]),
                float(row.tost_interval["percentile"][1]),
            ]
            within_delta = row.tost_verdict == "equivalent"
            per_metric[m]["cluster_contrast"] = {
                "mean": float(row.mean_delta),
                "ci95": ci95,
                "p_sign_flip": float(row.p_perm),
                "p_sign_flip_mc_se": float(row.p_perm_mc_se),
                "p_sign_flip_holm": float(row.p_holm_adjusted),
                "degenerate": bool(row.degenerate),
                "tost_level": float(row.tost_level),
                "tost_verdict": row.tost_verdict,
                "tost_studentized": tost_stud,
                "tost_percentile": tost_perc,
                "tost_p_studentized": float(row.tost_p["studentized"]),
                "tost_p_percentile": float(row.tost_p["percentile"]),
                "within_delta_tost": within_delta,
            }

    trusted_list = [trusted_map[m] for m in PRIMARIES]
    holm_input = [p if ok else 1.0 for p, ok in zip(raw_p252, trusted_list, strict=True)]
    holm_res = holm(holm_input, alpha=0.05, method="holm", trusted=trusted_list)
    for idx_m, m in enumerate(PRIMARIES):
        p_adj = float(holm_res.adjusted[idx_m])
        rej = bool(holm_res.rejected[idx_m])
        per_metric[m]["p_exact_252_holm"] = p_adj
        per_metric[m]["holm_rejected_005"] = rej
        cc = per_metric[m].get("cluster_contrast")
        if per_metric[m].get("insufficient_groups"):
            verdict = "descriptive_only (<2 groups)"
        elif rej:
            direction = "better" if per_metric[m]["mean_delta"] > 0 else "worse"
            verdict = f"differed ({direction}; Holm p={p_adj:.4g})"
        elif cc and cc.get("within_delta_tost"):
            verdict = f"equivalent within +/-{margins[m]} (exploratory TOST)"
        else:
            verdict = "undetermined (neither diff nor < delta)"
        per_metric[m]["exploratory_verdict"] = verdict

    return {
        "n_cases_cut": n_cases_cut,
        "n_groups_cut": n_groups_cut,
        "primaries": per_metric,
    }


def _secondary_family(
    table: TAB.Table,
    image: TAB.Cell,
    comparator: TAB.Cell,
    mask: np.ndarray,
    *,
    form: str,
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
) -> dict[str, Any]:
    """Exploratory BH q = 0.10 over available secondary metrics (D-079)."""
    groups_all = table.cases.group[mask]
    tested: list[str] = []
    rows: dict[str, Any] = {}
    dbar_map: dict[str, np.ndarray] = {}
    zeros_map: dict[str, np.ndarray] = {}
    margins_map: dict[str, float] = {}
    meta_counts: dict[str, tuple[int, int]] = {}

    for m in DEFAULT_SECONDARIES:
        a = table.values(m, image, form)[mask]
        b = table.values(m, comparator, form)[mask]
        ok = TAB.complete_cases(a, b)
        n_ok = int(ok.sum())
        ok_groups = groups_all[ok]
        n_g = len(np.unique(ok_groups)) if n_ok else 0
        if n_ok < 2 or n_g < 2:
            rows[m] = {"n_complete": n_ok, "n_groups": n_g, "skipped": True}
            continue
        delta_mat = TAB.oriented_delta(table, m, image, comparator, form)[mask]
        dbar = seed_averaged(delta_mat)
        dbar_map[m] = dbar
        zeros_map[m] = np.zeros_like(dbar)
        margins_map[m] = 0.01
        meta_counts[m] = (n_ok, n_g)
        tested.append(m)

    if tested:
        pc_res = paired_contrast(
            dbar_map,
            zeros_map,
            clusters=groups_all,
            margins=margins_map,
            alpha=0.05,
            ci_level=0.95,
            ci_method="percentile",
            tost_methods=TOST_METHODS,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=_perm_batch(n_perm),
            rng_boot=rng_boot,
            rng_perm=rng_perm,
        )
        p_vals: list[float] = []
        for m in tested:
            row = pc_res.rows[m]
            n_ok, n_g = meta_counts[m]
            rows[m] = {
                "n_complete": n_ok,
                "n_groups": n_g,
                "mean_delta": float(row.mean_delta),
                "ci95": [float(row.ci[0]), float(row.ci[1])],
                "p_sign_flip": float(row.p_perm),
            }
            p_vals.append(float(row.p_perm))
        b = BH.bh(p_vals, q=0.10)
        for j, m in enumerate(tested):
            rows[m]["bh_adjusted"] = float(b["adjusted"][j])
            rows[m]["bh_rejected_q10"] = bool(b["rejected"][j])
    return {
        "n_tested": len(tested),
        "n_rejected_q10": sum(1 for m in tested if rows[m].get("bh_rejected_q10")),
        "metrics": rows,
    }


def analyze_table(
    table: TAB.Table,
    *,
    margins: Mapping[str, float],
    strict_margins: Mapping[str, float],
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    a27_models: Sequence[Mapping[str, Any]] = (),
    include_secondaries: bool = True,
) -> dict[str, Any]:
    """Run all A27 contrasts across all 3 cuts (all / two_view / one_view) and both forms."""
    has_lat = extract_has_lateral(table)
    cuts: dict[str, np.ndarray] = {
        "all": np.ones(table.cases.n, dtype=bool),
        "two_view": has_lat,
        "one_view": ~has_lat,
    }
    cut_counts = {
        name: {
            "n_cases": int(mask.sum()),
            "share": float(mask.mean()),
            "n_groups": len(np.unique(table.cases.group[mask])) if mask.any() else 0,
            "n_normal": int(table.cases.label_normal[mask].sum()),
        }
        for name, mask in cuts.items()
    }

    req_cells = (A27_REAL, A27_NOIMG, MAIN_A1_REAL, MAIN_BT)
    missing_primary = [c for c in req_cells if not table.has(c, "stripped")]
    if missing_primary:
        raise A27AnalysisError(
            f"primary form 'stripped' is missing required cells: {missing_primary}"
        )

    by_form: dict[str, Any] = {}
    form_boot_rngs = rng_boot.spawn(len(FORMS))
    form_perm_rngs = rng_perm.spawn(len(FORMS))
    for form, f_boot, f_perm in zip(FORMS, form_boot_rngs, form_perm_rngs, strict=True):
        if not all(table.has(c, form) for c in req_cells):
            continue
        form_res: dict[str, Any] = {"cuts": {}}
        cut_boot_rngs = f_boot.spawn(len(cuts))
        cut_perm_rngs = f_perm.spawn(len(cuts))
        for (cut_name, mask), c_boot, c_perm in zip(
            cuts.items(), cut_boot_rngs, cut_perm_rngs, strict=True
        ):
            cells = {
                "A27_real": _cell_summary(table, A27_REAL, mask, form),
                "A27_no_image": _cell_summary(table, A27_NOIMG, mask, form),
                "Main_A1_real": _cell_summary(table, MAIN_A1_REAL, mask, form),
                "Main_Bt": _cell_summary(table, MAIN_BT, mask, form),
            }
            contrasts_out: dict[str, Any] = {}
            con_boot_rngs = c_boot.spawn(len(CONTRASTS))
            con_perm_rngs = c_perm.spawn(len(CONTRASTS))
            for (cname, label, img_c, cmp_c), k_boot, k_perm in zip(
                CONTRASTS, con_boot_rngs, con_perm_rngs, strict=True
            ):
                p_boot, s_boot = k_boot.spawn(2)
                p_perm, s_perm = k_perm.spawn(2)
                res = _analyze_contrast(
                    table,
                    img_c,
                    cmp_c,
                    mask,
                    form=form,
                    margins=margins,
                    strict_margins=strict_margins,
                    n_boot=n_boot,
                    n_perm=n_perm,
                    rng_boot=p_boot,
                    rng_perm=p_perm,
                )
                res["label"] = label
                if include_secondaries and form == "stripped" and cut_name in ("all", "two_view"):
                    res["secondaries"] = _secondary_family(
                        table,
                        img_c,
                        cmp_c,
                        mask,
                        form=form,
                        n_boot=n_boot,
                        n_perm=n_perm,
                        rng_boot=s_boot,
                        rng_perm=s_perm,
                    )
                contrasts_out[cname] = res
            form_res["cuts"][cut_name] = {"cells": cells, "contrasts": contrasts_out}
        by_form[form] = form_res

    return {
        "ablation": "A27 (D-252): Frontal + Lateral Two-View Arm",
        "exploratory_note": (
            "Exploratory ablation under analysis_plan.md §16; ablation seeds never merge into "
            "main confirmatory tables (D-088). Main A1 LoRA LR (2e-4) reused and disclosed (D-252)."
        ),
        "n_test": table.cases.n,
        "n_groups": table.cases.n_groups,
        "seeds": list(table.seeds),
        "cut_counts": cut_counts,
        "a27_models": list(a27_models),
        "forms": by_form,
    }


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{float(v):.{digits}f}"


def _fmt_signed(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{float(v):+.{digits}f}"


def render_report(result: Mapping[str, Any], *, analysis_id: str) -> str:
    """Render ADHD-friendly Markdown report for A27 two-view ablation."""
    cc = result["cut_counts"]
    lines = [
        f"# Ablation A27 Report — Frontal + Lateral Two-View Arm (`{analysis_id}`)",
        "",
        "> **Exploratory Status (`D-088`, `D-252`, `analysis_plan.md §16`):** "
        "Ablation seeds never merge into main confirmatory tables. Main `A1` LoRA LR (`2e-4`) "
        "was reused on two-view inputs (disclosed: if two-view underperforms, a mistuned LR is "
        "one possible cause). `A27` Type (i) has no medoid triad and measures image withholding "
        "(breakage/token-structure shift included, `D-240`), not content-specific visual reliance.",
        "",
        "## 1. Test Cohort & View Stratum Breakdown (`split-v1` unchanged)",
        "",
        "| Cut | Cases (`N`) | Share | D-037 Groups (`G`) | Normal (`n`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("all", "two_view", "one_view"):
        c = cc[name]
        lines.append(
            f"| `{name}` | {c['n_cases']} | {100 * c['share']:.1f}% | "
            f"{c['n_groups']} | {c['n_normal']} |"
        )
    if result.get("a27_models"):
        lines += [
            "",
            "## 2. A27 Checkpoint Picks (`D-031`, Lowest F5 Validation NLL)",
            "",
            "| Seed | Picked Checkpoint | Best Epoch | Best V NLL | Train Run |",
            "|---:|---|---:|---:|---|",
        ]
        for m in result["a27_models"]:
            lines.append(
                f"| `{m['seed']}` | `{m['checkpoint']}` | {m['best_epoch']:g} | "
                f"{_fmt(m['best_loss'], 5)} | `{m['train_run']}` |"
            )

    for form in FORMS:
        if form not in result["forms"]:
            continue
        lines += ["", f"## 3. Results — Form: `{form}`"]
        for cut_name in ("all", "two_view", "one_view"):
            cut = result["forms"][form]["cuts"][cut_name]
            cinfo = cc[cut_name]
            lines += [
                "",
                f"### Cut `{cut_name}` (`N = {cinfo['n_cases']}`, `G = {cinfo['n_groups']}`)",
                "",
                (
                    "| Arm / Condition | ROUGE-L F1 (mean +/- SD) "
                    "| RadGraph-XL Partial | GREEN Sig. Errors |"
                ),
                "|---|---:|---:|---:|",
            ]
            for label, key in (
                ("A27 `real` (two-view)", "A27_real"),
                ("A27 `no_image`", "A27_no_image"),
                ("Main A1 `real` (frontal-only)", "Main_A1_real"),
                ("Main Bt `no_image` (text-only)", "Main_Bt"),
            ):
                cell = cut["cells"][key]
                rl = cell["rougeL_f1"]
                rg = cell["radgraph_partial"]
                gr = cell["green_sig_count"]
                lines.append(
                    f"| {label} | {_fmt(rl['mean'])} +/- {_fmt(rl['sd'])} | "
                    f"{_fmt(rg['mean'])} +/- {_fmt(rg['sd'])} | "
                    f"{_fmt(gr['mean'])} +/- {_fmt(gr['sd'])} |"
                )
            lines += [
                "",
                (
                    "| Contrast | Metric | Mean Δ (+ better) | D-128 `p_252` (Holm) "
                    "| Paired-t 95% CI | D-037 Cluster 95% CI (`p_flip`) | Exploratory Verdict |"
                ),
                "|---|---|---:|---:|---|---|---|",
            ]
            for cname, _, _, _ in CONTRASTS:
                cres = cut["contrasts"][cname]
                for m in PRIMARIES:
                    pm = cres["primaries"][m]
                    pt = pm.get("paired_t_ci95")
                    pt_s = f"[{_fmt_signed(pt['low'])}, {_fmt_signed(pt['high'])}]" if pt else "n/a"
                    cl = pm.get("cluster_contrast")
                    cl_s = (
                        f"[{_fmt_signed(cl['ci95'][0])}, {_fmt_signed(cl['ci95'][1])}] "
                        f"(`p={_fmt(cl['p_sign_flip'], 4)}`)"
                        if cl
                        else "n/a"
                    )
                    p252 = _fmt(pm.get("p_exact_252"), 4)
                    pholm = _fmt(pm.get("p_exact_252_holm"), 4)
                    lines.append(
                        f"| `{cname}` | `{m}` | **{_fmt_signed(pm.get('mean_delta'))}** | "
                        f"{p252} ({pholm}) | "
                        f"{pt_s} | {cl_s} | {pm.get('exploratory_verdict', 'n/a')} |"
                    )
            sec_lines = []
            for cname, _, _, _ in CONTRASTS:
                cres = cut["contrasts"][cname]
                if "secondaries" in cres:
                    sec = cres["secondaries"]
                    sec_lines.append(
                        f"- *{cname} secondaries (`BH q=0.10`):* "
                        f"**{sec['n_rejected_q10']} / {sec['n_tested']}** rejected."
                    )
            if sec_lines:
                lines.append("")
                lines.extend(sec_lines)
    return "\n".join(lines) + "\n"


def run_a27_analysis(
    cfg: Any,
    root: Path,
    *,
    a27_eval_id: str,
    main_t_id: str,
    n_boot: int | None = None,
    n_perm: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Load A27 + Main Stage-T score tables, run all A27 statistics, and write analysis folder."""
    a27_path = root / "analysis" / a27_eval_id / "a27_eval_result.json"
    main_path = root / "analysis" / main_t_id / "main_gen_result.json"
    if not a27_path.is_file():
        raise A27AnalysisError(f"missing A27 eval record: {a27_path}")
    if not main_path.is_file():
        raise A27AnalysisError(f"missing Main Stage-T record: {main_path}")
    a27_rec = json.loads(a27_path.read_text(encoding="utf-8"))
    main_rec = json.loads(main_path.read_text(encoding="utf-8"))

    a27_scores = a27_eval.select_a27_score_runs(a27_rec, view="pick", require_complete=True)
    main_a1_scores = main_gen.select_score_runs(
        main_rec, view="pick", arm="A1", condition="real", exclude_d055=True, require_complete=True
    )
    main_bt_scores = main_gen.select_score_runs(
        main_rec,
        view="pick",
        arm="Bt",
        condition="no_image",
        exclude_d055=True,
        require_complete=True,
    )
    all_score_ids = list(dict.fromkeys([*a27_scores, *main_a1_scores, *main_bt_scores]))

    split_dir = M.frozen_split(cfg, root)
    main_seeds = [int(s) for s in cfg.get("seeds.main")]
    table = TAB.load(
        root / "runs",
        split_dir,
        all_score_ids,
        main_seeds,
        primary_form="stripped",
        slices=TAB.TEST_SLICES,
        require_done=True,
    )

    margins = cfg.get("analysis.margins.primary")
    strict_margins = cfg.get("analysis.margins.strict_tier")
    nb = int(n_boot if n_boot is not None else cfg.get("stats.bootstrap_resamples"))
    np_ = int(n_perm if n_perm is not None else cfg.get("stats.permutation_resamples"))
    rng_boot = seeds.stream(cfg, "bootstrap", "a27_ablation")
    rng_perm = seeds.stream(cfg, "permutation", "a27_ablation")

    aid = runs.build_analysis_id(phase=PHASE, what="analysis")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": cfg.get("frozen.split")["sha256"]},
            determinism="SeedSequence(bootstrap/a27_ablation, permutation/a27_ablation)",
        )
        result = analyze_table(
            table,
            margins=margins,
            strict_margins=strict_margins,
            n_boot=nb,
            n_perm=np_,
            rng_boot=rng_boot,
            rng_perm=rng_perm,
            a27_models=a27_rec.get("models", []),
        )
        result["analysis_id"] = aid
        result["a27_eval_id"] = a27_eval_id
        result["main_t_id"] = main_t_id
        result["score_runs"] = all_score_ids

        (folder / "a27_analysis_result.json").write_text(
            json.dumps(_json_safe(result), indent=2) + "\n", encoding="utf-8"
        )
        report = render_report(result, analysis_id=aid)
        (folder / "a27_analysis_report.md").write_text(report, encoding="utf-8")
        runs.write_sources(folder, [a27_eval_id, main_t_id, *all_score_ids])
        runs.set_status(folder, runs.DONE)
    except BaseException as exc:
        runs.set_status(folder, f"failed: {type(exc).__name__}: {exc}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.analysis.a27", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--a27-eval", required=True, help="Completed a27-evalt-* analysis ID")
    p.add_argument(
        "--main-t",
        default="main-mgent-20261211-115922",
        help="Completed Main Stage-T analysis ID",
    )
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--n-perm", type=int, default=None)
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    root = paths.resolve_server_root(cfg, a.server_root)
    folder, _ = run_a27_analysis(
        cfg,
        root,
        a27_eval_id=a.a27_eval,
        main_t_id=a.main_t,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
    )
    print(f"A27 analysis done: {folder}", flush=True)
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
