"""Ablation A15 (D-168): CPU-only statistical & clinical analysis of the trained image-only arm.

Reads a completed ``a15-eval-*`` job (``a15_eval_result.json``), the completed main Stage-T job
(``main-mgent-20261211-115922/main_gen_result.json``), frozen ``split-v1`` files,
and (optionally) Open-i parquet ``(uid, MeSH)`` columns for pathology stratification.

Produces ``analysis/a15-analysis-<stamp>/{a15_analysis_result.json, a15_analysis_report.md}``:
1. Per-seed A15 validation NLL curves and D-031 checkpoint selections (pick vs e5).
2. Unimodal triangle means (5-seed mean +/- SD) for A15 pick, A15 e5, A15 opp_donor,
   Normal-Template Floor (N1), Main A1 real (pick & e5), and Main Bt no_image (pick & e5) across
   all 3 primaries + 13 secondaries + GREEN error categories (a)-(f), in both ``stripped``
   (primary, D-091) and ``raw`` (XXXX sensitivity) forms.
3. D-037-clustered (G = 729) paired contrasts (10,000 bootstrap draws, 100,000 sign-flip
   permutations, exact 252-split seed permutation where both arms have 5 seeds):
   - ``A15_pick - normtmpl`` (does image-only beat the trivial modal-impression floor?)
   - ``A1_pick - A15_pick`` and ``Bt_pick - A15_pick`` (value of written Findings over image-only)
   - ``A15_e5 - A15_pick`` (epoch-5 vs lowest val-NLL checkpoint)
   - ``A15_pick - A15_opp_donor`` (patient-specific pixel reading under opposite-label X-ray swap)
4. Template-collapse & diversity diagnostics (exact modal-template match rate, narrow-regex normal
   rate, unique normalized output share, top-1/top-5 concentration, word counts, cap hits, empties).
5. Clinical stratifications: Normal (n=626) vs Abnormal (n=336), D-102 MeSH strata, MeSH pathology
   heads (cardiomegaly, pleural effusion, opacity, pulmonary atelectasis), GREEN categories (a)-(f),
   and opposite-label swap normal<->abnormal flip analysis (mid-p McNemar on >=3/5 consensus).

Zero raw Open-i report text is written to any report or JSON file (D-143 privacy allowlist).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import a15_eval, manifest, runs
from vlsft.analysis import labels as AL
from vlsft.analysis import table as T
from vlsft.data import labels as DL
from vlsft.data import source
from vlsft.data.text import model_input_text
from vlsft.probe import MESH_HEAD_LABELS, OPTIONAL_EFFUSION_LABEL, mesh_heads
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("a15_analysis")
PHASE = a15_eval.PHASE  # "a15"
ARM = a15_eval.ARM  # "A15"
PRIMARIES = T.PRIMARIES  # ("rougeL_f1", "radgraph_partial", "green_sig_count")
SECONDARIES = (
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
GREEN_CATS = tuple(f"green_sig_{x}" for x in "abcdef")
GREEN_CAT_LABELS = {
    "green_sig_a": "(a) false finding",
    "green_sig_b": "(b) omission",
    "green_sig_c": "(c) location/laterality",
    "green_sig_d": "(d) severity",
    "green_sig_e": "(e) comparison",
    "green_sig_f": "(f) length/other",
}
FORMS = ("stripped", "raw")
PATHOLOGY_LABELS = (*MESH_HEAD_LABELS, OPTIONAL_EFFUSION_LABEL)
TOL_252 = 1e-12


class A15AnalysisError(RuntimeError):
    """An A15 analysis input is missing, unfinished, or misaligned."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _orient(metric: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Delta oriented so positive ALWAYS means ``a`` is better than ``b``."""
    return (b - a) if metric in T.LOWER_IS_BETTER else (a - b)


def _exact_252(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Two-sided exact permutation p over all C(n, k) splits of pooled seed means (D-128)."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.size < 2 or ya.size < 2 or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return None
    pool = np.concatenate([xa, ya])
    obs = abs(float(xa.mean()) - float(ya.mean()))
    tol = TOL_252 * max(1.0, float(np.abs(pool).max()))
    n, k = pool.size, xa.size
    hits = total = 0
    for idx in itertools.combinations(range(n), k):
        mask = np.zeros(n, dtype=bool)
        mask[list(idx)] = True
        stat = abs(float(pool[mask].mean()) - float(pool[~mask].mean()))
        if stat >= obs - tol:
            hits += 1
        total += 1
    return float(hits / total) if total else None


def load_mesh_by_uid(cfg: Any, root: Path) -> dict[str, str]:
    """Read only ``(uid, MeSH)`` columns from pinned Open-i parquet shards (zero image decoding)."""
    import pyarrow.parquet as pq

    shard_sha = cfg.get("data.source.shard_sha256")
    local = root / cfg.get("data.source.local_dir")
    source.check_shards(local, shard_sha)
    out: dict[str, str] = {}
    for rel in sorted(shard_sha):
        tbl = pq.read_table(local / rel, columns=["uid", "MeSH"])
        for row in tbl.to_pylist():
            out[str(int(row["uid"]))] = str(row.get("MeSH") or "")
    return out


# ----- 1. Load score & generation tables -----


def _resolve_result_json(root: Path, arg: str, filename: str) -> tuple[Path, dict[str, Any]]:
    p = Path(arg)
    if p.is_file():
        return p.parent, json.loads(p.read_text(encoding="utf-8"))
    folder = p if p.is_dir() else root / "analysis" / arg
    fp = folder / filename
    if not fp.is_file():
        raise A15AnalysisError(f"missing {fp}")
    st = folder / runs.STATUS_FILE
    if st.is_file() and runs.read_status(folder) != runs.DONE:
        raise A15AnalysisError(
            f"{folder.name}: STATUS is {runs.read_status(folder)!r}, expected done"
        )
    return folder, json.loads(fp.read_text(encoding="utf-8"))


def _score_ids_by_seed(
    entries: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    condition: str,
    view: str,
    seeds: Sequence[int],
    aliases: Sequence[Mapping[str, Any]] = (),
) -> dict[int, list[str]]:
    """Map seed -> [score_run_T20, score_run_T10] for a given (arm, condition, view)."""
    by_seed: dict[int, dict[str, str]] = {int(s): {} for s in seeds}
    alias_seeds = {
        int(a["seed"])
        for a in aliases
        if a.get("arm") == arm
        and a.get("view") == view
        and a.get("same_as") == "pick"
        and a.get("condition", condition) == condition
    }
    for e in entries:
        if e.get("arm") != arm or e.get("condition") != condition:
            continue
        seed = int(e["seed"])
        if seed not in by_seed:
            continue
        ev = e.get("view")
        if ev == view or (seed in alias_seeds and ev == "pick"):
            if e.get("result") != "done" or not e.get("score_run"):
                raise A15AnalysisError(
                    f"{arm} s{seed} {view} {condition} {e.get('slice')}: unfinished score entry"
                )
            by_seed[seed][str(e["slice"])] = str(e["score_run"])
    out: dict[int, list[str]] = {}
    for seed in seeds:
        sl_map = by_seed[int(seed)]
        if set(sl_map) != set(T.TEST_SLICES):
            raise A15AnalysisError(
                f"{arm} s{seed} {view} {condition}: have slices {sorted(sl_map)}, "
                f"want {list(T.TEST_SLICES)}"
            )
        out[int(seed)] = [sl_map[sl] for sl in T.TEST_SLICES]
    return out


def _main_score_ids_by_seed(
    main_rec: Mapping[str, Any],
    *,
    arm: str,
    condition: str,
    view: str,  # "pick" | "e5"
    seeds: Sequence[int],
) -> dict[int, list[str]]:
    """Map seed -> [score_run_T20, score_run_T10] from ``main_gen_result.json``."""
    # Map gen_run -> score_run (merge carried_scores + scores as written by main_gen.py)
    score_of: dict[str, str] = {}
    for s in [*main_rec.get("carried_scores", []), *main_rec.get("scores", [])]:
        if s.get("result") == "done" and s.get("score_run"):
            for g in s.get("gen_runs", []) if "gen_runs" in s else [s.get("gen_run")]:
                if g:
                    score_of[str(g)] = str(s["score_run"])

    # Determine each seed's checkpoint for pick and e5 (exclude D-055 sensitivity models)
    ckpts: dict[int, dict[str, str]] = {}
    for m in main_rec.get("models", []):
        if m.get("arm") != arm or m.get("is_d055") or m.get("run_kind") is not None:
            continue
        s = int(m["seed"])
        ckpts[s] = {
            "pick": str(m["checkpoint"]),
            "e5": str(m.get("final_checkpoint", "checkpoint-600")),
        }

    by_seed: dict[int, dict[str, str]] = {int(s): {} for s in seeds}
    gen_entries = main_rec.get("gens", [])
    for g in gen_entries:
        if g.get("arm") != arm or g.get("condition") != condition:
            continue
        if (
            g.get("is_d055")
            or g.get("run_kind") is not None
            or g.get("repeat") is not None
            or g.get("result") != "done"
        ):
            continue
        if "view" in g and g.get("view") not in (None, view):
            continue
        s = int(g["seed"])
        if s not in by_seed or s not in ckpts:
            continue
        want_ckpt = ckpts[s][view]
        if g.get("checkpoint") != want_ckpt:
            continue
        gid = g.get("gen_run")
        if not gid or str(gid) not in score_of:
            raise A15AnalysisError(
                f"main {arm} s{s} {view} {condition} {g.get('slice')}: missing score"
            )
        sl_name = str(g["slice"])
        if sl_name in by_seed[s]:
            raise A15AnalysisError(
                f"main {arm} s{s} {view} {condition} {sl_name}: duplicate matching gen pass"
            )
        by_seed[s][sl_name] = score_of[str(gid)]

    out: dict[int, list[str]] = {}
    for s in seeds:
        sl_map = by_seed[int(s)]
        if set(sl_map) != set(T.TEST_SLICES):
            raise A15AnalysisError(
                f"main {arm} s{s} {view} {condition}: have slices {sorted(sl_map)}, "
                f"want {list(T.TEST_SLICES)}"
            )
        out[int(s)] = [sl_map[sl] for sl in T.TEST_SLICES]
    return out


def load_arm_matrix(
    runs_dir: Path,
    cases: T.Cases,
    seed_to_scores: Mapping[int, Sequence[str]],
    seeds: Sequence[int],
    metrics: Sequence[str],
    forms: Sequence[str] = FORMS,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, list[str]]:
    """Load ``(n_cases, n_seeds)`` score matrices per form and ``(n_cases, n_seeds)`` gen rows.

    Returns ``(scores_by_form[form][metric], gen_rows_obj, all_run_ids)``.
    """
    idx = cases.index()
    n, s_n = cases.n, len(seeds)
    seed_pos = {int(s): j for j, s in enumerate(seeds)}
    scores: dict[str, dict[str, np.ndarray]] = {
        f: {m: np.full((n, s_n), math.nan, dtype=float) for m in metrics} for f in forms
    }
    gens = np.full((n, s_n), None, dtype=object)
    used_runs: list[str] = []

    for seed in seeds:
        j = seed_pos[int(seed)]
        gen_ids: set[str] = set()
        for sid in seed_to_scores[int(seed)]:
            sdir = runs_dir / sid
            if runs.read_status(sdir) != runs.DONE:
                raise A15AnalysisError(f"score run {sid}: STATUS != done")
            used_runs.append(sid)
            for r in _read_jsonl(sdir / "scores.jsonl"):
                cid = str(r.get("case_id", ""))
                if cid not in idx:
                    continue
                i = idx[cid]
                form = str(r.get("form", ""))
                if form in scores:
                    for m in metrics:
                        v = r.get(m)
                        if v is not None and not isinstance(v, bool):
                            scores[form][m][i, j] = float(v)
                if r.get("run_id"):
                    gen_ids.add(str(r["run_id"]))
        for gid in sorted(gen_ids):
            gdir = runs_dir / gid
            if runs.read_status(gdir) != runs.DONE:
                raise A15AnalysisError(f"gen run {gid}: STATUS != done")
            used_runs.append(gid)
            for r in _read_jsonl(gdir / "generations.jsonl"):
                cid = str(r.get("case_id", ""))
                if cid in idx:
                    gens[idx[cid], j] = r
    return scores, gens, sorted(set(used_runs))


def load_normtmpl_vectors(
    runs_dir: Path,
    cases: T.Cases,
    score_run: str,
    metrics: Sequence[str],
    forms: Sequence[str] = FORMS,
) -> dict[str, dict[str, np.ndarray]]:
    """Load ``(n_cases,)`` metric vectors per form from the ``normtmpl`` pairs score run."""
    sdir = runs_dir / score_run
    if runs.read_status(sdir) != runs.DONE:
        raise A15AnalysisError(f"normtmpl score run {score_run}: STATUS != done")
    idx = cases.index()
    out: dict[str, dict[str, np.ndarray]] = {
        f: {m: np.full(cases.n, math.nan, dtype=float) for m in metrics} for f in forms
    }
    for r in _read_jsonl(sdir / "scores.jsonl"):
        cid = str(r.get("case_id", ""))
        if cid not in idx:
            continue
        i = idx[cid]
        form = str(r.get("form", ""))
        if form in out:
            for m in metrics:
                v = r.get(m)
                if v is not None and not isinstance(v, bool):
                    out[form][m][i] = float(v)
    return out


# ----- 2. Statistical helpers (D-037 clustered, <2 cluster guarded) -----


def summarize_cell(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Summary for an ``(n, S)`` or ``(n,)`` metric array on ``mask``."""
    sub = arr[mask] if mask is not None else arr
    if sub.ndim == 1:
        fin = sub[np.isfinite(sub)]
        return {
            "mean": float(fin.mean()) if fin.size else None,
            "seed_sd": None,
            "n_finite": int(fin.size),
            "n_total": int(sub.size),
            "missing": int(sub.size - fin.size),
        }
    per_seed = [
        float(np.nanmean(sub[:, j])) if np.any(np.isfinite(sub[:, j])) else math.nan
        for j in range(sub.shape[1])
    ]
    fin_seeds = [x for x in per_seed if math.isfinite(x)]
    n_tot = int(sub.size)
    n_fin = int(np.isfinite(sub).sum())
    return {
        "mean": float(np.mean(fin_seeds)) if fin_seeds else None,
        "seed_sd": float(np.std(fin_seeds, ddof=1)) if len(fin_seeds) >= 2 else None,
        "per_seed": [x if math.isfinite(x) else None for x in per_seed],
        "n_finite": n_fin,
        "n_total": n_tot,
        "missing": int(n_tot - n_fin),
    }


def paired_cluster_contrast(
    a: np.ndarray,
    b: np.ndarray,
    metric: str,
    groups: np.ndarray,
    *,
    boot_rng: np.random.Generator,
    perm_rng: np.random.Generator,
    n_boot: int = 10_000,
    n_perm: int = 100_000,
    mask: np.ndarray | None = None,
    compute_exact252: bool = True,
) -> dict[str, Any]:
    """D-037-clustered paired contrast between ``a`` and ``b`` (each ``(n, S)`` or ``(n,)``).

    Positive ``mean_delta`` ALWAYS means ``a`` is better than ``b``. Guards ``G < 2`` cleanly
    (BUG-FIR-19).
    """
    if mask is not None:
        a = a[mask]
        b = b[mask]
        groups = groups[mask]

    a2 = a[:, None] if a.ndim == 1 else a
    b2 = b[:, None] if b.ndim == 1 else b
    if a2.shape[1] == 1 and b2.shape[1] > 1:
        a2 = np.broadcast_to(a2, b2.shape)
    elif b2.shape[1] == 1 and a2.shape[1] > 1:
        b2 = np.broadcast_to(b2, a2.shape)

    delta_mat = _orient(metric, a2, b2)  # (n_sub, S)
    ok = np.all(np.isfinite(delta_mat), axis=1)
    n_sub = int(delta_mat.shape[0])
    n_comp = int(ok.sum())
    if n_comp == 0:
        return {
            "n_cases": n_sub,
            "n_complete": 0,
            "n_groups": 0,
            "mean_delta": None,
            "ci95": None,
            "p_signflip": None,
            "p_exact252": None,
            "insufficient_groups": True,
        }

    d_case = delta_mat[ok].mean(axis=1)
    g_ok = groups[ok]
    uniq_g = np.unique(g_ok)
    n_g = int(uniq_g.size)
    mean_delta = float(d_case.mean())

    # Exact 252-split seed permutation for independent-arm contrasts (D-128)
    p_252: float | None = None
    if (
        compute_exact252
        and a.ndim == 2
        and b.ndim == 2
        and a.shape[1] == b.shape[1]
        and a.shape[1] >= 2
    ):
        a_ok, b_ok = a[ok], b[ok]
        sa = [float(a_ok[:, j].mean()) for j in range(a_ok.shape[1])]
        sb = [float(b_ok[:, j].mean()) for j in range(b_ok.shape[1])]
        p_252 = _exact_252(sa, sb)

    if n_g < 2:
        return {
            "n_cases": n_sub,
            "n_complete": n_comp,
            "n_groups": n_g,
            "mean_delta": mean_delta,
            "ci95": None,
            "p_signflip": None,
            "p_exact252": p_252,
            "insufficient_groups": True,
        }

    cs = cluster_sums(d_case, None, g_ok)
    batch = math.gcd(n_perm, 1000) or 1
    if np.all(d_case == d_case[0]):
        ci = (mean_delta, mean_delta)
        p_flip = (
            1.0
            if mean_delta == 0.0
            else float(group_sign_flip(cs.S[:, 0], n_comp, n_perm, perm_rng, batch=batch).p)
        )
    else:
        idx = draw_indices(boot_rng, cs.n_clusters, n_boot)
        draws = bootstrap_draws(cs, idx)
        lo, hi = percentile_interval(draws.rstar[:, 0], 0.95)
        ci = (float(lo), float(hi))
        p_flip = (
            1.0
            if not np.any(cs.S[:, 0] != 0.0)
            else float(group_sign_flip(cs.S[:, 0], n_comp, n_perm, perm_rng, batch=batch).p)
        )

    per_seed_d = [float(delta_mat[ok, j].mean()) for j in range(delta_mat.shape[1])]
    return {
        "n_cases": n_sub,
        "n_complete": n_comp,
        "n_groups": n_g,
        "mean_delta": mean_delta,
        "ci95": [ci[0], ci[1]],
        "p_signflip": p_flip,
        "p_exact252": p_252,
        "per_seed_delta": per_seed_d if delta_mat.shape[1] > 1 else None,
        "insufficient_groups": False,
    }


# ----- 3. Template-collapse & opposite-label swap diagnostics -----


def template_collapse_stats(
    gen_rows: np.ndarray,
    modal_train_text: str,
    label_normal: np.ndarray,
) -> dict[str, Any]:
    """Aggregate template-collapse, length, normal-rate, and diversity stats (zero raw text)."""
    n, s_n = gen_rows.shape
    modal_norm = model_input_text(modal_train_text)
    per_seed: list[dict[str, Any]] = []
    for j in range(s_n):
        outs: list[str] = []
        kept_idx: list[int] = []
        cap_hits = 0
        empties = 0
        for i in range(n):
            r = gen_rows[i, j]
            if r is None:
                continue
            txt = model_input_text(str(r.get("output", "")))
            outs.append(txt)
            kept_idx.append(i)
            if r.get("hit_cap"):
                cap_hits += 1
            if not txt:
                empties += 1
        if not outs:
            continue
        counts = Counter(outs)
        top1_cnt = counts.most_common(1)[0][1]
        top5_cnt = sum(c for _, c in counts.most_common(5))
        words = [len(o.split()) for o in outs]
        is_norm = np.array([DL.is_normal(o) for o in outs], dtype=bool)
        ln = label_normal[kept_idx]
        exact_modal = sum(o == modal_norm for o in outs)
        per_seed.append(
            {
                "n": len(outs),
                "exact_modal_train_rate": exact_modal / len(outs),
                "pred_normal_rate": float(is_norm.mean()),
                "pred_normal_on_ref_normal": float(is_norm[ln].mean()) if ln.any() else None,
                "pred_normal_on_ref_abnormal": float(is_norm[~ln].mean()) if (~ln).any() else None,
                "pred_abnormal_recall": float((~is_norm[~ln]).mean()) if (~ln).any() else None,
                "pred_normal_specificity": float(is_norm[ln].mean()) if ln.any() else None,
                "n_unique_outputs": len(counts),
                "unique_ratio": len(counts) / len(outs),
                "top1_share": top1_cnt / len(outs),
                "top5_share": top5_cnt / len(outs),
                "mean_words": float(np.mean(words)),
                "median_words": float(np.median(words)),
                "empty_count": int(empties),
                "cap_hit_count": int(cap_hits),
            }
        )
    if not per_seed:
        return {"n_seeds": 0}
    agg_keys = (
        "exact_modal_train_rate",
        "pred_normal_rate",
        "pred_normal_on_ref_normal",
        "pred_normal_on_ref_abnormal",
        "pred_abnormal_recall",
        "pred_normal_specificity",
        "n_unique_outputs",
        "unique_ratio",
        "top1_share",
        "top5_share",
        "mean_words",
        "median_words",
    )
    summary: dict[str, Any] = {
        "n_seeds": len(per_seed),
        "empty_total": sum(x["empty_count"] for x in per_seed),
        "cap_hit_total": sum(x["cap_hit_count"] for x in per_seed),
    }
    for k in agg_keys:
        vals = [x[k] for x in per_seed if x[k] is not None]
        summary[k] = {
            "mean": float(np.mean(vals)) if vals else None,
            "sd": float(np.std(vals, ddof=1)) if len(vals) >= 2 else None,
        }
    return summary


def donor_swap_diagnostics(
    real_gens: np.ndarray,
    donor_gens: np.ndarray,
    cases: T.Cases,
    *,
    boot_rng: np.random.Generator,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Text-change rate and normal<->abnormal prediction flips under opposite-label X-ray swap."""
    n, s_n = real_gens.shape
    out_r = np.empty((n, s_n), dtype=object)
    out_d = np.empty((n, s_n), dtype=object)
    pred_abn_r = np.full((n, s_n), math.nan)
    pred_abn_d = np.full((n, s_n), math.nan)
    for i in range(n):
        for j in range(s_n):
            rr, dd = real_gens[i, j], donor_gens[i, j]
            if rr is not None:
                txt = str(rr.get("output", ""))
                out_r[i, j] = txt
                pred_abn_r[i, j] = float(not DL.is_normal(txt))
            if dd is not None:
                txt = str(dd.get("output", ""))
                out_d[i, j] = txt
                pred_abn_d[i, j] = float(not DL.is_normal(txt))

    same = AL.identical(out_r, out_d)  # 1.0 identical, 0.0 changed
    changed = 1.0 - same

    def _subset_diag(mask: np.ndarray, label: str) -> dict[str, Any]:
        if not mask.any():
            return {
                "stratum": label,
                "n_cases": 0,
                "n_groups": 0,
                "mean_output_changed_rate": None,
                "output_changed_ci95": None,
                "identical_all_seeds_count": 0,
                "identical_all_seeds_rate": None,
                "changed_any_seed_count": 0,
                "changed_any_seed_rate": None,
                "pred_abnormal_rate_real": None,
                "pred_abnormal_rate_opp_donor": None,
                "pred_abnormal_shift_donor_minus_real": None,
                "consensus_k": (s_n // 2) + 1,
                "mcnemar_pred_abn_consensus": None,
            }
        chg = changed[mask]
        g_sub = cases.group[mask]
        case_chg = np.nanmean(chg, axis=1)
        all_same = np.all(same[mask] == 1.0, axis=1)
        any_chg = np.any(same[mask] == 0.0, axis=1)
        # Cluster bootstrap CI on mean per-case change rate
        ci_chg: list[float] | None = None
        ok_chg = np.isfinite(case_chg)
        if ok_chg.any() and np.unique(g_sub[ok_chg]).size >= 2:
            vals_ok = case_chg[ok_chg]
            if np.all(vals_ok == vals_ok[0]):
                v0 = float(vals_ok[0])
                ci_chg = [v0, v0]
            else:
                cs_chg = cluster_sums(vals_ok, None, g_sub[ok_chg])
                idx = draw_indices(boot_rng, cs_chg.n_clusters, n_boot)
                draws = bootstrap_draws(cs_chg, idx)
                lo, hi = percentile_interval(draws.rstar[:, 0], 0.95)
                ci_chg = [float(lo), float(hi)]

        # Abnormal prediction shift: P(pred_abn | donor) - P(pred_abn | real)
        pr = pred_abn_r[mask]
        pd = pred_abn_d[mask]
        cons_k = (s_n // 2) + 1
        cons_r = AL.binary_consensus(pr, k=cons_k)
        cons_d = AL.binary_consensus(pd, k=cons_k)
        mcn = AL.mcnemar_from_consensus(cons_d, cons_r)
        return {
            "stratum": label,
            "n_cases": int(mask.sum()),
            "n_groups": int(np.unique(g_sub).size),
            "mean_output_changed_rate": float(np.nanmean(chg)),
            "output_changed_ci95": ci_chg,
            "identical_all_seeds_count": int(all_same.sum()),
            "identical_all_seeds_rate": float(all_same.mean()),
            "changed_any_seed_count": int(any_chg.sum()),
            "changed_any_seed_rate": float(any_chg.mean()),
            "pred_abnormal_rate_real": float(np.nanmean(pr)),
            "pred_abnormal_rate_opp_donor": float(np.nanmean(pd)),
            "pred_abnormal_shift_donor_minus_real": float(np.nanmean(pd) - np.nanmean(pr)),
            "consensus_k": cons_k,
            "mcnemar_pred_abn_consensus": mcn,
        }

    all_mask = np.ones(n, dtype=bool)
    return {
        "pooled": _subset_diag(all_mask, "pooled"),
        "normal_to_abnormal": _subset_diag(cases.label_normal, "normal<-abnormal"),
        "abnormal_to_normal": _subset_diag(~cases.label_normal, "abnormal<-normal"),
    }


# ----- 4. Main analysis job & Markdown report -----


def format_report(res: Mapping[str, Any]) -> str:
    """ADHD-friendly Markdown report with zero raw Open-i text (D-143)."""
    L: list[str] = [
        f"# Ablation A15 (`image -> impression`) Analysis Report (`{res['analysis_id']}`)",
        "",
        (
            f"- **Exploratory ablation (`D-168`, `D-088`):** 5 seeds (`{res['seeds']}`), "
            f"LR `{res['lr']:g}` (`{res['sched']}`), never merged into main confirmatory tables."
        ),
        (
            f"- **Evaluation source:** `{res['a15_eval_id']}` | "
            f"**Main Stage-T anchor:** `{res['main_t_id']}`"
        ),
        (
            f"- **Test cohort:** `N = {res['n_test']}` cases "
            f"(`{res['n_normal']}` normal / `{res['n_abnormal']}` abnormal) "
            f"in `G = {res['n_groups']}` D-037 duplicate groups."
        ),
        "",
        "## 1. A15 Validation NLL & D-031 Checkpoint Picks",
        "",
        "| Seed | Step-0 V NLL | Pick Checkpoint (Epoch) | Pick V NLL | e5 (`c600`) V NLL |",
        "|---:|---:|---|---:|---:|",
    ]
    for m in res["models"]:
        s0 = f"{m['step0_val_loss']:.5f}" if m.get("step0_val_loss") is not None else "n/a"
        L.append(
            f"| `{m['seed']}` | `{s0}` | `{m['pick_checkpoint']}` (e{m['pick_epoch']:g}) "
            f"| `{m['pick_val_loss']:.5f}` | `{m['e5_val_loss']:.5f}` |"
        )

    def _fmt_mean_sd(cell: Mapping[str, Any]) -> str:
        mu, sd = cell.get("mean"), cell.get("seed_sd")
        if mu is None:
            return "n/a"
        return f"`{mu:.4f} ± {sd:.4f}`" if sd is not None else f"`{mu:.4f}`"

    L += [
        "",
        "## 2. Unimodal Triangle — Primary Metrics (`stripped`, `N = 962`)",
        "",
        "Higher is better for `ROUGE-L` and `RadGraph-XL`; "
        "**lower is better** for `GREEN Sig. Errors`.",
        "",
        "| Condition | ROUGE-L F1 | RadGraph-XL Partial | GREEN Sig. Errors |",
        "|---|---:|---:|---:|",
    ]
    cells = res["cells"]["stripped"]
    for name in (
        "A15_pick",
        "A15_e5",
        "A15_opp_donor",
        "normtmpl",
        "A1_pick",
        "Bt_pick",
        "A1_e5",
        "Bt_e5",
    ):
        if name not in cells:
            continue
        c = cells[name]
        L.append(
            f"| **{name}** | {_fmt_mean_sd(c['rougeL_f1'])} "
            f"| {_fmt_mean_sd(c['radgraph_partial'])} | {_fmt_mean_sd(c['green_sig_count'])} |"
        )

    L += [
        "",
        "## 3. Key Paired Contrasts (`stripped`, D-037 Clustered, Positive = First Arm Better)",
        "",
        "| Contrast | Metric | Mean `Δ` | 95% D-037 CI | `p` (sign-flip) | `p` (exact 252) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cname, cmap in res["contrasts"]["stripped"].items():
        for m in PRIMARIES:
            r = cmap[m]
            d = f"`{r['mean_delta']:+.4f}`" if r["mean_delta"] is not None else "n/a"
            ci = (
                f"`[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]`"
                if r.get("ci95") is not None
                else "n/a"
            )
            pf = f"`{r['p_signflip']:.4g}`" if r.get("p_signflip") is not None else "n/a"
            p2 = f"`{r['p_exact252']:.4g}`" if r.get("p_exact252") is not None else "—"
            L.append(f"| **{cname}** | `{m}` | {d} | {ci} | {pf} | {p2} |")

    L += [
        "",
        "## 4. Template-Collapse & Output Diversity (`N = 962`)",
        "",
        (
            "| Arm | Exact Modal-R Match | Pred Normal Rate | Abnormal Recall (`n=336`) "
            "| Unique Outputs / `N` | Top-1 Share | Mean Words | Empties / Cap Hits |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_num(v: Any, spec: str, scale: float = 1.0, suffix: str = "") -> str:
        if v is None:
            return "n/a"
        return f"`{format(float(v) * scale, spec)}{suffix}`"

    def _fmt_triple(d: Mapping[str, Any] | None, field: str, spec: str) -> str:
        if not d:
            return "n/a"
        parts = [_fmt_num(d.get(m, {}).get(field), spec) for m in PRIMARIES]
        return " / ".join(parts)

    for name, tc in res["template_collapse"].items():
        if tc.get("n_seeds", 0) == 0:
            continue
        uniq_m = _fmt_num(tc["n_unique_outputs"]["mean"], ".1f")
        uniq_p = _fmt_num(tc["unique_ratio"]["mean"], ".1f", 100.0, "%")
        L.append(
            f"| **{name}** "
            f"| {_fmt_num(tc['exact_modal_train_rate']['mean'], '.1f', 100.0, '%')} "
            f"| {_fmt_num(tc['pred_normal_rate']['mean'], '.1f', 100.0, '%')} "
            f"| {_fmt_num(tc['pred_abnormal_recall']['mean'], '.1f', 100.0, '%')} "
            f"| {uniq_m} ({uniq_p}) "
            f"| {_fmt_num(tc['top1_share']['mean'], '.1f', 100.0, '%')} "
            f"| {_fmt_num(tc['mean_words']['mean'], '.1f')} "
            f"| `{tc['empty_total']}` / `{tc['cap_hit_total']}` |"
        )

    L += [
        "",
        "## 5. Clinical Strata: Normal vs Abnormal & Pathology Heads (`A15_pick` vs `normtmpl`)",
        "",
        (
            "| Stratum (`n`, `G`) | `A15_pick` ROUGE-L / RadGraph / GREEN "
            "| `normtmpl` ROUGE-L / RadGraph / GREEN "
            "| `Δ` (`A15 - normtmpl`) ROUGE-L / RadGraph / GREEN |"
        ),
        "|---|---|---|---|",
    ]
    for sname, sdata in res["strata"]["stripped"].items():
        a15_s = _fmt_triple(sdata.get("A15_pick"), "mean", ".3f")
        nt_s = _fmt_triple(sdata.get("normtmpl"), "mean", ".3f")
        d_s = _fmt_triple(sdata.get("A15_minus_normtmpl"), "mean_delta", "+.3f")
        hdr = f"**{sname}** (`n={sdata['n_cases']}`, `G={sdata['n_groups']}`)"
        L.append(f"| {hdr} | {a15_s} | {nt_s} | {d_s} |")

    L += [
        "",
        "## 6. GREEN Significant-Error Categories (`stripped`, Mean / Report, Lower Is Better)",
        "",
        "| Category | `A15_pick` | `normtmpl` | `A1_pick` | `Bt_pick` |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat in GREEN_CATS:
        row_cells = [
            _fmt_num(cells[k][cat]["mean"], ".4f") if k in cells else "n/a"
            for k in ("A15_pick", "normtmpl", "A1_pick", "Bt_pick")
        ]
        L.append(f"| {GREEN_CAT_LABELS[cat]} | " + " | ".join(row_cells) + " |")

    if res.get("donor_swap"):
        ds = res["donor_swap"]
        L += [
            "",
            "## 7. A15 Opposite-Label Donor Swap Sanity Check (`pick`)",
            "",
            (
                "| Direction (`n`) | Output Changed Rate (95% CI) | Identical All 5 Seeds "
                "| `P(pred abn | real)` → `P(pred abn | opp donor)` | Shift | McNemar `p` |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key in ("pooled", "normal_to_abnormal", "abnormal_to_normal"):
            d = ds[key]
            ci_vals = d.get("output_changed_ci95")
            ci = f" (`[{100 * ci_vals[0]:.1f}%, {100 * ci_vals[1]:.1f}%]`)" if ci_vals else ""
            id_cnt = d["identical_all_seeds_count"]
            id_pct = _fmt_num(d.get("identical_all_seeds_rate"), ".1f", 100.0, "%")
            pr_pct = _fmt_num(d.get("pred_abnormal_rate_real"), ".1f", 100.0, "%")
            pd_pct = _fmt_num(d.get("pred_abnormal_rate_opp_donor"), ".1f", 100.0, "%")
            sh_pp = _fmt_num(d.get("pred_abnormal_shift_donor_minus_real"), "+.1f", 100.0, " pp")
            mcn = d.get("mcnemar_pred_abn_consensus") or {}
            p_mcn = _fmt_num(mcn.get("p_midp"), ".4g")
            chg_s = _fmt_num(d.get("mean_output_changed_rate"), ".1f", 100.0, "%")
            L.append(
                f"| **{d['stratum']}** (`n={d['n_cases']}`) "
                f"| {chg_s}{ci} "
                f"| `{id_cnt}/{d['n_cases']}` ({id_pct}) "
                f"| {pr_pct} → {pd_pct} "
                f"| {sh_pp} "
                f"| {p_mcn} |"
            )

    L.append("")
    return "\n".join(L)


def a15_analysis_job(
    cfg: Any,
    root: Path,
    *,
    a15_eval_ref: str,
    main_t_ref: str,
    n_boot: int = 10_000,
    n_perm: int = 100_000,
    load_mesh: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Run complete CPU-only A15 analysis and write JSON + Markdown report."""
    from vlsft import model as M

    a15_dir, a15_rec = _resolve_result_json(root, a15_eval_ref, "a15_eval_result.json")
    main_dir, main_rec = _resolve_result_json(root, main_t_ref, "main_gen_result.json")

    split_folder = M.frozen_split(cfg, root)
    cases = T.Cases.from_split_rows(T.read_split_rows(split_folder), T.TEST_SLICES)
    modal_text, modal_meta = a15_eval.modal_train_impression(split_folder)

    seeds_list = [int(s) for s in cfg.get("seeds.main")]
    all_metrics = (*PRIMARIES, *SECONDARIES, *GREEN_CATS)
    runs_dir = root / "runs"

    a15_scores_entries = a15_rec.get("scores", [])
    a15_aliases = a15_rec.get("aliases", [])

    # Load A15 cells
    score_maps: dict[str, dict[int, list[str]]] = {
        "A15_pick": _score_ids_by_seed(
            a15_scores_entries,
            arm=ARM,
            condition=a15_eval.COND_OWN,
            view="pick",
            seeds=seeds_list,
            aliases=a15_aliases,
        ),
        "A1_pick": _main_score_ids_by_seed(
            main_rec, arm="A1", condition="real", view="pick", seeds=seeds_list
        ),
        "Bt_pick": _main_score_ids_by_seed(
            main_rec, arm="Bt", condition="no_image", view="pick", seeds=seeds_list
        ),
    }
    if a15_rec.get("include_e5", True):
        score_maps["A15_e5"] = _score_ids_by_seed(
            a15_scores_entries,
            arm=ARM,
            condition=a15_eval.COND_OWN,
            view="e5",
            seeds=seeds_list,
            aliases=a15_aliases,
        )
    if a15_rec.get("include_donor", False):
        score_maps["A15_opp_donor"] = _score_ids_by_seed(
            a15_scores_entries,
            arm=ARM,
            condition=a15_eval.COND_DONOR,
            view="pick",
            seeds=seeds_list,
        )
    # Main e5 cells (optional if present in main_rec)
    for arm_m, cond_m, key_m in (("A1", "real", "A1_e5"), ("Bt", "no_image", "Bt_e5")):
        try:
            score_maps[key_m] = _main_score_ids_by_seed(
                main_rec, arm=arm_m, condition=cond_m, view="e5", seeds=seeds_list
            )
        except A15AnalysisError:
            pass

    mats: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    gens: dict[str, np.ndarray] = {}
    sources: list[str] = [a15_dir.name, main_dir.name]

    for cname, smap in score_maps.items():
        sc, gn, used = load_arm_matrix(runs_dir, cases, smap, seeds_list, all_metrics, FORMS)
        mats[cname] = sc
        gens[cname] = gn
        sources.extend(used)

    # Normal-template floor (N1)
    nt_rec = a15_rec.get("normtmpl")
    nt_vecs: dict[str, dict[str, np.ndarray]] | None = None
    if isinstance(nt_rec, Mapping) and nt_rec.get("result") == "done" and nt_rec.get("score_run"):
        nt_sid = str(nt_rec["score_run"])
        nt_vecs = load_normtmpl_vectors(runs_dir, cases, nt_sid, all_metrics, FORMS)
        sources.append(nt_sid)

    # Pathology MeSH masks
    mesh_by_uid: dict[str, str] = {}
    if load_mesh:
        mesh_by_uid = load_mesh_by_uid(cfg, root)

    strata_masks: dict[str, np.ndarray] = {
        "normal": cases.label_normal,
        "abnormal": ~cases.label_normal,
    }
    for ms in DL.STRATA:
        m = np.array([x == ms for x in cases.mesh_stratum], dtype=bool)
        if m.any():
            strata_masks[f"mesh:{ms}"] = m
    if mesh_by_uid:
        for plab in PATHOLOGY_LABELS:
            m = np.array(
                [plab in mesh_heads(mesh_by_uid.get(cid, "")) for cid in cases.ids], dtype=bool
            )
            if m.any():
                strata_masks[f"pathology:{plab}"] = m

    # Deterministic RNGs derived without modifying frozen vlsft.seeds (D-231 hash preserved!)
    boot_root = np.random.SeedSequence([int(cfg.get("seeds.bootstrap")), 15])
    perm_root = np.random.SeedSequence([int(cfg.get("seeds.permutation")), 15])

    def _next_rngs() -> tuple[np.random.Generator, np.random.Generator]:
        return (
            np.random.default_rng(boot_root.spawn(1)[0]),
            np.random.default_rng(perm_root.spawn(1)[0]),
        )

    aid = runs.build_analysis_id(phase=PHASE, what="analysis")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)

    try:
        inputs_sha = {"split/SHA256SUMS": cfg.get("frozen.split")["sha256"]}
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs_sha,
            determinism=(
                f"D-037 cluster bootstrap ({n_boot}) + sign-flip ({n_perm}), "
                "SeedSequence([seed, 15])"
            ),
        )
        runs.write_sources(folder, sources)

        cells_out: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in FORMS}
        contrasts_out: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in FORMS}
        strata_out: dict[str, dict[str, Any]] = {f: {} for f in FORMS}

        for form in FORMS:
            for cname in mats:
                cells_out[form][cname] = {
                    m: summarize_cell(mats[cname][form][m]) for m in all_metrics
                }
            if nt_vecs is not None:
                cells_out[form]["normtmpl"] = {
                    m: summarize_cell(nt_vecs[form][m]) for m in all_metrics
                }

            # Key paired contrasts: (label, left, right, independent_arms_for_exact252)
            pairs_spec: list[tuple[str, str, str, bool]] = [
                ("A1_pick_minus_A15_pick", "A1_pick", "A15_pick", True),
                ("Bt_pick_minus_A15_pick", "Bt_pick", "A15_pick", True),
            ]
            if nt_vecs is not None:
                pairs_spec.insert(0, ("A15_pick_minus_normtmpl", "A15_pick", "normtmpl", False))
                if "A15_e5" in mats:
                    pairs_spec.append(("A15_e5_minus_normtmpl", "A15_e5", "normtmpl", False))
            if "A15_e5" in mats:
                pairs_spec.append(("A15_e5_minus_A15_pick", "A15_e5", "A15_pick", False))
            if "A15_opp_donor" in mats:
                pairs_spec.append(
                    ("A15_pick_minus_A15_opp_donor", "A15_pick", "A15_opp_donor", False)
                )

            for label, left, right, ind_252 in pairs_spec:
                contrasts_out[form][label] = {}
                for m in (*PRIMARIES, *SECONDARIES, *GREEN_CATS):
                    la = nt_vecs[form][m] if left == "normtmpl" else mats[left][form][m]
                    rb = nt_vecs[form][m] if right == "normtmpl" else mats[right][form][m]
                    br, pr = _next_rngs()
                    contrasts_out[form][label][m] = paired_cluster_contrast(
                        la,
                        rb,
                        m,
                        cases.group,
                        boot_rng=br,
                        perm_rng=pr,
                        n_boot=n_boot,
                        n_perm=n_perm,
                        compute_exact252=ind_252,
                    )

            # Stratified breakdowns (primaries + GREEN error categories)
            for sname, smask in strata_masks.items():
                entry: dict[str, Any] = {
                    "n_cases": int(smask.sum()),
                    "n_groups": int(np.unique(cases.group[smask]).size),
                    "A15_pick": {
                        m: summarize_cell(mats["A15_pick"][form][m], smask) for m in PRIMARIES
                    },
                    "A1_pick": {
                        m: summarize_cell(mats["A1_pick"][form][m], smask) for m in PRIMARIES
                    },
                    "Bt_pick": {
                        m: summarize_cell(mats["Bt_pick"][form][m], smask) for m in PRIMARIES
                    },
                }
                if nt_vecs is not None:
                    entry["normtmpl"] = {
                        m: summarize_cell(nt_vecs[form][m], smask) for m in PRIMARIES
                    }
                    entry["A15_minus_normtmpl"] = {}
                    for m in PRIMARIES:
                        br, pr = _next_rngs()
                        entry["A15_minus_normtmpl"][m] = paired_cluster_contrast(
                            mats["A15_pick"][form][m],
                            nt_vecs[form][m],
                            m,
                            cases.group,
                            boot_rng=br,
                            perm_rng=pr,
                            n_boot=n_boot,
                            n_perm=n_perm,
                            mask=smask,
                        )
                if "A15_opp_donor" in mats:
                    entry["A15_minus_opp_donor"] = {}
                    for m in PRIMARIES:
                        br, pr = _next_rngs()
                        entry["A15_minus_opp_donor"][m] = paired_cluster_contrast(
                            mats["A15_pick"][form][m],
                            mats["A15_opp_donor"][form][m],
                            m,
                            cases.group,
                            boot_rng=br,
                            perm_rng=pr,
                            n_boot=n_boot,
                            n_perm=n_perm,
                            mask=smask,
                            compute_exact252=False,
                        )
                strata_out[form][sname] = entry

        # Template-collapse & diversity diagnostics
        tc_out: dict[str, Any] = {}
        for cname in ("A15_pick", "A15_e5", "A15_opp_donor", "A1_pick", "Bt_pick"):
            if cname in gens:
                tc_out[cname] = template_collapse_stats(gens[cname], modal_text, cases.label_normal)

        # Opposite-label donor swap diagnostics
        swap_out: dict[str, Any] | None = None
        if "A15_opp_donor" in gens:
            br, _ = _next_rngs()
            swap_out = donor_swap_diagnostics(
                gens["A15_pick"], gens["A15_opp_donor"], cases, boot_rng=br, n_boot=n_boot
            )

        res: dict[str, Any] = {
            "analysis_id": aid,
            "phase": PHASE,
            "arm": ARM,
            "a15_eval_id": a15_dir.name,
            "main_t_id": main_dir.name,
            "lr": a15_rec.get("lr"),
            "sched": a15_rec.get("sched"),
            "seeds": seeds_list,
            "n_test": cases.n,
            "n_groups": cases.n_groups,
            "n_normal": int(cases.label_normal.sum()),
            "n_abnormal": int((~cases.label_normal).sum()),
            "n_boot": n_boot,
            "n_perm": n_perm,
            "normtmpl_meta": modal_meta,
            "models": a15_rec.get("models", []),
            "cells": cells_out,
            "contrasts": contrasts_out,
            "strata": strata_out,
            "template_collapse": tc_out,
            "donor_swap": swap_out,
        }
        (folder / "a15_analysis_result.json").write_text(
            json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        rep = format_report(res)
        (folder / "a15_analysis_report.md").write_text(rep, encoding="utf-8")
        print(rep, flush=True)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()

    return folder, res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.a15_analysis", description=__doc__.splitlines()[0]
    )
    p.add_argument("--a15-eval", required=True, help="completed a15-eval-* analysis ID or path")
    p.add_argument("--main-t", required=True, help="completed main-mgent-* analysis ID or path")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--n-perm", type=int, default=100_000)
    p.add_argument("--no-mesh", action="store_true", help="skip Open-i parquet MeSH pathology read")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)

    from vlsft import paths
    from vlsft.train import load_cfg

    cfg = load_cfg(ARM, "ablation", False)
    root = paths.resolve_server_root(cfg, a.server_root)
    folder, _ = a15_analysis_job(
        cfg,
        root,
        a15_eval_ref=a.a15_eval,
        main_t_ref=a.main_t,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
        load_mesh=not a.no_mesh,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
