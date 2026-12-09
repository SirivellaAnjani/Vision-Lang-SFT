"""D-255 §7.11: Linear probe on raw ViT and base vs A1-seed merger features.

Extracts mean-pooled raw frozen ViT outputs (once per frontal image in ``split-v1``) and
mean-pooled merger outputs for the base model plus the five main A1 seeds at their D-031
picked checkpoints (one ViT pass + six in-memory merger passes per image). Fits standardised L2
logistic regression with no class weights, choosing ``C`` from ``10^-4..10^2`` by 5-fold D-037
group-stratified log-loss CV (``seeds.ir_analysis/probe_cv``) on ``R`` (and ``V`` sensitivity),
then evaluates held-out test AUROC (``T20 + T10``) with shared-index D-037-group 95% bootstrap
intervals and D-129 base-vs-A1 prediction-interval checks.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import math
import re
import signal
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, nll, runs, seeds
from vlsft.analysis import table
from vlsft.stats import resample

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("probe")

HEADLINE_LABEL = "abnormal"
MESH_HEAD_LABELS = ("cardiomegaly", "pulmonary atelectasis", "opacity")
OPTIONAL_EFFUSION_LABEL = "pleural effusion"
MIN_EFFUSION_TEST_POSITIVES = 30  # D-255 §7.7, §7.11 candidate threshold
PROBE_CS = tuple(float(c) for c in np.logspace(-4, 2, 7))
CV_FOLDS = 5
N_BOOT = 10_000
CI_LEVEL = 0.95
F6_RE = re.compile(r"^[0-9a-f]{40}$")


class ProbeError(RuntimeError):
    """Linear probe inputs, checkpoints, or fits violate D-255 §7.11 rules."""


def mesh_heads(mesh: str | None) -> set[str]:
    """MeSH head terms (text before ``'/'``, lowercased) from Open-i MeSH annotations."""
    heads: set[str] = set()
    for term in (mesh or "").split(";"):
        t = term.strip()
        if t:
            heads.add(t.split("/", 1)[0].strip().lower())
    return heads


@dataclass(frozen=True)
class ProbeDataset:
    """Aligned ``split-v1`` cases with group IDs, split assignment, and binary probe labels."""

    uids: tuple[int, ...]
    splits: tuple[str, ...]  # R, V, T (T20 + T10 combined)
    group_ids: np.ndarray  # raw D-037 group_id per case
    y_by_label: Mapping[str, np.ndarray]  # label -> (N,) int8 {0, 1}
    evaluated_labels: tuple[str, ...]
    test_positives: Mapping[str, int]
    effusion_included: bool
    min_effusion: int = MIN_EFFUSION_TEST_POSITIVES


def _effusion_min_positives(cfg: Any) -> int:
    """Read D-255 §7.11 effusion threshold through D-262 finality (must be decided by F6)."""
    return int(cfg.get("analysis.final.ir_candidates")["effusion_min_positives"])


def build_probe_dataset(
    cases: Sequence[Any],
    split_rows: Iterable[Mapping[str, Any]],
    *,
    min_effusion: int = MIN_EFFUSION_TEST_POSITIVES,
) -> ProbeDataset:
    """Align cases (sorted by ``uid``) with ``split.csv`` groups and §7.11 target labels."""
    by_uid = {int(r["uid"]): r for r in split_rows}
    uids: list[int] = []
    splits: list[str] = []
    groups: list[int] = []
    raw_targets: dict[str, list[int]] = {
        HEADLINE_LABEL: [],
        **{m: [] for m in MESH_HEAD_LABELS},
        OPTIONAL_EFFUSION_LABEL: [],
    }
    for c in cases:
        uid = int(c.uid)
        sr = by_uid.get(uid)
        if sr is None:
            raise ProbeError(f"case {uid} missing from split.csv")
        sl = str(sr["slice"])
        sp = "T" if sl in ("T10", "T20") else sl
        if sp not in ("R", "V", "T"):
            raise ProbeError(f"case {uid}: unexpected slice {sl!r}")
        uids.append(uid)
        splits.append(sp)
        groups.append(int(sr["group_id"]))
        raw_targets[HEADLINE_LABEL].append(0 if bool(c.label_normal) else 1)
        heads = mesh_heads(getattr(c, "mesh", ""))
        for m in (*MESH_HEAD_LABELS, OPTIONAL_EFFUSION_LABEL):
            raw_targets[m].append(1 if m in heads else 0)

    is_test = np.array([s == "T" for s in splits], dtype=bool)
    y_by_label = {k: np.asarray(v, dtype=np.int8) for k, v in raw_targets.items()}
    test_pos = {k: int(y[is_test].sum()) for k, y in y_by_label.items()}
    eff_ok = test_pos[OPTIONAL_EFFUSION_LABEL] >= min_effusion
    evaluated = (HEADLINE_LABEL, *MESH_HEAD_LABELS) + ((OPTIONAL_EFFUSION_LABEL,) if eff_ok else ())
    return ProbeDataset(
        uids=tuple(uids),
        splits=tuple(splits),
        group_ids=np.asarray(groups, dtype=np.int64),
        y_by_label=y_by_label,
        evaluated_labels=evaluated,
        test_positives=test_pos,
        effusion_included=eff_ok,
        min_effusion=int(min_effusion),
    )


def fit_and_score_split(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    x_test: np.ndarray,
    *,
    cv_seed: int,
    cs: Sequence[float] = PROBE_CS,
    n_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Fit standardised L2 logistic regression via grouped CV log-loss and predict on test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x_tr = np.asarray(x_fit, dtype=np.float64)
    y_tr = np.asarray(y_fit, dtype=np.int8)
    g_tr = np.asarray(g_fit)
    x_te = np.asarray(x_test, dtype=np.float64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ProbeError(f"feature shape mismatch: fit {x_tr.shape} vs test {x_te.shape}")
    if len(np.unique(y_tr)) < 2:
        raise ProbeError("fit split contains only one class")

    n_groups = int(np.unique(g_tr).shape[0])
    if n_groups < n_folds:
        raise ProbeError(f"need at least {n_folds} distinct groups in fit split, got {n_groups}")
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=int(cv_seed))
    splits = list(cv.split(x_tr, y_tr, g_tr))
    if any(len(np.unique(y_tr[tr])) < 2 for tr, _ in splits):
        raise ProbeError("degenerate CV fold: training partition has fewer than two classes")

    cv_losses: dict[str, float] = {}
    for c in cs:
        oof = np.empty(len(y_tr), dtype=np.float64)
        for tr, va in splits:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=float(c), max_iter=5000, solver="lbfgs")),
                ]
            )
            pipe.fit(x_tr[tr], y_tr[tr])
            oof[va] = pipe.predict_proba(x_tr[va])[:, 1]
        cv_losses[f"{c:g}"] = float(log_loss(y_tr, oof, labels=[0, 1]))

    best_c = min(cs, key=lambda c: cv_losses[f"{c:g}"])
    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(best_c), max_iter=5000, solver="lbfgs")),
        ]
    )
    final_pipe.fit(x_tr, y_tr)
    test_probs = final_pipe.predict_proba(x_te)[:, 1]
    return {
        "best_c": float(best_c),
        "cv_losses": cv_losses,
        "test_probs": test_probs,
        "n_fit": len(y_tr),
        "n_fit_pos": int(y_tr.sum()),
    }


def weighted_auroc_draws(
    y_true: np.ndarray,
    scores: np.ndarray,
    group_idx: np.ndarray,
    boot_indices: np.ndarray,
    *,
    chunk_size: int = 500,
) -> np.ndarray:
    """Exact tie-aware Mann-Whitney AUROC for each group-bootstrap replicate in ``boot_indices``."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    idx = np.asarray(boot_indices, dtype=np.int64)
    if y.ndim != 1 or s.shape != y.shape or g.shape != y.shape:
        raise ProbeError("y_true, scores, and group_idx must have identical 1-D shape")
    n_groups = int(idx.shape[1])
    if g.min() < 0 or g.max() >= n_groups:
        raise ProbeError("group_idx out of bounds for boot_indices width")

    # Sort descending by score; group exact score ties into consecutive buckets 0..M-1.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    g_sorted = g[order]
    tie_starts = np.r_[True, np.diff(s_sorted) != 0.0]
    bucket = np.cumsum(tie_starts) - 1
    m_buckets = int(bucket[-1]) + 1

    b_total = int(idx.shape[0])
    out = np.empty(b_total, dtype=np.float64)
    g_flat = np.arange(chunk_size)[:, None] * n_groups  # max needed slice offset

    for start in range(0, b_total, chunk_size):
        chunk = idx[start : start + chunk_size]
        cb = int(chunk.shape[0])
        offs = g_flat[:cb]
        w_grp = np.bincount((chunk + offs).ravel(), minlength=cb * n_groups).reshape(cb, n_groups)
        w = w_grp[:, g_sorted].astype(np.float64)  # (cb, n)

        wp_case = w * y_sorted[None, :]
        wn_case = w * (1.0 - y_sorted[None, :])
        if m_buckets == len(y_sorted):
            wp, wn = wp_case, wn_case
        else:
            wp = np.zeros((cb, m_buckets), dtype=np.float64)
            wn = np.zeros((cb, m_buckets), dtype=np.float64)
            # Vectorised bucket scatter along axis=1
            for col in range(len(y_sorted)):
                b_col = int(bucket[col])
                wp[:, b_col] += wp_case[:, col]
                wn[:, b_col] += wn_case[:, col]

        tot_p = wp.sum(axis=1)
        tot_n = wn.sum(axis=1)
        # Positive rank scores strictly above a negative score sum strictly earlier WN + 0.5*tie.
        wn_cum_from_right = np.cumsum(wn[:, ::-1], axis=1)[:, ::-1]
        wn_after = wn_cum_from_right - wn
        conc = (wp * (wn_after + 0.5 * wn)).sum(axis=1)
        denom = tot_p * tot_n
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start : start + cb] = np.where(denom > 0.0, conc / denom, np.nan)
    return out


def d129_seed_spread(seed_aurocs: Sequence[float], base_auroc: float) -> dict[str, Any]:
    """D-129 two-sided 95% prediction interval of the 5 A1 seeds vs base merger (§7.11)."""
    from scipy import stats

    vals = np.asarray(seed_aurocs, dtype=np.float64)
    n = len(vals)
    if n < 2:
        raise ProbeError(f"D-129 prediction interval requires at least 2 seeds, got {n}")
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    t_mult = float(stats.t.ppf(0.975, df=n - 1) * math.sqrt(1.0 + 1.0 / n))
    half = t_mult * sd
    pi_low, pi_high = mean - half, mean + half
    zero_sd = sd == 0.0
    tol = 1e-12 if zero_sd else 0.0
    if base_auroc < pi_low - tol:
        shift = "raised"
    elif base_auroc > pi_high + tol:
        shift = "lowered"
    else:
        shift = "within the seed spread"
    return {
        "mean": mean,
        "sd": sd,
        "t_multiplier": t_mult,
        "pi_low": pi_low,
        "pi_high": pi_high,
        "zero_seed_sd": zero_sd,
        "shift": shift,
    }


def _bootstrap_ci(draws: np.ndarray, ci_level: float = CI_LEVEL) -> tuple[list[float], int]:
    finite = draws[np.isfinite(draws)]
    n_invalid = int(len(draws) - len(finite))
    if not len(finite):
        return [math.nan, math.nan], n_invalid
    alpha = 100.0 * (1.0 - ci_level) / 2.0
    lo, hi = np.percentile(finite, [alpha, 100.0 - alpha])
    return [float(lo), float(hi)], n_invalid


def _probe_wording(label: str, ci: Sequence[float], shift: str) -> str:
    lo = ci[0]
    if math.isfinite(lo) and lo > 0.5:
        sig = f"A1 merger carries {label} signal above chance"
    else:
        sig = f"{label} signal above chance is not shown"
    if shift == "within the seed spread":
        return f"{sig}; the change in linear signal vs the base merger is within the seed spread"
    return f"{sig}; vs base merger, SFT {shift} the linear signal"


def evaluate_probes(
    features: Mapping[str, np.ndarray],
    dataset: ProbeDataset,
    *,
    seeds_list: Sequence[int],
    cv_seed: int,
    boot_rng: np.random.Generator,
    cs: Sequence[float] = PROBE_CS,
    n_folds: int = CV_FOLDS,
    n_boot: int = N_BOOT,
    fit_splits: Sequence[str] = ("R", "V"),
) -> dict[str, Any]:
    """Run §7.11 CV probe fits and shared-index D-037-group bootstrap across all feature sets."""
    from sklearn.metrics import roc_auc_score

    splits_arr = np.asarray(dataset.splits)
    te_mask = splits_arr == "T"
    if not np.any(te_mask):
        raise ProbeError("no test cases (T20 + T10) in dataset")
    _, te_group_idx = np.unique(dataset.group_ids[te_mask], return_inverse=True)
    n_te_groups = int(te_group_idx.max()) + 1
    boot_idx = resample.draw_indices(boot_rng, n_te_groups, n_boot)

    feature_names = ["raw_vit", "base_merger", *[f"a1_s{int(s)}" for s in seeds_list]]
    missing = [k for k in feature_names if k not in features]
    if missing:
        raise ProbeError(f"missing extracted features: {missing}")

    n_cases = len(dataset.uids)
    for k in feature_names:
        if features[k].shape[0] != n_cases:
            raise ProbeError(f"{k}: {features[k].shape[0]} rows != {n_cases} cases")

    out_splits: dict[str, Any] = {}
    for fit_split in fit_splits:
        tr_mask = splits_arr == fit_split
        if not np.any(tr_mask):
            raise ProbeError(f"fit split {fit_split!r} has no cases")
        g_fit = dataset.group_ids[tr_mask]
        by_label: dict[str, Any] = {}
        for label in dataset.evaluated_labels:
            y_all = dataset.y_by_label[label]
            y_fit = y_all[tr_mask]
            y_te = y_all[te_mask]
            if len(np.unique(y_te)) < 2:
                raise ProbeError(f"test split for {label!r} is single-class")

            per_source: dict[str, Any] = {}
            seed_draws: list[np.ndarray] = []
            seed_points: list[float] = []

            try:
                for name in feature_names:
                    x = features[name]
                    fit_res = fit_and_score_split(
                        x[tr_mask],
                        y_fit,
                        g_fit,
                        x[te_mask],
                        cv_seed=cv_seed,
                        cs=cs,
                        n_folds=n_folds,
                    )
                    probs = fit_res["test_probs"]
                    pt = float(roc_auc_score(y_te, probs))
                    draws = weighted_auroc_draws(y_te, probs, te_group_idx, boot_idx)
                    ci, n_inv = _bootstrap_ci(draws)
                    per_source[name] = {
                        "auroc": pt,
                        "ci95": ci,
                        "n_invalid_boot": n_inv,
                        "best_c": fit_res["best_c"],
                        "cv_losses": fit_res["cv_losses"],
                        "above_chance": bool(math.isfinite(ci[0]) and ci[0] > 0.5),
                    }
                    if name.startswith("a1_s"):
                        seed_points.append(pt)
                        seed_draws.append(draws)
            except ProbeError as exc:
                # Validation sensitivity fits can be sparse on sub-labels; keep primary R intact.
                if fit_split == "V" and "R" in fit_splits:
                    log.warning("skipping %s sensitivity probe for %r: %s", fit_split, label, exc)
                    by_label[label] = {
                        "n_fit": int(tr_mask.sum()),
                        "n_fit_pos": int(y_fit.sum()),
                        "n_test": int(te_mask.sum()),
                        "n_test_pos": int(y_te.sum()),
                        "skipped": str(exc),
                    }
                    continue
                raise

            mean_draws = np.mean(np.vstack(seed_draws), axis=0)
            mean_ci, mean_inv = _bootstrap_ci(mean_draws)
            spread = d129_seed_spread(seed_points, per_source["base_merger"]["auroc"])
            summary_block = {
                "auroc_mean": spread["mean"],
                "ci95": mean_ci,
                "n_invalid_boot": mean_inv,
                "above_chance": bool(math.isfinite(mean_ci[0]) and mean_ci[0] > 0.5),
                "per_seed": seed_points,
                "d129": spread,
                "wording": _probe_wording(label, mean_ci, spread["shift"]),
            }
            by_label[label] = {
                "n_fit": int(tr_mask.sum()),
                "n_fit_pos": int(y_fit.sum()),
                "n_test": int(te_mask.sum()),
                "n_test_pos": int(y_te.sum()),
                "raw_vit": per_source["raw_vit"],
                "base_merger": per_source["base_merger"],
                "a1_seeds": {f"a1_s{int(s)}": per_source[f"a1_s{int(s)}"] for s in seeds_list},
                "a1_mean": summary_block,
            }
        out_splits[fit_split] = by_label

    return {
        "spec": "D-255 §7.11",
        "cs": list(cs),
        "cv_folds": n_folds,
        "n_boot": n_boot,
        "n_test_groups": n_te_groups,
        "evaluated_labels": list(dataset.evaluated_labels),
        "effusion_included": dataset.effusion_included,
        "min_effusion_test_positives": int(dataset.min_effusion),
        "test_positives": dict(dataset.test_positives),
        "fits": out_splits,
    }


def validate_checkpoints(
    cfg: Any, root: Path, models: Sequence[Mapping[str, Any]]
) -> tuple[dict[int, Path], list[str]]:
    """Verify five distinct headline A1 seed checkpoints (never D-055) from Stage-V models."""
    want_seeds = [int(s) for s in cfg.get("seeds.main")]
    lr = float(cfg.get("optim.lr"))
    sched = cfg.get("sched.type")
    default_mlr = float(cfg.get("merger.lr"))
    by_seed: dict[int, Mapping[str, Any]] = {}
    for m in models:
        if m.get("arm") != "A1":
            continue
        if m.get("is_d055"):
            raise ProbeError(f"D-055 sensitivity model leaked into models list: {m}")
        s = int(m["seed"])
        if s in by_seed:
            raise ProbeError(f"duplicate A1 seed {s} in models")
        by_seed[s] = m
    if sorted(by_seed) != sorted(want_seeds):
        raise ProbeError(f"A1 seeds {sorted(by_seed)} != seeds.main {sorted(want_seeds)}")

    ckpts: dict[int, Path] = {}
    train_runs: list[str] = []
    for s in want_seeds:
        m = by_seed[s]
        tr_dir = root / "runs" / str(m["train_run"])
        meta_path = tr_dir / "train_meta.json"
        if not meta_path.is_file():
            raise ProbeError(f"{tr_dir.name}: missing train_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_seed = meta.get("seed")
        bad_meta = (
            meta.get("arm") != "A1"
            or not isinstance(raw_seed, int)
            or isinstance(raw_seed, bool)
            or raw_seed != s
            or meta.get("phase") != "main"
            or meta.get("sched") != sched
            or meta.get("lr") is None
            or not math.isclose(float(meta["lr"]), lr, rel_tol=1e-12, abs_tol=0.0)
        )
        if bad_meta:
            raise ProbeError(f"{tr_dir.name}: metadata does not match headline A1 s{s} main run")
        if meta.get("run_kind") or (
            meta.get("merger_lr") is not None
            and not math.isclose(float(meta["merger_lr"]), default_mlr, rel_tol=1e-12, abs_tol=0.0)
        ):
            raise ProbeError(f"{tr_dir.name}: sensitivity run cannot enter main §7.11 probe")
        if runs.read_status(tr_dir) != runs.DONE:
            raise ProbeError(f"{tr_dir.name}: training status is not done")
        ck_dir = tr_dir / "checkpoints" / str(m["checkpoint"])
        if not ck_dir.is_dir():
            raise ProbeError(f"{ck_dir}: checkpoint directory missing")
        if not (ck_dir / "adapter_model.safetensors").is_file():
            raise ProbeError(f"{ck_dir}: missing adapter_model.safetensors")
        ckpts[s] = ck_dir
        train_runs.append(tr_dir.name)
    return ckpts, train_runs


def extract_features(
    cfg: Any,
    model_dir: Path,
    cases: Sequence[Any],
    checkpoints: Mapping[int, Path],
    *,
    device: str = "cuda",
    dtype: Any = None,
) -> tuple[dict[str, np.ndarray], list[list[Any]]]:
    """One ViT forward + six in-memory merger passes per image in ``cases``."""
    import torch

    from vlsft import generate as G
    from vlsft import model as M

    dtype = dtype or torch.bfloat16
    amp = bool(cfg.get("generation.autocast_bf16"))
    proc = M.load_processor(model_dir, cfg)
    base = M.load_model(model_dir, dtype, device).eval()
    if cfg.get("merger.train"):
        M.cast_merger_fp32(base)
    base_m = M.base_merger(base)

    seed_mergers: dict[int, Any] = {}
    for seed, ckpt_dir in sorted(checkpoints.items()):
        saved = M.saved_merger_tensors(ckpt_dir)
        if not saved:
            raise ProbeError(f"{ckpt_dir}: no saved merger tensors for A1 seed {seed}")
        m = copy.deepcopy(base_m).float().to(device).eval()
        if set(m.state_dict()) != set(saved):
            raise ProbeError(f"{ckpt_dir}: merger keys mismatch for A1 seed {seed}")
        m.load_state_dict(
            {k: v.to(device=device, dtype=torch.float32) for k, v in saved.items()},
            strict=True,
        )
        for k, v in m.state_dict().items():
            if (
                v.dtype != torch.float32
                or saved[k].dtype != torch.float32
                or not torch.equal(v.detach().cpu(), saved[k])
            ):
                raise ProbeError(f"{ckpt_dir}: loaded merger {k} mismatches checkpoint bytes")
        seed_mergers[seed] = m

    captured: list[Any] = []

    def _pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
        captured.append(args[0].detach())

    pad_id = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    merge = int(proc.image_processor.merge_size)
    vit_rows: list[np.ndarray] = []
    base_rows: list[np.ndarray] = []
    seed_rows: dict[int, list[np.ndarray]] = {s: [] for s in seed_mergers}
    grid_rows: list[list[Any]] = []

    handle = base_m.register_forward_pre_hook(_pre_hook)
    try:
        for c in cases:
            row = M.make_rows([c], "A1", "real")[0]
            enc = G.encode(proc, row)
            pv = enc.get("pixel_values")
            grid = enc.get("image_grid_thw")
            if pv is None or grid is None or int(grid.shape[0]) != 1:
                raise ProbeError(f"case {c.uid}: expected 1 frontal image grid, got {grid}")
            n_pad = int((enc["input_ids"] == pad_id).sum())
            want = int(grid.prod()) // (merge * merge)
            if n_pad == 0 or n_pad != want:
                raise ProbeError(f"case {c.uid}: {n_pad} image tokens != grid expectation {want}")
            grid_rows.append(nll.grid_record(row, enc, pad_id))
            pv_d = pv.to(device)
            grid_d = grid.to(device)
            captured.clear()
            with torch.no_grad(), G.amp_context(device, amp):
                img_embeds = base.get_image_features(pv_d, grid_d)
                first = img_embeds[0] if isinstance(img_embeds, (tuple, list)) else img_embeds
                if len(captured) != 1:
                    raise ProbeError(
                        f"case {c.uid}: expected 1 merger hook call, saw {len(captured)}"
                    )
                vit_tokens = captured.pop()
                if not vit_rows:
                    recheck = base_m(vit_tokens)
                    captured.pop()
                    if not torch.allclose(
                        recheck.float().mean(dim=0),
                        first.float().mean(dim=0),
                        atol=1e-3,
                        rtol=1e-3,
                    ):
                        raise ProbeError(
                            f"case {c.uid}: visual.merger pre-hook input does not reproduce "
                            "base image embeddings"
                        )
                vit_rows.append(vit_tokens.float().mean(dim=0).cpu().numpy())
                base_rows.append(first.float().mean(dim=0).cpu().numpy())
                for s, sm in seed_mergers.items():
                    seed_out = sm(vit_tokens)
                    seed_rows[s].append(seed_out.float().mean(dim=0).cpu().numpy())
    finally:
        handle.remove()

    feats: dict[str, np.ndarray] = {
        "raw_vit": np.stack(vit_rows).astype(np.float32),
        "base_merger": np.stack(base_rows).astype(np.float32),
    }
    for s, vecs in seed_rows.items():
        feats[f"a1_s{s}"] = np.stack(vecs).astype(np.float32)
    return feats, grid_rows


def _load_v_models(root: Path, v_from: str) -> tuple[str, list[dict[str, Any]]]:
    folder = Path(v_from)
    if not folder.is_dir():
        folder = root / "analysis" / v_from
    res_path = folder / "main_gen_result.json"
    if not res_path.is_file():
        raise ProbeError(f"--v-from {v_from}: missing {res_path}")
    if runs.read_status(folder) != runs.DONE:
        raise ProbeError(f"--v-from {folder.name}: status is not done")
    rec = json.loads(res_path.read_text(encoding="utf-8"))
    if rec.get("stage") != "V" or not rec.get("models"):
        raise ProbeError(f"--v-from {folder.name}: not a stage-V result with models")
    return folder.name, list(rec["models"])


def format_report(res: Mapping[str, Any]) -> str:
    lines = ["# D-255 §7.11 Linear Probe Summary", ""]
    lines.append(
        f"- Test positives by label: {json.dumps(res['test_positives'], sort_keys=True)} "
        f"(effusion threshold >= {res['min_effusion_test_positives']}: "
        f"{'included' if res['effusion_included'] else 'excluded'})"
    )
    for split_name, labels in res["fits"].items():
        lines += [
            "",
            f"## Fit on {split_name} -> held-out test AUROC (95% D-037-group CI)",
            "| label | raw ViT | base merger | A1 5-seed mean | D-129 95% PI | shift | reading |",
            "|---|---|---|---|---|---|---|",
        ]
        for lbl, b in labels.items():
            if "skipped" in b:
                lines.append(
                    f"| {lbl} | — | — | — | — | skipped | "
                    f"{b['skipped']} (n_fit={b['n_fit']}, pos={b['n_fit_pos']}) |"
                )
                continue
            rv, bm, a1 = b["raw_vit"], b["base_merger"], b["a1_mean"]
            pi = a1["d129"]
            lines.append(
                f"| {lbl} | {rv['auroc']:.3f} [{rv['ci95'][0]:.3f}, {rv['ci95'][1]:.3f}] "
                f"| {bm['auroc']:.3f} [{bm['ci95'][0]:.3f}, {bm['ci95'][1]:.3f}] "
                f"| {a1['auroc_mean']:.3f} [{a1['ci95'][0]:.3f}, {a1['ci95'][1]:.3f}] "
                f"| [{pi['pi_low']:.3f}, {pi['pi_high']:.3f}] | {pi['shift']} | {a1['wording']} |"
            )
    return "\n".join(lines) + "\n"


def probe_job(
    cfg: Any,
    root: Path,
    *,
    v_from: str,
    f6_tag: str,
    model_dir: Path | None = None,
    device: str = "cuda",
    dtype: Any = None,
    now: dt.datetime | None = None,
) -> Path:
    """End-to-end Rule-27 linear probe job: extract features + fit CV probes + test bootstrap."""
    from vlsft import model as M

    if not F6_RE.match(f6_tag):
        raise ProbeError(f"invalid --f6-tag {f6_tag!r}; expected 40 lowercase hex characters")
    v_id, models = _load_v_models(root, v_from)
    ckpts, train_runs = validate_checkpoints(cfg, root, models)
    split_folder = M.frozen_split(cfg, root)
    cases_by_slice, inputs = M.load_cases(cfg, root, ["R", "V", "T20", "T10"])
    all_cases = sorted(
        (c for s in ("R", "V", "T20", "T10") for c in cases_by_slice[s]), key=lambda c: c.uid
    )
    dataset = build_probe_dataset(
        all_cases,
        table.read_split_rows(split_folder),
        min_effusion=_effusion_min_positives(cfg),
    )

    aid = runs.build_analysis_id(phase="main", what="probe", now=now)
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="vit+merger eval + grouped 5-fold CV (ir_analysis/probe_cv, boot_main)",
            extra_meta={
                "f6_tag": f6_tag,
                "v_from": v_id,
                "checkpoints": {str(s): str(p.relative_to(root)) for s, p in ckpts.items()},
            },
        )
        runs.write_sources(folder, [v_id, *train_runs])
        feats, grid_rows = extract_features(
            cfg,
            model_dir or (root / "models" / M.MODEL_NAME),
            all_cases,
            ckpts,
            device=device,
            dtype=dtype,
        )
        feat_dir = folder / "features"
        feat_dir.mkdir(exist_ok=True)
        np.savez(
            feat_dir / "probe_features.npz",
            uids=np.asarray(dataset.uids, dtype=np.int64),
            splits=np.asarray(dataset.splits),
            group_ids=dataset.group_ids,
            **feats,
        )
        nll.write_grid_csv(folder / "grid.csv", grid_rows)
        cv_seed = seeds.sklearn_seed(cfg, "ir_analysis", "probe_cv")
        boot_rng = seeds.stream(cfg, "ir_analysis", "boot_main")
        res = evaluate_probes(
            feats,
            dataset,
            seeds_list=[int(s) for s in cfg.get("seeds.main")],
            cv_seed=cv_seed,
            boot_rng=boot_rng,
        )
        res["f6_tag"] = f6_tag
        res["v_from"] = v_id
        res["ir_candidates_key"] = "analysis.final.ir_candidates"
        res["checkpoints"] = {str(s): p.name for s, p in ckpts.items()}
        (folder / "probe_result.json").write_text(json.dumps(res, indent=2) + "\n", "utf-8")
        (folder / "probe_summary.txt").write_text(format_report(res), encoding="utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        saved_handlers: list[tuple[int, Any]] = []
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGHUP", "SIGTERM"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    saved_handlers.append((sig, signal.signal(sig, signal.SIG_IGN)))
        try:
            runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        finally:
            for sig, prev in saved_handlers:
                signal.signal(sig, prev)
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def _install_stop_handlers() -> None:
    def on_signal(signum: int, _frame: object) -> None:  # closed window: STATUS failed, not running
        raise KeyboardInterrupt(f"signal {signum}")

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.probe", description=__doc__.splitlines()[0])
    p.add_argument("--v-from", required=True, help="finished stage-V job ID or analysis folder")
    p.add_argument("--f6-tag", required=True, help="40-hex hash of the user's F6 tag")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument(
        "--out-file", type=Path, default=None, help="write the analysis folder path here"
    )
    a = p.parse_args(argv)
    if not F6_RE.match(a.f6_tag):
        raise SystemExit("probe requires --f6-tag <40-hex hash of the F6 tag>")
    _install_stop_handlers()
    from vlsft import paths
    from vlsft.train import load_cfg, require_one_gpu

    require_one_gpu()
    cfg = load_cfg("A1", "main", False)
    root = paths.resolve_server_root(cfg, a.server_root)
    folder = probe_job(cfg, root, v_from=a.v_from, f6_tag=a.f6_tag)
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    print(f"probe job {folder}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
