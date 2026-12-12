"""Step 2 Finalization Driver: D-147 Certified Gates + D-255 RadGraph-XL P1 DSP & BH Joint Label.

Combines:
1. Verified D-200 40-edit validity read (``d200_result.json``; checked vs ``step2_prep.json``).
2. D-147 positive-control scored perturbations (``score.py pairs --what d147``) wired into
   ``type_i`` (pick stripped/raw), ``type_ii`` (pick stripped/raw & e5 stripped), and
   ``mismatched`` (§7.4 pick stripped, pooled + per-direction + D-280 conditional views)
   at each family's Holm step level.
3. Official ``envs/score`` RadGraph-XL ``P1`` Donor-Specific Pull (``p1_radgraph_scores.json``),
   including D-037-group bootstrap & 100k sign-flip, D-039 donor-cluster CI, exact 100k
   within-case donor-vs-placebo swap test, clean-pair supporting row, and final 3-member
   BH ``q = 0.10`` reliance-family joint label combining ``P1`` with ``P2`` & ``P3`` from
   ``main-final-20261212-213449``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import frozen, main_gen, manifest, paths, runs, seeds
from vlsft.analysis import bh as BH
from vlsft.analysis import gate as Gt
from vlsft.analysis import main as MA
from vlsft.analysis import mismatch as MM
from vlsft.analysis import table as T
from vlsft.analysis import typei as TI
from vlsft.analysis import typeii as TII
from vlsft.analysis import views as V
from vlsft.config import Config, load_config

REPO = Path(__file__).resolve().parents[3]
PRIMARIES = T.PRIMARIES


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _load_perturbed_for_comparator(
    table: T.Table,
    all_pair_rows: Sequence[Mapping[str, Any]],
    *,
    cmp_tag: str,
    cmp_meta: Mapping[str, Any],
    runs_dir: Path,
    comparator: T.Cell,
    rate: float,
    form: str,
) -> dict[str, Gt.Perturbed]:
    """Load assignments, summaries, and scored pair rows for one comparator."""
    assigns: dict[int, list[dict[str, Any]]] = {}
    summaries: dict[int, dict[str, Any]] = {}
    for s_str, run_id in cmp_meta["runs_by_seed"].items():
        s = int(s_str)
        pc_dir = runs_dir / str(run_id)
        if runs.read_status(pc_dir) != runs.DONE:
            raise RuntimeError(f"perturbation run {run_id} is not done")
        assigns[s] = _read_jsonl(pc_dir / "assignment.jsonl")
        summaries[s] = json.loads((pc_dir / "pc_summary.json").read_text("utf-8"))

    prefix = f"{cmp_tag}-"
    cmp_rows = [r for r in all_pair_rows if str(r.get("pair_id", "")).startswith(prefix)]
    if not cmp_rows:
        raise RuntimeError(f"no scored pair rows matching pair_id prefix {prefix!r}")

    return {
        m: Gt.perturbed_from_rows(
            table,
            cmp_rows,
            m,
            rate=rate,
            form=form,
            comparator=comparator,
            assignments=assigns,
            summaries=summaries,
        )
        for m in PRIMARIES
    }


def _make_standard_gates(
    table: T.Table,
    perturbed: Mapping[str, Gt.Perturbed],
    *,
    comparator: T.Cell,
    form: str,
    idx: np.ndarray,
    margins: Mapping[str, float],
) -> tuple[Any, Any]:
    """Build (gate_fn, condition_fn) for Type (i) or Type (ii) with D-242 conditional gate."""
    groups = table.cases.group
    originals = {m: table.values(m, comparator, form) for m in PRIMARIES}
    completes = {
        m: T.complete_cases(table.values(m, T.IMAGE, form), originals[m]) for m in PRIMARIES
    }
    deltas = {m: T.oriented_delta(table, m, T.IMAGE, comparator, form) for m in PRIMARIES}
    gate_fn = Gt.make_gate_fn(originals, perturbed, completes, groups, idx, margins)

    def _cond_gate(case_mask: np.ndarray, level: float) -> Mapping[str, Any]:
        return Gt.gate(
            "radgraph_partial",
            originals["radgraph_partial"],
            perturbed["radgraph_partial"],
            case_mask,
            groups,
            idx,
            delta=margins["radgraph_partial"],
            level=level,
        )

    cond_fn = V.make_entity_condition_fn(
        table, deltas, groups, idx, margins=margins, gate_fn=_cond_gate, form=form
    )
    return gate_fn, cond_fn


def donor_placebo_swap_test(
    v_mat: np.ndarray,
    *,
    n_perm: int,
    rng: np.random.Generator,
    batch: int = 5000,
) -> dict[str, Any]:
    """Exact within-case donor-vs-placebo swap test (D-255 §7.8 / §7.12).

    ``v_mat`` has shape ``(n_cases, K + 1)``: col 0 is seed-averaged DP toward the true donor,
    cols ``1..K`` are seed-averaged pulls toward the ``K`` abnormal placebos. Under exchangeability
    within each case, picking a random column ``c_i in {0..K}`` as the swapped donor gives exact
    two-sided Monte Carlo p-value on ``mean_i (v_{i,c_i} - mean_{k!=c_i} v_{i,k})``.
    """
    arr = np.asarray(v_mat, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"v_mat must be (n_cases, K+1) with K>=1, got {arr.shape}")
    ok = np.all(np.isfinite(arr), axis=1)
    arr = arr[ok]
    n_cases, kp1 = arr.shape
    k = kp1 - 1
    if n_cases == 0:
        return {
            "n": 0,
            "k_placebos": k,
            "obs_dsp": None,
            "p": 1.0,
            "p_mc_se": 0.0,
            "n_perm": n_perm,
        }

    # DSP(c) = (K+1)/K * (v[i, c] - mean_k v[i, k]); scaling constant cancels in |stat| >= |obs|
    centered = arr - arr.mean(axis=1, keepdims=True)
    obs_sum = float(centered[:, 0].sum())
    obs_dsp = float((kp1 / k) * obs_sum / n_cases)
    if np.max(np.abs(centered)) <= 1e-15:
        return {
            "n": n_cases,
            "k_placebos": k,
            "obs_dsp": obs_dsp,
            "p": 1.0,
            "p_mc_se": 0.0,
            "n_perm": n_perm,
            "degenerate": True,
        }

    abs_obs = abs(obs_sum)
    tol = 1e-12 * max(1.0, abs_obs)
    hits = 0
    done = 0
    row_idx = np.arange(n_cases)[None, :]
    rng_local = copy.deepcopy(rng)
    while done < n_perm:
        b = min(batch, n_perm - done)
        cols = rng_local.integers(0, kp1, size=(b, n_cases))
        sums = centered[row_idx, cols].sum(axis=1)
        hits += int(np.sum(np.abs(sums) >= abs_obs - tol))
        done += b
    p_val = float((hits + 1) / (n_perm + 1))
    mc_se = float(math.sqrt(p_val * (1.0 - p_val) / n_perm))
    return {
        "n": n_cases,
        "k_placebos": k,
        "obs_dsp": obs_dsp,
        "p": p_val,
        "p_mc_se": mc_se,
        "n_perm": n_perm,
        "degenerate": False,
    }


def evaluate_p1_and_bh(
    table_pick: T.Table,
    p1_raw: Mapping[str, Any],
    final_res: Mapping[str, Any],
    cfg: Config,
    *,
    n_boot: int,
    n_perm: int,
    perm_batch: int,
) -> dict[str, Any]:
    """Compute official D-255 §7.8 P1 RadGraph-XL DSP stats + §7.12 3-member BH joint label."""
    cases = table_pick.cases
    groups = cases.group
    norm_mask = cases.label_normal
    abn_mask = ~norm_mask
    n_cases = cases.n
    seed_list = list(table_pick.seeds)
    n_seeds = len(seed_list)
    don_opp = MM.donor_clusters(table_pick, T.DONOR_OPP)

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

    rng_p1 = seeds.stream(cfg, "ir_analysis", "perm_p1")
    rng_bm = seeds.stream(cfg, "ir_analysis", "boot_main")
    rng_bd = seeds.stream(cfg, "ir_analysis", "boot_donor")
    # Independent deterministic swap stream spawned from ir_analysis root (avoids reusing perm_p1)
    rng_swap = np.random.default_rng(
        np.random.SeedSequence([int(cfg.get("seeds.ir_analysis")), 101])
    )

    norm_cases = p1_raw["normal_cases"]
    abn_cases = p1_raw["abnormal_cases"]
    k_plac = int(p1_raw["k_placebos"])

    metrics_out: dict[str, Any] = {}
    for m in p1_raw["metrics"]:
        dsp_case = np.full(n_cases, np.nan)
        dp_case = np.full(n_cases, np.nan)
        dp_abn_case = np.full(n_cases, np.nan)
        dsp_seed_mat = np.full((int(norm_mask.sum()), n_seeds), np.nan)
        dp_seed_mat = np.full((int(norm_mask.sum()), n_seeds), np.nan)
        v_mat = np.zeros((int(norm_mask.sum()), k_plac + 1), dtype=float)

        changed_dsp_vals: list[float] = []
        changed_dp_vals: list[float] = []
        n_idx = 0
        for i, cid in enumerate(cases.ids):
            if norm_mask[i]:
                rec = norm_cases[cid]
                md = rec["metrics"][m]
                dp_s = np.asarray(md["dp_by_seed"], dtype=float)
                dsp_s = np.asarray(md["dsp_by_seed"], dtype=float)
                pl_s = np.asarray(md["placebo_diffs_by_seed"], dtype=float)  # (S, K)
                dsp_case[i] = float(dsp_s.mean())
                dp_case[i] = float(dp_s.mean())
                dsp_seed_mat[n_idx, :] = dsp_s
                dp_seed_mat[n_idx, :] = dp_s
                v_mat[n_idx, 0] = float(dp_s.mean())
                v_mat[n_idx, 1:] = pl_s.mean(axis=0)
                n_idx += 1
                changed_set = {int(x) for x in rec["changed_seeds"]}
                for j, sd in enumerate(seed_list):
                    if sd in changed_set:
                        changed_dsp_vals.append(float(dsp_s[j]))
                        changed_dp_vals.append(float(dp_s[j]))
            else:
                rec_a = abn_cases[cid]
                dp_a = np.asarray(rec_a["metrics"][m]["dp_by_seed"], dtype=float)
                dp_abn_case[i] = float(dp_a.mean())

        dsp_group = MA._group_boot_and_flip(
            dsp_case,
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p1,
        )
        dsp_donor = MA._group_boot_and_flip(
            dsp_case,
            don_opp,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bd,
            rng_perm=rng_p1,
        )
        dsp_clean = MA._group_boot_and_flip(
            np.where(clean_p1, dsp_case, np.nan),
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p1,
        )
        dp_group = MA._group_boot_and_flip(
            dp_case,
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p1,
        )
        dp_abn_group = MA._group_boot_and_flip(
            dp_abn_case,
            groups,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=perm_batch,
            rng_boot=rng_bm,
            rng_perm=rng_p1,
        )
        swap = donor_placebo_swap_test(v_mat, n_perm=n_perm, rng=rng_swap, batch=perm_batch)

        cdsp = np.asarray(changed_dsp_vals, dtype=float)
        cdp = np.asarray(changed_dp_vals, dtype=float)
        eps_z = 1e-12
        sign_table = {
            "n_changed_seed_pairs": int(cdsp.size),
            "dsp_pos": int(np.sum(cdsp > eps_z)),
            "dsp_zero": int(np.sum(np.abs(cdsp) <= eps_z)),
            "dsp_neg": int(np.sum(cdsp < -eps_z)),
            "dp_pos": int(np.sum(cdp > eps_z)),
            "dp_zero": int(np.sum(np.abs(cdp) <= eps_z)),
            "dp_neg": int(np.sum(cdp < -eps_z)),
            "cond_mean_dsp_changed": float(cdsp.mean()) if cdsp.size else None,
            "cond_mean_dp_changed": float(cdp.mean()) if cdp.size else None,
        }

        metrics_out[m] = {
            "dsp_group": dsp_group,
            "dsp_donor_cluster": {
                "n": dsp_donor.get("n"),
                "n_donor_clusters": dsp_donor.get("n_groups"),
                "se": dsp_donor.get("se"),
                "ci95": dsp_donor.get("ci95"),
                "ci90": dsp_donor.get("ci90"),
            },
            "donor_vs_placebo_swap_test": swap,
            "clean_pair_normal": dsp_clean,
            "dp_normal_group": dp_group,
            "per_seed_dsp_normal": [float(x) for x in dsp_seed_mat.mean(axis=0)],
            "per_seed_dp_normal": [float(x) for x in dp_seed_mat.mean(axis=0)],
            "changed_pairs_sign_table": sign_table,
            "abnormal_supporting_dp": {
                "note": "described as 'moves toward normal text', never 'follows the donor' (§7.8)",
                "n_abnormal": int(abn_mask.sum()),
                "changed_abnormal_seed_pairs": int(p1_raw["changed_abnormal_seed_pairs"]),
                "changed_abnormal_cases": int(p1_raw["changed_abnormal_cases"]),
                **dp_abn_group,
            },
        }

    # --- 3-member BH (q = 0.10) reliance family & §7.12 Joint Label ---
    p1_rg = metrics_out["radgraph_partial"]
    p1_cell = p1_rg["dsp_group"]
    p1_don_ci95 = p1_rg["dsp_donor_cluster"]["ci95"]

    d255_prev = final_res["d255"]
    p2_cell = d255_prev["p2_swap_specificity"]["primary_normal"]
    p3_block = d255_prev["p3_teacher_forced_dlogp"]
    p3_cell = p3_block["primary_normal"]

    def _p_for_bh(cell: Mapping[str, Any]) -> float:
        if cell.get("degenerate") or cell.get("p") is None:
            return 1.0
        return float(cell["p"])

    raw_ps = [_p_for_bh(p1_cell), _p_for_bh(p2_cell), _p_for_bh(p3_cell)]
    bh_res = BH.bh(raw_ps, q=0.10)

    def _member(
        name: str, cell: Mapping[str, Any], idx_k: int, *, donor_ci95: Sequence[float] | None = None
    ) -> dict[str, Any]:
        p_raw = raw_ps[idx_k]
        mc_se = float(cell.get("p_mc_se") or 0.0)
        cut = float(bh_res["step_threshold"][idx_k])
        adj = float(bh_res["adjusted"][idx_k])
        rej = bool(bh_res["rejected"][idx_k]) and not bool(cell.get("degenerate"))
        mean = cell.get("mean")
        ci95 = cell.get("ci95")
        ci90 = cell.get("ci90")
        shown_pos = bool(rej and mean is not None and float(mean) > 0.0)
        shown_neg = bool(rej and mean is not None and float(mean) < 0.0)
        borderline = bool(abs(p_raw - cut) <= 2.0 * mc_se)
        ci90_incl_0 = bool(ci90 and float(ci90[0]) <= 0.0 <= float(ci90[1]))
        ci95_excl_0 = bool(ci95 and (float(ci95[0]) > 0.0 or float(ci95[1]) < 0.0))
        don_incl_0 = bool(donor_ci95 and float(donor_ci95[0]) <= 0.0 <= float(donor_ci95[1]))
        tags: list[str] = []
        if borderline:
            tags.append("(borderline)")
        if (shown_pos or shown_neg) and ci90_incl_0:
            tags.append("(interval includes 0)")
        if name == "P1_radgraph_partial_dsp" and shown_pos and don_incl_0:
            tags.append("(sensitive to donor reuse)")
        footnote = (
            "95% interval excludes 0 while BH-adjusted sign-flip p does not decide"
            if (not rej and ci95_excl_0)
            else None
        )
        return {
            "name": name,
            "mean": mean,
            "se": cell.get("se"),
            "detectable_2p8_se": cell.get("detectable_2p8_se"),
            "ci95": ci95,
            "ci90": ci90,
            "p_raw": p_raw,
            "p_mc_se": mc_se,
            "bh_step_threshold": cut,
            "bh_adjusted": adj,
            "bh_rejected": rej,
            "shown_pos": shown_pos,
            "shown_neg": shown_neg,
            "borderline": borderline,
            "tags": tags,
            "footnote": footnote,
        }

    m1 = _member("P1_radgraph_partial_dsp", p1_cell, 0, donor_ci95=p1_don_ci95)
    m2 = _member("P2_swap_specificity", p2_cell, 1)
    m3 = _member("P3_teacher_forced_dlogp", p3_cell, 2)
    members = [m1, m2, m3]

    prefix = "In these 5 image+text models, on this test set, "
    if any(x["shown_neg"] for x in members):
        rule_hit = 0
        neg_names = [x["name"] for x in members if x["shown_neg"]]
        joint_text = (
            f"{prefix}unexpected negative BH-significant direction in {', '.join(neg_names)} "
            "(check donor-row plumbing; no reliance label)"
        )
    elif m1["shown_pos"]:
        rule_hit = 1
        tag_s = (" " + " ".join(m1["tags"])) if m1["tags"] else ""
        joint_text = (
            f"{prefix}the impressions of normal cases moved toward a wrong (abnormal) X-ray's "
            f"own report, against their normal findings{tag_s}."
        )
    elif m2["shown_pos"]:
        rule_hit = 2
        tag_s = (" " + " ".join(m2["tags"])) if m2["tags"] else ""
        joint_text = (
            f"{prefix}the impressions of normal cases changed more often under an abnormal X-ray "
            f"than under another normal X-ray; a pull toward the donor's report was not "
            f"shown{tag_s}."
        )
    elif m3["shown_pos"]:
        rule_hit = 3
        tag_s = (" " + " ".join(m3["tags"])) if m3["tags"] else ""
        joint_text = (
            f"{prefix}an abnormal X-ray lowered the model's probability of a normal case's true "
            f"impression more than another normal X-ray did; a corresponding change in the written "
            f"impressions was not shown{tag_s}."
        )
    else:
        rule_hit = 4
        det_p1 = m1["detectable_2p8_se"]
        det_p2_pp = (
            None if m2["detectable_2p8_se"] is None else 100.0 * float(m2["detectable_2p8_se"])
        )
        det_p3 = m3["detectable_2p8_se"]
        joint_text = (
            f"{prefix}no content-specific response to a wrong X-ray was shown in normal cases "
            f"(detectable 2.8xSE: P1 {det_p1:.5f} RadGraph-XL partial points, "
            f"P2 {det_p2_pp:.3f} pp, P3 {det_p3:.6f} nats/token)."
        )

    drop_opp_ci = p3_block.get("drop_opp_normal", {}).get("ci95")
    drop_same_ci = p3_block.get("drop_same_normal", {}).get("ci95")
    modalens_triggered = bool(
        drop_opp_ci
        and drop_same_ci
        and float(drop_opp_ci[0]) > 0.0
        and float(drop_same_ci[0]) > 0.0
        and not m3["shown_pos"]
    )
    modalens_sentence = (
        "A wrong X-ray shifted the model's probabilities, "
        "but not shown to depend on whether it was abnormal."
        if modalens_triggered
        else None
    )

    probe_s = d255_prev.get("probe_summary", {})
    abn_probe = probe_s.get("fits_R", {}).get("abnormal") if probe_s else None
    probe_sentence = None
    if abn_probe:
        ci = abn_probe["a1_ci95"]
        probe_sentence = (
            f"A linear probe on the tuned connector's output separates abnormal from normal X-rays "
            f"with AUROC {abn_probe['a1_mean']:.4f} (95% CI {ci[0]:.4f} to {ci[1]:.4f}), "
            f"against {abn_probe['base_merger']:.4f} for the untuned connector "
            f"({abn_probe['d129_shift']})."
        )

    return {
        "n_normal": int(p1_raw["n_normal"]),
        "changed_normal_seed_pairs": int(p1_raw["changed_normal_seed_pairs"]),
        "changed_normal_cases": int(p1_raw["changed_normal_cases"]),
        "unique_pairs_scored": int(p1_raw["unique_pairs_scored"]),
        "scoring_seconds": p1_raw["scoring_seconds"],
        "p1_metrics": metrics_out,
        "bh_reliance_family": {
            "q": 0.10,
            "members": members,
            "joint_label_rule": rule_hit,
            "joint_label_text": joint_text,
            "modalens_pattern_triggered": modalens_triggered,
            "modalens_descriptive_sentence": modalens_sentence,
            "probe_sentence": probe_sentence,
        },
    }


def _format_step2_report(res: Mapping[str, Any]) -> str:
    d200 = res["d200"]
    o = d200["overall"]
    lines = [
        "# DRAC Fir Step 2 Official Report — D-147 Certified Gates & D-255 RadGraph-XL P1 DSP",
        "",
        f"- **Analysis ID:** `{res['analysis_id']}`",
        f"- **Stage-T driver:** `{res['t_from']}` | **Step-1 stats:** `{res['final_from']}`",
        f"- **D-147 prep:** `{res['prep_from']}` | **D-147 score run:** `{res['d147_score_run']}`",
        f"- **D-200 40-edit validity read (`{d200['run_id']}`):** `n = {d200['n']}`, "
        f"`yes = {o['yes']}` (`{100.0 * d200['yes_share']:.1f}%`), `no = {o['no']}`, "
        f"`unclear = {o['unclear']}` | per-type `{json.dumps(d200['by_type'])}`",
        "",
    ]

    def _fmt_f(v: Any, spec: str = "+.5f") -> str:
        return "n/a" if v is None else format(float(v), spec)

    def _fmt_iv(iv: Any, spec: str = "+.4f") -> str:
        if not iv or len(iv) != 2 or iv[0] is None or iv[1] is None:
            return "n/a"
        return f"[{float(iv[0]):{spec}}, {float(iv[1]):{spec}}]"

    def _add_gated_table(title: str, block: Mapping[str, Any], *, is_mm: bool = False) -> None:
        lines.extend(
            [
                f"## {title}",
                "| Metric | Mean Δ | TOST (`models` / `proc`) | "
                "Gate (`models` lower vs δ; `k`, `x%` gen) | Certified Verdict (`§7.2a`) |",
                "|---|---:|---|---|---|",
            ]
        )
        for m in PRIMARIES:
            r = block["metrics"][m]
            tm, pr = r["these_models"], r["procedure"]
            if is_mm:
                tost_s = (
                    f"{tm['tost']['verdict']} (s{tm['tost']['step']}) / "
                    f"{pr['tost']['verdict']} (s{pr['tost']['step']})"
                )
                g_map = tm.get("gates") or {}
                gp = g_map.get("pooled")
                if gp:
                    parts = []
                    for gname in ("pooled", "normal<-abnormal", "abnormal<-normal"):
                        gi = g_map.get(gname)
                        if gi:
                            parts.append(
                                f"{gname}: {'PASS' if gi['passed'] else 'FAIL'} "
                                f"(`lo={gi['lower']:.4f}`)"
                            )
                    gate_s = (
                        f"{'; '.join(parts)} | "
                        f"`k={gp['k_pooled']:.1f}`, `gen={gp['x_generic_pct']:.0f}%`"
                    )
                else:
                    gate_s = "not run"
            else:
                tost_s = (
                    f"{tm['tost_verdict']} (s{tm['tost_step']}) / "
                    f"{pr['tost_verdict']} (s{pr['tost_step']})"
                )
                gm = tm.get("gate")
                if gm:
                    gate_s = (
                        f"{'PASS' if gm['passed'] else 'FAIL'} "
                        f"(`mean={gm['mean_degradation']:.4f}`, `lo={gm['lower']:.4f}` vs "
                        f"`δ={gm['delta']:g}`; "
                        f"`k={gm['k_pooled']:.1f}`, `gen={gm['x_generic_pct']:.0f}%`, "
                        f"spec_carried={gm['carried_by_generic']})"
                    )
                else:
                    gate_s = "not run"
            lines.append(
                f"| `{m}` | `{_fmt_f(r['mean_delta'])}` | `{tost_s}` | {gate_s} | "
                f"{r['wording']['text']} |"
            )
        lines.append("")

    _add_gated_table(
        "1. Type (i) `pick` (`A1 real` vs `A1 no_image`, `stripped`) — D-147 Gated",
        res["gated_contrasts"]["type_i_pick_stripped"],
    )
    _add_gated_table(
        "2. Type (ii) `pick` (`A1 real` vs `Bt no_image`, `stripped`) — D-147 Gated",
        res["gated_contrasts"]["type_ii_pick_stripped"],
    )
    _add_gated_table(
        "3. Mismatched §7.4 `pick` (`A1 real` vs `A1 opposite_label`, `stripped`) — D-147 Gated",
        res["gated_contrasts"]["mismatched_pick_stripped"],
        is_mm=True,
    )
    if "type_ii_e5_stripped" in res["gated_contrasts"]:
        _add_gated_table(
            "4. Type (ii) `e5` (`A1 real` vs `Bt no_image` `c600`, `stripped`) — D-147 Gated",
            res["gated_contrasts"]["type_ii_e5_stripped"],
        )

    p1b = res["d255_official_p1"]
    rg = p1b["p1_metrics"]["radgraph_partial"]
    dg = rg["dsp_group"]
    dc = rg["dsp_donor_cluster"]
    sw = rg["donor_vs_placebo_swap_test"]
    cl = rg["clean_pair_normal"]
    st = rg["changed_pairs_sign_table"]
    bhf = p1b["bh_reliance_family"]
    lines.extend(
        [
            "## 5. Official D-255 §7.8 `P1` RadGraph-XL DSP & §7.12 3-Member BH Reliance Family",
            f"- **Primary `P1` (`radgraph_partial` DSP, `n = {p1b['n_normal']}`, "
            f"`G = {dg['n_groups']}` D-037 groups, `{p1b['changed_normal_seed_pairs']}` changed "
            f"seed-pairs across `{p1b['changed_normal_cases']}` cases):** "
            f"`mean = {_fmt_f(dg['mean'])}`, `95% D-037 CI = {_fmt_iv(dg['ci95'], '+.5f')}`, "
            f"`90% CI = {_fmt_iv(dg['ci90'], '+.5f')}`, `SE = {_fmt_f(dg['se'], '.5f')}`, "
            f"`detectable (2.8xSE) = {_fmt_f(dg['detectable_2p8_se'], '.5f')}`, "
            f"`p_signflip = {_fmt_f(dg['p'], '.4g')}` (`MC SE = {_fmt_f(dg['p_mc_se'], '.4g')}`)",
            f"- **D-039 donor-cluster bootstrap (`{dc['n_donor_clusters']}` donor clusters):** "
            f"`95% CI = {_fmt_iv(dc['ci95'], '+.5f')}`",
            f"- **Exact within-case donor-vs-placebo swap test (`{sw['n_perm']}` swaps):** "
            f"`p_swap = {_fmt_f(sw['p'], '.4g')}` (`MC SE = {_fmt_f(sw['p_mc_se'], '.4g')}`)",
            f"- **Clean-pair supporting row (`n = {cl['n']}`, `G = {cl['n_groups']}`):** "
            f"`mean = {_fmt_f(cl['mean'])}`, `95% CI = {_fmt_iv(cl['ci95'], '+.5f')}`",
            f"- **Changed seed-pairs sign table (`n = {st['n_changed_seed_pairs']}`):** "
            f"DSP `+{st['dsp_pos']} / 0:{st['dsp_zero']} / -{st['dsp_neg']}` "
            f"(cond mean `{_fmt_f(st['cond_mean_dsp_changed'])}`); "
            f"DP `+{st['dp_pos']} / 0:{st['dp_zero']} / -{st['dp_neg']}` "
            f"(cond mean `{_fmt_f(st['cond_mean_dp_changed'])}`)",
            "",
            "### 3-Member Reliance Family (`BH q = 0.10`)",
            "| Cell | Mean | 95% D-037 CI | Raw `p` (`MC SE`) | BH step cut | `p_BH` | Rejected? |",
            "|---|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for mb in bhf["members"]:
        lines.append(
            f"| `{mb['name']}` | `{_fmt_f(mb['mean'], '+.6f')}` | "
            f"`{_fmt_iv(mb['ci95'], '+.6f')}` | "
            f"`{_fmt_f(mb['p_raw'], '.4g')}` (`{_fmt_f(mb['p_mc_se'], '.3g')}`) | "
            f"`{mb['bh_step_threshold']:.4f}` | `{mb['bh_adjusted']:.4f}` | "
            f"{'YES' if mb['bh_rejected'] else 'NO'} |"
        )
    lines.extend(
        [
            "",
            f"- **Official §7.12 Joint Label (Rule {bhf['joint_label_rule']}):** "
            f"{bhf['joint_label_text']}",
        ]
    )
    if bhf.get("modalens_descriptive_sentence"):
        lines.append(
            f"- **Supporting probability shift sentence:** {bhf['modalens_descriptive_sentence']}"
        )
    if bhf.get("probe_sentence"):
        lines.append(f"- **Linear probe sentence (§7.11):** {bhf['probe_sentence']}")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_step2_analysis(
    cfg: Config,
    root: Path,
    *,
    t_from: str,
    v_from: str,
    final_from: str,
    prep_from: str,
    d200_json: Path,
    d147_score_run: str,
    p1_radgraph_json: Path,
    n_boot: int | None = None,
    n_perm: int | None = None,
    perm_batch: int = 5000,
) -> Path:
    runs_dir = root / "runs"
    t_rec = json.loads(
        (root / "analysis" / t_from / "main_gen_result.json").read_text(encoding="utf-8")
    )
    final_res = json.loads(
        (root / "analysis" / final_from / "final_analysis_result.json").read_text(encoding="utf-8")
    )
    prep = json.loads(
        (root / "analysis" / prep_from / "step2_prep.json").read_text(encoding="utf-8")
    )
    d200_res = json.loads(Path(d200_json).read_text(encoding="utf-8"))
    if d200_res.get("sheet_sha256") != prep["d200"]["sheet_sha256"]:
        raise RuntimeError(
            "D-200 sheet_sha256 mismatch between d200_result.json and step2_prep.json!"
        )
    if int(d200_res.get("n", -1)) != int(prep["d200"]["n_rows"]):
        raise RuntimeError("D-200 row count mismatch between d200_result.json and step2_prep.json!")

    score_folder = runs_dir / d147_score_run
    if runs.read_status(score_folder) != runs.DONE:
        raise RuntimeError(f"D-147 score run {d147_score_run} is not done")
    all_pair_rows = _read_jsonl(score_folder / "scores.jsonl")
    p1_raw = json.loads(Path(p1_radgraph_json).read_text(encoding="utf-8"))

    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    n_b = int(n_boot if n_boot is not None else cfg.get("stats.bootstrap_resamples"))
    n_p = int(n_perm if n_perm is not None else cfg.get("stats.permutation_resamples"))
    alpha = float(cfg.get("analysis.alpha"))
    rate = float(cfg.get("analysis.positive_control")["rate"])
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
    tab_pick = T.load(runs_dir, split_folder, pick_sids, seed_list, primary_form="stripped")
    has_e5 = "type_ii_e5" in prep["comparators"]
    tab_e5 = None
    e5_sids: list[str] = []
    if has_e5:
        e5_sids = main_gen.select_score_runs(
            t_rec, view="e5", exclude_d055=True, require_complete=True
        )
        tab_e5 = T.load(runs_dir, split_folder, e5_sids, seed_list, primary_form="stripped")

    aid = runs.build_analysis_id(phase="main", what="step2")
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
            determinism="SeedSequence streams (D-158, D-212)",
            extra_meta={
                "t_from": t_from,
                "v_from": v_from,
                "final_from": final_from,
                "prep_from": prep_from,
                "d147_score_run": d147_score_run,
                "n_boot": n_b,
                "n_perm": n_p,
            },
        )
        rng_boot_ti = seeds.stream(cfg, "bootstrap", "final_intervals")
        rng_boot_tii = seeds.stream(cfg, "bootstrap", "type_ii")
        rng_boot_mm = seeds.stream(cfg, "bootstrap", "mismatched")
        rng_boot_mmd = seeds.stream(cfg, "bootstrap", "mismatched_donor")
        rng_two_lvl = seeds.stream(cfg, "bootstrap", "two_level")
        rng_perm_conf = seeds.stream(cfg, "permutation", "sign_flip_confirmatory")
        rng_perm_mm = seeds.stream(cfg, "permutation", "mismatched_family")

        idx_ti = TI.family_indices(copy.deepcopy(rng_boot_ti), tab_pick.cases.n_groups, n_b)
        idx_tii = TI.family_indices(copy.deepcopy(rng_boot_tii), tab_pick.cases.n_groups, n_b)
        idx_mm = TI.family_indices(copy.deepcopy(rng_boot_mm), tab_pick.cases.n_groups, n_b)

        gated: dict[str, Any] = {}

        # 1. Type (i) pick (stripped & raw) with A1 c240 no_image gate
        if "type_i_pick" in prep["comparators"]:
            for form in ("stripped", "raw"):
                pert_ti = _load_perturbed_for_comparator(
                    tab_pick,
                    all_pair_rows,
                    cmp_tag="type_i_pick",
                    cmp_meta=prep["comparators"]["type_i_pick"],
                    runs_dir=runs_dir,
                    comparator=T.NO_IMAGE,
                    rate=rate,
                    form=form,
                )
                g_fn, c_fn = _make_standard_gates(
                    tab_pick, pert_ti, comparator=T.NO_IMAGE, form=form, idx=idx_ti, margins=margins
                )
                gated[f"type_i_pick_{form}"] = TI.type_i(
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
                    form=form,
                    gate_fn=g_fn,
                    condition_fn=c_fn,
                    perm_batch=perm_batch,
                    worst_case_quantile=wc_q,
                )

        # 2. Type (ii) pick (stripped & raw) with Bt c240 no_image gate
        if "type_ii_pick" in prep["comparators"]:
            for form in ("stripped", "raw"):
                pert_tii = _load_perturbed_for_comparator(
                    tab_pick,
                    all_pair_rows,
                    cmp_tag="type_ii_pick",
                    cmp_meta=prep["comparators"]["type_ii_pick"],
                    runs_dir=runs_dir,
                    comparator=T.BT,
                    rate=rate,
                    form=form,
                )
                g_fn, c_fn = _make_standard_gates(
                    tab_pick, pert_tii, comparator=T.BT, form=form, idx=idx_tii, margins=margins
                )
                gated[f"type_ii_pick_{form}"] = TII.type_ii(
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
                    form=form,
                    gate_fn=g_fn,
                    condition_fn=c_fn,
                    perm_batch=perm_batch,
                    worst_case_quantile=wc_q,
                )

        # 3. Mismatched §7.4 pick (stripped): opposite_label pooled + per-dir + D-280 gates
        if "mismatched_pick" in prep["comparators"]:
            pert_mm = _load_perturbed_for_comparator(
                tab_pick,
                all_pair_rows,
                cmp_tag="mismatched_pick",
                cmp_meta=prep["comparators"]["mismatched_pick"],
                runs_dir=runs_dir,
                comparator=T.DONOR_OPP,
                rate=rate,
                form="stripped",
            )
            orig_mm = {m: tab_pick.values(m, T.DONOR_OPP, "stripped") for m in PRIMARIES}
            mm_gate_fn = Gt.make_masked_gate_fn(
                orig_mm, pert_mm, tab_pick.cases.group, idx_mm, margins, rate=rate
            )
            ent_s = V.entity_mask(tab_pick, T.IMAGE, "stripped")["mask"]
            gated["mismatched_pick_stripped"] = MM.mismatched(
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
                gate_fn=mm_gate_fn,
                strict=strict,
                grids=grids,
                perm_batch=perm_batch,
                entity_mask=ent_s,
                worst_case_quantile=wc_q,
            )

        # 4. Type (ii) e5 (stripped) with Bt c600 no_image gate
        if has_e5 and tab_e5 is not None:
            pert_e5 = _load_perturbed_for_comparator(
                tab_e5,
                all_pair_rows,
                cmp_tag="type_ii_e5",
                cmp_meta=prep["comparators"]["type_ii_e5"],
                runs_dir=runs_dir,
                comparator=T.BT,
                rate=rate,
                form="stripped",
            )
            g_fn, c_fn = _make_standard_gates(
                tab_e5, pert_e5, comparator=T.BT, form="stripped", idx=idx_tii, margins=margins
            )
            gated["type_ii_e5_stripped"] = TII.type_ii(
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
                gate_fn=g_fn,
                condition_fn=c_fn,
                perm_batch=perm_batch,
                worst_case_quantile=wc_q,
            )

        # Parity check: every primary mean_delta matches main-final-* to < 1e-12
        parity_max_diff = 0.0
        for cname, cblock in gated.items():
            if cname in final_res:
                for m in PRIMARIES:
                    d_new = float(cblock["metrics"][m]["mean_delta"])
                    d_old = float(final_res[cname]["metrics"][m]["mean_delta"])
                    diff = abs(d_new - d_old)
                    parity_max_diff = max(parity_max_diff, diff)
                    if diff > 1e-12:
                        raise RuntimeError(
                            f"parity drift on {cname}.{m}: {d_new} vs {d_old} (diff={diff})"
                        )

        d255_p1 = evaluate_p1_and_bh(
            tab_pick, p1_raw, final_res, cfg, n_boot=n_b, n_perm=n_p, perm_batch=perm_batch
        )

        result: dict[str, Any] = {
            "analysis_id": aid,
            "t_from": t_from,
            "v_from": v_from,
            "final_from": final_from,
            "prep_from": prep_from,
            "d147_score_run": d147_score_run,
            "n_cases": tab_pick.cases.n,
            "n_groups": tab_pick.cases.n_groups,
            "n_boot": n_b,
            "n_perm": n_p,
            "parity_max_mean_delta_diff_vs_final": parity_max_diff,
            "d200": d200_res,
            "gated_contrasts": gated,
            "d255_official_p1": d255_p1,
        }
        safe = MA._json_safe(result)
        (folder / "step2_result.json").write_text(
            json.dumps(safe, indent=2) + "\n", encoding="utf-8"
        )
        (folder / "step2_report.md").write_text(_format_step2_report(safe), encoding="utf-8")
        shutil.copyfile(d200_json, folder / "d200_result.json")
        shutil.copyfile(p1_radgraph_json, folder / "p1_radgraph_scores.json")

        pc_ids = [
            str(rid)
            for cmeta in prep["comparators"].values()
            for rid in cmeta["runs_by_seed"].values()
        ]
        runs.write_sources(
            folder,
            [t_from, v_from, final_from, prep_from, d147_score_run, *pc_ids],
        )
        runs.set_status(folder, runs.DONE)
        print(
            f"step2_analysis done: analysis/{aid} | parity_diff={parity_max_diff:.2e}",
            flush=True,
        )
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.analysis.step2", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--t-from", default="main-mgent-20261211-115922")
    p.add_argument("--v-from", default="main-mgenv-20261210-010525")
    p.add_argument("--final-from", default="main-final-20261212-213449")
    p.add_argument("--prep-from", required=True, help="main-step2prep-* analysis ID")
    p.add_argument("--d200-json", type=Path, required=True, help="verified d200_result.json")
    p.add_argument("--d147-score-run", required=True, help="main-score-pairs-d147-* run ID")
    p.add_argument(
        "--p1-radgraph-json", type=Path, required=True, help="p1_radgraph_scores.json path"
    )
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--n-perm", type=int, default=None)
    p.add_argument("--perm-batch", type=int, default=5000)
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)

    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    folder = run_step2_analysis(
        cfg,
        root,
        t_from=a.t_from,
        v_from=a.v_from,
        final_from=a.final_from,
        prep_from=a.prep_from,
        d200_json=a.d200_json,
        d147_score_run=a.d147_score_run,
        p1_radgraph_json=a.p1_radgraph_json,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
        perm_batch=a.perm_batch,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
