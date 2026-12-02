"""Tests for A26 paired statistical analysis & report (vlsft.aft_analysis)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vlsft import aft_analysis as AA
from vlsft import runs
from vlsft.train import load_cfg

SEEDS = (1000, 2000, 3000, 4000, 5000)
F6 = "c" * 40


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _make_split_csv(
    path: Path, n_t20: int = 24, n_t10: int = 12
) -> list[tuple[int, str, int, bool]]:
    """Build a synthetic split.csv with both T20/T10 slices, D-037 groups, and normal/abnormal."""
    rows: list[tuple[int, str, int, bool]] = []
    uid = 1
    for sl, cnt in (("T20", n_t20), ("T10", n_t10)):
        for i in range(cnt):
            gid = (uid - 1) // 2 + 1  # pairs share a D-037 duplicate group
            is_norm = (i % 3) != 0  # ~2/3 normal, ~1/3 abnormal
            rows.append((uid, sl, gid, is_norm))
            uid += 1
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(
            [
                "uid",
                "slice",
                "fold",
                "split_seed",
                "group_id",
                "group_size",
                "dup_stratum",
                "big_group",
                "label_normal",
                "mesh_stratum",
            ]
        )
        for u, sl, gid, is_norm in rows:
            w.writerow(
                [
                    u,
                    sl,
                    0,
                    42,
                    gid,
                    2,
                    "dup",
                    "false",
                    "true" if is_norm else "false",
                    "clean_normal" if is_norm else "abnormal_ref",
                ]
            )
    return rows


def _write_score_run(
    runs_dir: Path,
    score_id: str,
    gen_id: str,
    arm: str,
    seed: int,
    condition: str,
    case_rows: list[tuple[int, str, int, bool]],
    *,
    rouge_fn,
    rg_fn,
    green_fn,
    raw_offset: float = 0.0,
) -> None:
    sdir = runs_dir / score_id
    sdir.mkdir(parents=True)
    with (sdir / "scores.jsonl").open("w", encoding="utf-8") as fh:
        for uid, _sl, _gid, is_norm in case_rows:
            for form in ("stripped", "raw"):
                off = raw_offset if form == "raw" else 0.0
                r_val = rouge_fn(uid, seed, is_norm)
                g_val = rg_fn(uid, seed, is_norm)
                gr_val = green_fn(uid, seed, is_norm)
                rec = {
                    "run_id": gen_id,
                    "arm": arm,
                    "seed": seed,
                    "case_id": str(uid),
                    "split": "T",
                    "input_condition": condition,
                    "form": form,
                    "output_empty": False,
                    "hit_cap": False,
                    "too_short": False,
                    "rougeL_f1": None if r_val is None else r_val + off,
                    "radgraph_partial": None if g_val is None else g_val,
                    "green_sig_count": None if gr_val is None else gr_val,
                }
                fh.write(json.dumps(rec) + "\n")
    runs.set_status(sdir, runs.DONE)


def test_exact_252_and_paired_t() -> None:
    # Completely separated 5 vs 5 -> two-sided exact p = 2 / 252
    p = AA.exact_252([10, 11, 12, 13, 14], [1, 2, 3, 4, 5])
    assert p == pytest.approx(2.0 / 252.0, abs=1e-12)
    # Identical groups -> p = 1.0
    assert AA.exact_252([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    # paired_t zero-SD edge case
    pt0 = AA.paired_t([0.05] * 5)
    assert pt0["mean"] == pytest.approx(0.05) and pt0["low"] == pytest.approx(0.05)
    assert pt0["high"] == pytest.approx(0.05) and pt0["sd"] == 0.0
    # paired_t non-zero SD
    pt = AA.paired_t([0.02, 0.04, 0.06, 0.08, 0.10])
    assert pt["mean"] == pytest.approx(0.06)
    assert pt["low"] < 0.06 < pt["high"]


def test_green_orientation_fewer_errors_is_positive() -> None:
    arr = np.array([[1.0, 2.0]])
    assert np.array_equal(AA.orient(arr, "rougeL_f1"), arr)
    assert np.array_equal(AA.orient(arr, "radgraph_partial"), arr)
    assert np.array_equal(AA.orient(arr, "green_sig_count"), -arr)


def test_end_to_end_aft_analysis_views_strata_missing_and_degenerate(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ana_dir = tmp_path / "analysis"
    runs_dir.mkdir()
    ana_dir.mkdir()
    split_csv = tmp_path / "split.csv"
    rows = _make_split_csv(split_csv)
    by_slice = {
        "T20": [r for r in rows if r[1] == "T20"],
        "T10": [r for r in rows if r[1] == "T10"],
    }

    aft_gens, aft_scores, aft_models = [], [], []
    main_gens, main_scores, main_models = [], [], []

    # Planted signal:
    # - rougeL_f1: AFT final beats Main pick by +0.08 on NORMAL cases, 0.00 on ABNORMAL cases;
    #   raw form adds +0.01 on AFT final only so stripped vs raw differ.
    # - radgraph_partial: identical across all cells (tests D-209 degenerate_undetermined!).
    # - green_sig_count: AFT final has 0.30 FEWER errors than Main pick (positive oriented gain!),
    #   and uid=1 is missing (None) across ALL 5 seeds (tests zero-warning NaN handling!).
    # - A1 seed 1000 has pick == final (tests fallback mapping!).
    for seed in SEEDS:
        for arm in ("A1", "Bt"):
            eq = arm == "A1" and seed == 1000
            aft_models.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "lr": 2e-4,
                    "train_run": f"ablA26-train-{arm}-s{seed}",
                    "nll_run": f"ablA26-nll-{arm}-s{seed}",
                    "stop_reason": "cooldown_end",
                    "final_step": 1200,
                    "final_epoch": 10.0,
                    "final_checkpoint": "checkpoint-1200",
                    "final_f5_loss": 1.15,
                    "trigger_epochs": [3],
                    "resume_epochs": [],
                    "n_resumptions": 0,
                    "pick_epoch": 10.0 if eq else 2.0,
                    "pick_f5_loss": 0.91,
                    "pick_checkpoint": "checkpoint-1200" if eq else "checkpoint-240",
                    "pick_equals_final": eq,
                    "f5_replay": {"in_run_matches_f5": True, "f5_stop_reason": "cooldown_end"},
                }
            )
            main_models.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "train_run": f"main-train-{arm}-s{seed}",
                    "nll_run": f"main-nll-{arm}-s{seed}",
                    "checkpoint": "checkpoint-240",
                    "final_checkpoint": "checkpoint-600",
                    "best_epoch": 2.0,
                }
            )
            conds = ("real", "no_image") if arm == "A1" else ("no_image",)
            for sl in ("T20", "T10"):
                for cond in conds:
                    img_bonus = 0.03 if (arm == "A1" and cond == "real") else 0.0
                    # Main pick and Main e5
                    for mview in ("pick", "e5"):
                        e5_shift = 0.02 if mview == "e5" else 0.0
                        gid = f"main-gen-{arm}-s{seed}-{sl}-{cond}-{mview}"
                        sid = f"main-score-{arm}-s{seed}-{sl}-{cond}-{mview}"
                        main_gens.append(
                            {
                                "arm": arm,
                                "seed": seed,
                                "slice": sl,
                                "condition": cond,
                                "view": mview,
                                "repeat": None,
                                "gen_run": gid,
                                "result": "done",
                            }
                        )
                        main_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})
                        _write_score_run(
                            runs_dir,
                            sid,
                            gid,
                            arm,
                            seed,
                            cond,
                            by_slice[sl],
                            rouge_fn=lambda u, s, _n, ib=img_bonus, e5=e5_shift: (
                                0.50 + ib + e5 + 0.002 * (u % 5) + 0.001 * (s // 1000)
                            ),
                            rg_fn=lambda _u, _s, _n: 0.40,  # constant -> degenerate delta
                            green_fn=lambda u, s, _n, ib=img_bonus: (
                                None
                                if u == 1
                                else 1.50 - ib * 5 + 0.02 * (u % 3) + 0.01 * (s // 1000)
                            ),
                        )

                    # AFT final and pick (skipping pick when pick_equals_final)
                    # Planted non-zero GREEN schedule shift (+0.10 larger image benefit in AFT
                    # final: real has 0.10 fewer extra errors than Main's image bonus) + partial
                    # 1-of-5 seed missingness on uid=2 in A1 real seed 2000 (m8)!
                    for aview in ("final", "pick"):
                        if aview == "pick" and eq:
                            continue
                        is_fin = aview == "final"
                        extra_img = 0.10 if (is_fin and arm == "A1" and cond == "real") else 0.0
                        gid = f"ablA26-gen-{arm}-s{seed}-{sl}-{cond}-{aview}"
                        sid = f"ablA26-score-{arm}-s{seed}-{sl}-{cond}-{aview}"
                        aft_gens.append(
                            {
                                "arm": arm,
                                "seed": seed,
                                "slice": sl,
                                "condition": cond,
                                "view": aview,
                                "gen_run": gid,
                                "result": "done",
                            }
                        )
                        aft_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

                        def _aft_green(
                            u: int,
                            s: int,
                            _n: bool,
                            *,
                            ib: float = img_bonus,
                            fin: bool = is_fin,
                            ex: float = extra_img,
                            a: str = arm,
                            c: str = cond,
                        ) -> float | None:
                            if u == 1 or (
                                u == 2 and fin and a == "A1" and c == "real" and s == 2000
                            ):
                                return None
                            return (
                                1.50
                                - ib * 5
                                - (0.30 if fin else 0.0)
                                - ex
                                + 0.02 * (u % 3)
                                + 0.01 * (s // 1000)
                            )

                        _write_score_run(
                            runs_dir,
                            sid,
                            gid,
                            arm,
                            seed,
                            cond,
                            by_slice[sl],
                            rouge_fn=lambda u, s, norm, ib=img_bonus, fin=is_fin: (
                                0.50
                                + ib
                                + (0.08 if (fin and norm) else 0.0)
                                + 0.002 * (u % 5)
                                + 0.001 * (s // 1000)
                            ),
                            rg_fn=lambda _u, _s, _n: 0.40,
                            green_fn=_aft_green,
                            raw_offset=0.01 if is_fin else 0.0,
                        )

    aft_eval_dir = ana_dir / "ablA26-eval-20261202-010000"
    aft_eval_dir.mkdir()
    _json(
        aft_eval_dir / "aft_eval_result.json",
        {
            "phase": "ablA26",
            "views": ["final", "pick"],
            "f6_tag": F6,
            "models": aft_models,
            "gens": aft_gens,
            "scores": aft_scores,
        },
    )
    runs.set_status(aft_eval_dir, runs.DONE)

    main_t_dir = ana_dir / "main-mgent-20261201-230000"
    main_t_dir.mkdir()
    _json(
        main_t_dir / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": F6,
            "models": main_models,
            "gens": main_gens,
            "scores": main_scores,
        },
    )
    runs.set_status(main_t_dir, runs.DONE)

    rc = AA.main(
        [
            "--aft-eval",
            aft_eval_dir.name,
            "--main-t",
            main_t_dir.name,
            "--root",
            str(tmp_path),
            "--split-csv",
            str(split_csv),
            "--n-boot",
            "1000",
            "--n-perm",
            "1000",
            "--no-push",
        ]
    )
    assert rc == 0
    out_dir = sorted(ana_dir.glob("ablA26-analysis-*"))[-1]
    assert runs.read_status(out_dir) == runs.DONE
    res = json.loads((out_dir / "aft_analysis_result.json").read_text("utf-8"))
    report_md = (out_dir / "aft_analysis_report.md").read_text("utf-8")
    assert "Ablation A26" in report_md and "AFT final - AFT pick" in report_md
    assert "AFT final - Main e5" in report_md

    # Verify GREEN orientation + partial-seed missingness + non-zero schedule shift (m8)
    s_fin = res["forms"]["stripped"]["views"]["final"]
    g_a1 = s_fin["a1_real_vs_main_pick"]["metrics"]["green_sig_count"]
    # uid 1 missing everywhere + uid 2 missing in 1 of 5 seeds of AFT A1 real -> 36 - 2 = 34
    assert g_a1["n_complete"] == 34
    # ROUGE-L keeps all 36 cases (missingness is per-metric only, D-080/D-130)
    assert s_fin["a1_real_vs_main_pick"]["metrics"]["rougeL_f1"]["n_complete"] == 36
    # AFT A1 real has 0.30 + 0.10 = 0.40 fewer errors -> +0.40 diff
    assert g_a1["mean_diff"] == pytest.approx(0.40, abs=1e-6)
    assert g_a1["mean_a_raw"] < g_a1["mean_b_raw"]
    assert g_a1["p_252"] == pytest.approx(2.0 / 252.0)

    # Non-zero GREEN shift_type_i & shift_type_ii (+0.10 larger image benefit in AFT final!)
    sh1_g = s_fin["shift_type_i_vs_main_pick"]["metrics"]["green_sig_count"]
    sh2_g = s_fin["shift_type_ii_vs_main_pick"]["metrics"]["green_sig_count"]
    assert sh1_g["n_complete"] == 34 and sh1_g["mean_diff"] == pytest.approx(0.10, abs=1e-6)
    assert sh2_g["n_complete"] == 34 and sh2_g["mean_diff"] == pytest.approx(0.10, abs=1e-6)

    # Report includes un-gated caveat, p_perm, quality summary, and oriented Delta headers (m5)
    assert "un-gated" in report_md
    assert "p_perm (Holm-3)" in report_md
    assert "Quality & Missingness Summary" in report_md
    assert "Δ_i,AFT" in report_md

    # Verify D-209 degenerate metric handling (radgraph_partial identical everywhere)
    rg_a1 = s_fin["a1_real_vs_main_pick"]["metrics"]["radgraph_partial"]
    assert rg_a1["case_contrast"]["degenerate"] is True
    assert rg_a1["case_contrast"]["tost_verdict"] == "degenerate_undetermined"
    assert rg_a1["delta_star"] is None
    assert rg_a1["strict_within"] is False

    # Verify Normal vs Abnormal stratum split (ROUGE-L +0.08 on normal, 0.00 on abnormal)
    st_a1 = s_fin["strata_a1_real_vs_main_pick"]
    assert st_a1["normal"]["metrics"]["rougeL_f1"]["mean_diff"] == pytest.approx(0.08, abs=1e-6)
    assert st_a1["abnormal"]["metrics"]["rougeL_f1"]["mean_diff"] == pytest.approx(0.0, abs=1e-6)

    # Verify raw form sensitivity differs by +0.01 on ROUGE-L
    r_strip = s_fin["a1_real_vs_main_pick"]["metrics"]["rougeL_f1"]["mean_diff"]
    r_raw = res["forms"]["raw"]["views"]["final"]["a1_real_vs_main_pick"]["metrics"]["rougeL_f1"][
        "mean_diff"
    ]
    assert r_raw - r_strip == pytest.approx(0.01, abs=1e-6)

    # Verify secondary view pick fallback worked for A1 s1000 (pick_equals_final -> +0.40)
    s_pick = res["forms"]["stripped"]["views"]["pick"]
    pick_diffs = s_pick["a1_real_vs_main_pick"]["metrics"]["green_sig_count"]["seed_diffs"]
    assert pick_diffs[0] == pytest.approx(0.40, abs=1e-6)
    assert pick_diffs[1] == pytest.approx(0.0, abs=1e-6)

    # Refuses unfinished input eval folder
    runs.set_status(aft_eval_dir, "failed: crashed")
    with pytest.raises(AA.AFTAnalysisError, match="STATUS"):
        AA.main(
            [
                "--aft-eval",
                aft_eval_dir.name,
                "--main-t",
                main_t_dir.name,
                "--root",
                str(tmp_path),
                "--split-csv",
                str(split_csv),
                "--no-push",
            ]
        )


def test_fallback_views_pick_only_and_main_e5_and_holm3_and_strict_within(
    tmp_path: Path,
) -> None:
    # M3: --views pick only must NOT fallback to "final" even when pick_equals_final=True
    pick_only_rec = {
        "views": ["pick"],
        "models": [{"arm": "A1", "seed": 1000, "pick_equals_final": True}],
    }
    assert AA._aft_fallback_views(pick_only_rec, "A1", "pick") == {}
    both_rec = {
        "views": ["final", "pick"],
        "models": [{"arm": "A1", "seed": 1000, "pick_equals_final": True}],
    }
    assert AA._aft_fallback_views(both_rec, "A1", "pick") == {1000: "final"}

    # m8: _main_fallback_views when Main pick == e5
    main_rec = {
        "models": [
            {
                "arm": "A1",
                "seed": 1000,
                "checkpoint": "checkpoint-600",
                "final_checkpoint": "checkpoint-600",
            },
            {
                "arm": "A1",
                "seed": 2000,
                "checkpoint": "checkpoint-240",
                "final_checkpoint": "checkpoint-600",
            },
        ]
    }
    assert AA._main_fallback_views(main_rec, "A1", "e5") == {1000: "pick"}

    # m2 + m3: Holm-3 preserved with 1 unassessable primary; strict_within needs equivalent
    split_csv = tmp_path / "split.csv"
    rows = _make_split_csv(split_csv, n_t20=16, n_t10=8)
    cases = AA.load_test_cases(split_csv)
    n = len(rows)
    rng = np.random.default_rng(123)
    a_mats = {
        "rougeL_f1": np.full((n, 5), 0.50) + rng.normal(0, 0.005, (n, 5)),
        "radgraph_partial": np.full((n, 5), 0.40) + rng.normal(0, 0.005, (n, 5)),
        "green_sig_count": np.full((n, 5), np.nan),  # unassessable (< 2 complete cases)
    }
    b_mats = {
        "rougeL_f1": np.full((n, 5), 0.48) + rng.normal(0, 0.005, (n, 5)),
        "radgraph_partial": np.full((n, 5), 0.40) + rng.normal(0, 0.005, (n, 5)),
        "green_sig_count": np.full((n, 5), np.nan),
    }
    res = AA.compare_matrices(
        a_mats,
        b_mats,
        cases,
        margins={"rougeL_f1": 0.001, "radgraph_partial": 0.05, "green_sig_count": 0.15},
        strict_margins={"rougeL_f1": 0.0005, "radgraph_partial": 0.04, "green_sig_count": 0.10},
        alpha=0.05,
        ci_level=0.95,
        ci_method="percentile",
        tost_methods=("studentized", "percentile"),
        n_boot=1000,
        n_perm=1000,
        rng_boot=np.random.default_rng(1),
        rng_perm=np.random.default_rng(2),
    )
    assert res["metrics"]["green_sig_count"]["assessed"] is False
    # Holm-3: smallest p_252 is multiplied by 3 (NOT 2!)
    r_m = res["metrics"]["rougeL_f1"]
    assert r_m["p_252_holm"] == pytest.approx(min(1.0, 3.0 * r_m["p_252"]))
    # m3: rougeL_f1 fails TOST (diff ~ +0.02 vs margin 0.001) -> strict_within MUST be False
    # even if strict_margin were wider; radgraph_partial passes TOST at step 1 (equivalent).
    assert r_m["case_contrast"]["tost_verdict"] != "equivalent"
    assert r_m["strict_within"] is False
    # Also verify a Holm-stopped metric (not_tested_holm_stopped) cannot claim strict_within
    # even when its own tost_interval sits inside strict_margins!
    res2 = AA.compare_matrices(
        a_mats,
        b_mats,
        cases,
        margins={"rougeL_f1": 0.001, "radgraph_partial": 0.0005, "green_sig_count": 0.15},
        strict_margins={"rougeL_f1": 0.50, "radgraph_partial": 0.50, "green_sig_count": 0.10},
        alpha=0.05,
        ci_level=0.95,
        ci_method="percentile",
        tost_methods=("studentized", "percentile"),
        n_boot=1000,
        n_perm=1000,
        rng_boot=np.random.default_rng(1),
        rng_perm=np.random.default_rng(2),
    )
    rg2 = res2["metrics"]["radgraph_partial"]
    r2 = res2["metrics"]["rougeL_f1"]
    assert rg2["case_contrast"]["tost_verdict"] != "equivalent" and rg2["strict_within"] is False
    assert r2["case_contrast"]["tost_verdict"] == "not_tested_holm_stopped"
    assert r2["strict_within"] is False


def test_input_validation_rejects_bad_phase_f6_bool_and_zero_perm(tmp_path: Path) -> None:
    ana_dir = tmp_path / "analysis"
    runs_dir = tmp_path / "runs"
    ana_dir.mkdir()
    runs_dir.mkdir()
    split_csv = tmp_path / "split.csv"
    rows = _make_split_csv(split_csv, n_t20=4, n_t10=4)

    # Boolean metric value in scores.jsonl is rejected (m4)
    sdir = runs_dir / "bad-score"
    sdir.mkdir()
    (sdir / "scores.jsonl").write_text(
        json.dumps(
            {
                "arm": "A1",
                "seed": 1000,
                "case_id": str(rows[0][0]),
                "split": "T",
                "input_condition": "real",
                "form": "stripped",
                "rougeL_f1": True,
                "radgraph_partial": 0.5,
                "green_sig_count": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    runs.set_status(sdir, runs.DONE)
    case_idx = {str(r[0]): i for i, r in enumerate(rows)}
    with pytest.raises(AA.AFTAnalysisError, match="boolean"):
        AA._load_score_files(
            runs_dir, ["bad-score"], "stripped", case_idx, arm="A1", seed=1000, condition="real"
        )

    # Wrong phase & f6_tag mismatch rejected in main() (m4)
    a_dir = ana_dir / "ablA26-eval-bad"
    m_dir = ana_dir / "main-mgent-ok"
    a_dir.mkdir()
    m_dir.mkdir()
    _json(a_dir / "aft_eval_result.json", {"phase": "wrong", "f6_tag": F6})
    _json(m_dir / "main_gen_result.json", {"stage": "T", "f6_tag": F6})
    runs.set_status(a_dir, runs.DONE)
    runs.set_status(m_dir, runs.DONE)
    with pytest.raises(AA.AFTAnalysisError, match="phase"):
        AA.main(
            [
                "--aft-eval",
                a_dir.name,
                "--main-t",
                m_dir.name,
                "--root",
                str(tmp_path),
                "--split-csv",
                str(split_csv),
                "--no-push",
            ]
        )
    _json(a_dir / "aft_eval_result.json", {"phase": "ablA26", "f6_tag": "b" * 40})
    with pytest.raises(AA.AFTAnalysisError, match="F6 tag mismatch"):
        AA.main(
            [
                "--aft-eval",
                a_dir.name,
                "--main-t",
                m_dir.name,
                "--root",
                str(tmp_path),
                "--split-csv",
                str(split_csv),
                "--no-push",
            ]
        )

    # N2: --n-perm 0 raises StatsError (not ZeroDivisionError)
    cfg = load_cfg("A1", "ablation", False)
    cases = AA.load_test_cases(split_csv)
    with pytest.raises(AA.StatsError, match="n_perm"):
        AA.run_aft_analysis(
            {"views": ["final"]},
            {"gens": []},
            runs_dir=runs_dir,
            cases=cases,
            cfg=cfg,
            n_boot=1000,
            n_perm=0,
        )


def test_load_cfg_has_a26_seed_streams_and_d231_freeze_intact() -> None:
    cfg = load_cfg("A1", "ablation", False)
    from vlsft import d023_read, seeds

    r1 = seeds.stream(cfg, "bootstrap", "a26_ablation")
    r2 = seeds.stream(cfg, "permutation", "a26_ablation")
    assert math.isfinite(float(r1.random())) and math.isfinite(float(r2.random()))
    # Verify D-231 freeze is intact (m8)
    d023_read.check_freeze(load_cfg("A1", "main", False), repo=AA.REPO)


def test_index_scores_skips_d055_passes() -> None:
    rec = {
        "gens": [
            {
                "arm": "A1",
                "seed": 1000,
                "slice": sl,
                "condition": "real",
                "view": "pick",
                "repeat": None,
                "gen_run": f"g-{sl}",
                "result": "done",
            }
            for sl in ("T20", "T10")
        ]
        + [
            {
                "arm": "A1",
                "seed": 1000,
                "slice": sl,
                "condition": "real",
                "view": "pick",
                "repeat": None,
                "is_d055": True,
                "gen_run": f"g-d055-{sl}",
                "result": "done",
            }
            for sl in ("T20", "T10")
        ],
        "scores": [
            {"gen_run": "g-T20", "score_run": "s-T20", "result": "done"},
            {"gen_run": "g-T10", "score_run": "s-T10", "result": "done"},
            {"gen_run": "g-d055-T20", "score_run": "s-d055-T20", "result": "done"},
            {"gen_run": "g-d055-T10", "score_run": "s-d055-T10", "result": "done"},
        ],
    }
    got = AA._index_scores_from_record(
        rec, view="pick", arm="A1", condition="real", main_seeds=[1000]
    )
    assert got == {1000: ["s-T20", "s-T10"]}
