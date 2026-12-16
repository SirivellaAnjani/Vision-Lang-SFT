"""Offline CPU unit tests for Ablation A15 (D-168: trained image-only arm)."""

from __future__ import annotations

import csv
import io
import json
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from conftest import CONFIGS, REPO
from vlsft import a15_analysis, a15_eval, donor_rows, generate, nll, runs, schema
from vlsft import model as M
from vlsft.config import load_config
from vlsft.data.cohort import Case
from vlsft.train import load_cfg, require_train_keys, stage_for

NOW = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)


def _fake_case(uid: int, *, normal: bool = True, color: int = 128) -> Case:
    pytest.importorskip("PIL")
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (28, 28), color).save(buf, format="PNG")
    imp = "No acute cardiopulmonary process." if normal else "Cardiomegaly and pleural effusion."
    return Case(
        uid=uid,
        findings=f"SECRET FINDINGS {uid}: heart size enlarged and lungs clear.",
        impression=imp,
        impression_published=imp,
        mesh="normal" if normal else "Cardiomegaly/mild;Pleural Effusion/left",
        label_normal=normal,
        mesh_stratum="clean_normal" if normal else "abnormal_ref",
        frontal=buf.getvalue(),
        frontal_bytes_sha256=f"f{uid:063d}",
        frontal_pixel_sha256=f"p{uid:063d}",
        frontal_width=28,
        frontal_height=28,
        lateral_bytes_sha256=None,
        lateral_pixel_sha256=None,
    )


# ----- 1. Config, phase naming, and core arm guards -----


def test_a15_config_loads_and_passes_ablation_train_keys() -> None:
    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A15.yaml", stage="ablation", pilot=False
    )
    require_train_keys(cfg, "a15 training")
    assert cfg.get("arm.label") == "A15"
    assert cfg.get("arm.input_conditions") == ["image_only"]
    assert cfg.get("merger.train") is True
    assert cfg.get("merger.lr") == 1.0e-5
    assert cfg.get("passes.medoid") is False
    assert cfg.get("optim.lr") == 2.0e-4


def test_a15_phase_stage_and_run_id_lengths() -> None:
    assert stage_for("a15") == "ablation"
    runs.check_phase_matches_stage("a15", "ablation")
    with pytest.raises(runs.RunIdError):
        runs.check_phase_matches_stage("a15", "main")
    with pytest.raises(runs.RunIdError):
        runs.check_phase_matches_stage("a15", "pilot")

    for stage, variant in (
        ("train", "lr2p5e-5"),
        ("nll", "V-lr2p5e-5"),
        ("gen", "imgonly-c240"),
        ("gen", "mism-opp-c240"),
        ("score", "all"),
        ("score", "pairs-normtmpl"),
    ):
        rid = runs.build_run_id(
            phase="a15", stage=stage, arm="A15", seed=1000, variant=variant, cfg6="abcdef", now=NOW
        )
        assert rid.startswith(f"a15-{stage}-")
        assert len(rid) <= runs.MAX_ID_LENGTH
    for what in ("p7a15cos", "eval", "analysis"):
        aid = runs.build_analysis_id(phase="a15", what=what, now=NOW)
        assert aid.startswith(f"a15-{what}-") and len(aid) <= runs.MAX_ID_LENGTH


def test_a15_rows_exclude_findings_and_enforce_arm_isolation() -> None:
    c = _fake_case(101, normal=False)
    assert M.arm_has_image("A15") is True
    assert M.arm_own_condition("A15") == "image_only"
    assert M.EXPECTED_3B["A15"] == M.EXPECTED_3B["A1"] == 66_642_176

    rows = M.make_rows([c], "A15")
    assert len(rows) == 1
    r = rows[0]
    assert r["input_condition"] == "image_only"
    assert len(r["images"]) == 1
    assert r["prompt"][1]["content"] == "impression:"
    assert "SECRET FINDINGS" not in r["prompt"][1]["content"]

    # CaseDataset defaults to image_only for A15
    ds = M.CaseDataset([c], "A15")
    item = ds[0]
    assert item["prompt"][1]["content"] == "impression:"
    assert len(item["images"]) == 1

    # A15 strictly refuses findings-included or no-image conditions
    for bad_cond in ("real", "no_image", "medoid"):
        with pytest.raises(M.ModelCheckError):
            M.make_rows([c], "A15", bad_cond)
        with pytest.raises(SystemExit):
            nll.resolve_condition("A15", bad_cond)

    # A15 allows image_only and donor conditions in nll
    assert nll.resolve_condition("A15", None) == "image_only"
    assert nll.resolve_condition("A15", "opposite_label") == "opposite_label"

    # A1 and Bt refuse image_only in nll
    for arm in ("A1", "Bt"):
        with pytest.raises(SystemExit):
            nll.resolve_condition(arm, "image_only")


def test_a15_donor_row_uses_image_only_prompt_with_donor_image() -> None:
    rec = _fake_case(101, normal=True, color=10)
    don = _fake_case(202, normal=False, color=240)
    row = donor_rows.donor_row(rec, don, "A15")
    assert row["input_condition"] == "image_only"
    assert row["prompt"][1]["content"] == "impression:"
    assert "SECRET FINDINGS" not in row["prompt"][1]["content"]
    assert row["donor_case_id"] == "202"
    # Image pixel matches donor (240), not recipient (10)
    assert row["images"][0].getpixel((0, 0)) == 240

    # generation_rows logs frontal_image_id for both image_only and donor
    base_kw = {
        "run_id": "a15-gen-A15-s1000-imgonly-c240-20261216-120000-abcdef",
        "parent_run": "a15-train-A15-s1000-lr2e-4-20261216-120000-abcdef",
        "checkpoint": "checkpoint-240",
        "arm": "A15",
        "seed": 1000,
        "split": "T",
        "cases": [rec],
        "outs": [{"ids": [1, 2], "output": "No acute disease.", "hit_cap": False, "seconds": 0.1}],
        "dec": {"do_sample": False, "max_new_tokens": 128},
    }
    own_rows = generate.generation_rows(condition="image_only", **base_kw)
    schema.validate_generation_row(own_rows[0])
    assert own_rows[0]["input_condition"] == "image_only"
    assert own_rows[0]["frontal_image_id"] == rec.frontal_bytes_sha256

    don_rows = generate.generation_rows(
        condition="opposite_label", donor_of={"101": "202"}, donor_pool={"202": don}, **base_kw
    )
    schema.validate_generation_row(don_rows[0])
    assert don_rows[0]["input_condition"] == "donor"
    assert don_rows[0]["donor_pass"] == "opposite_label"
    assert don_rows[0]["frontal_image_id"] == don.frontal_bytes_sha256


# ----- 2. Synthetic tree fixture for a15_eval & a15_analysis -----


def _build_split_v1(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[int]]:
    """Create a tiny frozen split-v1 folder with R (6 cases), V (4 cases), T20 (6), T10 (6)."""
    split_dir = root / "data" / "processed" / "split-v1"
    split_dir.mkdir(parents=True)
    # 12 test cases across 6 D-037 groups (6 normal, 6 abnormal)
    split_rows = []
    ref_rows = []
    # R cases (modal = "No acute cardiopulmonary process." x4 vs 2 others)
    for uid in range(1, 7):
        norm = uid <= 4
        imp = "No acute cardiopulmonary process." if norm else f"Focal opacity {uid}."
        split_rows.append(
            {
                "uid": uid,
                "slice": "R",
                "group_id": uid,
                "label_normal": str(norm),
                "mesh_stratum": "clean_normal" if norm else "abnormal_ref",
                "dup_stratum": "singleton",
                "big_group": "False",
            }
        )
        ref_rows.append({"case_id": uid, "slice": "R", "impression": imp, "group_id": uid})
    # V cases
    v_uids = [10, 11, 12, 13]
    for uid in v_uids:
        norm = uid % 2 == 0
        imp = "No acute cardiopulmonary process." if norm else "Mild cardiomegaly."
        split_rows.append(
            {
                "uid": uid,
                "slice": "V",
                "group_id": uid,
                "label_normal": str(norm),
                "mesh_stratum": "clean_normal" if norm else "abnormal_ref",
                "dup_stratum": "singleton",
                "big_group": "False",
            }
        )
        ref_rows.append({"case_id": uid, "slice": "V", "impression": imp, "group_id": uid})
    # Test cases: 6 in T20 (101..106), 6 in T10 (201..206)
    test_uids = [101, 102, 103, 104, 105, 106, 201, 202, 203, 204, 205, 206]
    for idx, uid in enumerate(test_uids):
        sl = "T20" if uid < 200 else "T10"
        norm = idx % 2 == 0
        gid = 500 + (idx // 2)  # 6 distinct D-037 groups
        imp = "No acute cardiopulmonary process." if norm else f"Cardiomegaly case {uid}."
        split_rows.append(
            {
                "uid": uid,
                "slice": sl,
                "group_id": gid,
                "label_normal": str(norm),
                "mesh_stratum": "clean_normal" if norm else "abnormal_ref",
                "dup_stratum": "multi",
                "big_group": "False",
            }
        )
        ref_rows.append({"case_id": uid, "slice": sl, "impression": imp, "group_id": gid})

    with (split_dir / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(split_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(split_rows)
    with (split_dir / "references.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in ref_rows:
            fh.write(json.dumps(r) + "\n")
    monkeypatch.setattr(M, "frozen_split", lambda _cfg, _root: split_dir)
    return split_dir, v_uids


def _make_train_and_nll(
    root: Path, seed: int, v_uids: list[int], *, best_step: int = 240, lr: float = 2e-4
) -> tuple[str, str]:
    cfg = load_cfg("A15", "ablation", False)
    tr_id = f"a15-train-A15-s{seed}-lr2e-4-20261216-000{seed // 1000:03d}-abcdef"
    tr_dir = root / "runs" / tr_id
    tr_dir.mkdir(parents=True)
    steps = [60, 120, 180, 240, 300, 360, 420, 480, 540, 600]
    ckpts = [f"checkpoint-{s}" for s in steps]
    for c in ckpts:
        (tr_dir / "checkpoints" / c).mkdir(parents=True)
    (tr_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg.to_nested(), sort_keys=True), encoding="utf-8"
    )
    meta = {
        "run_id": tr_id,
        "arm": "A15",
        "seed": seed,
        "phase": "a15",
        "variant": "lr2e-4",
        "stage": "ablation",
        "pilot": False,
        "lr": lr,
        "merger_lr": 1e-5,
        "sched": "cosine",
        "steps_per_epoch": 120,
        "save_steps": 60,
        "max_steps": 600,
        "n_train": 6,
        "n_eval": 4,
        "train_case_ids": [1, 2, 3, 4, 5, 6],
    }
    (tr_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (tr_dir / "train_summary.json").write_text(
        json.dumps({"checkpoints": ckpts}, indent=2) + "\n", encoding="utf-8"
    )
    with (tr_dir / "metrics.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for s in range(1, 61):
            fh.write(
                json.dumps({"step": s, "loss": max(0.5, 2.0 - 0.02 * s), "grad_norm": 0.5}) + "\n"
            )
    runs.set_status(tr_dir, runs.DONE)

    nll_id = f"a15-nll-A15-s{seed}-V-lr2e-4-20261216-010{seed // 1000:03d}-abcdef"
    nll_dir = root / "runs" / nll_id
    nll_dir.mkdir(parents=True)
    (nll_dir / "run_meta.json").write_text(
        json.dumps({"parent_run": tr_id, "arm_own_condition": True}) + "\n", encoding="utf-8"
    )
    (nll_dir / "nll_summary.json").write_text(json.dumps({"slice": "V"}) + "\n", encoding="utf-8")
    with (nll_dir / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        for step in [0, *steps]:
            loss = (
                2.5
                if step == 0
                else (0.95 if step == best_step else 1.2 + abs(step - best_step) / 1000.0)
            )
            for uid in v_uids:
                w.writerow([step, uid, repr(loss * 10.0), 10])
    runs.set_status(nll_dir, runs.DONE)
    return tr_id, nll_id


def test_normtmpl_pairs_and_cache_fingerprint_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_dir, _ = _build_split_v1(tmp_path, monkeypatch)
    modal_text, meta = a15_eval.modal_train_impression(split_dir)
    assert modal_text == "No acute cardiopulmonary process."
    assert meta["modal_count"] == 4 and meta["n_train"] == 6
    assert "No acute" not in json.dumps(meta)  # D-143: zero raw text in metadata

    pairs_path = tmp_path / "pairs.jsonl"
    nt = a15_eval.write_normtmpl_pairs(split_dir, pairs_path)
    assert nt["n_test"] == 12
    # Loadable cleanly by M5 score/vlsft_score/load.py
    from vlsft_score import load as score_load

    loaded_pairs, info = score_load.load_pairs(pairs_path)
    assert len(loaded_pairs) == 12 and info.rows == 12

    # Fingerprint-aware cache discovery skips mismatched caches (BUG-FIR-18 + T-CACHE-7)
    runs_dir = tmp_path / "runs"
    for sid, fp in (
        ("main-score-A1-s1000-all-20261211-000001-abcdef", "fp_good"),
        ("main-score-A1-s2000-all-20261211-000002-abcdef", "fp_good"),
        ("main-score-A1-s3000-all-20261201-000003-abcdef", "fp_old"),
        ("a15-score-A15-s1000-all-20261216-000001-abcdef", "fp_good"),
        ("tier1-score-pairs-s0-normtmpl-20261216-000001-abcdef", "fp_good"),
    ):
        d = runs_dir / sid
        d.mkdir(parents=True)
        (d / "pair_cache.jsonl").write_text(
            json.dumps({"header": {"fingerprint": fp}}) + "\n", encoding="utf-8"
        )
        runs.set_status(d, runs.DONE)

    got = a15_eval.collect_matching_caches(
        tmp_path, seed_caches=["main-score-A1-s1000-all-20261211-000001-abcdef"]
    )
    assert "main-score-A1-s2000-all-20261211-000002-abcdef" in got
    assert "a15-score-A15-s1000-all-20261216-000001-abcdef" in got
    assert "tier1-score-pairs-s0-normtmpl-20261216-000001-abcdef" in got
    assert "main-score-A1-s3000-all-20261201-000003-abcdef" not in got


def test_a15_eval_and_analysis_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full offline synthetic pipeline: pick_a15_models -> a15_eval_job -> a15_analysis_job."""
    _split_dir, v_uids = _build_split_v1(tmp_path, monkeypatch)
    (tmp_path / "analysis").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scratch").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    monkeypatch.setattr(runs, "pin_code", lambda _repo=REPO: "a" * 40)

    # 5 A15 seeds; seed 5000 picks e5 (checkpoint-600) to test e5 alias deduplication!
    seeds = [1000, 2000, 3000, 4000, 5000]
    for s in seeds:
        _make_train_and_nll(tmp_path, s, v_uids, best_step=600 if s == 5000 else 240)

    # Donor map run
    dm_id = "main-prep-A1-s7001-donormap-20261210-000000-abcdef"
    dm_dir = tmp_path / "runs" / dm_id
    dm_dir.mkdir(parents=True)
    (dm_dir / "donor_map_opposite_label.csv").write_text(
        "recipient_uid,donor_uid\n101,102\n", encoding="utf-8"
    )
    runs.set_status(dm_dir, runs.DONE)

    # Main Stage-T synthetic runs (A1 real + Bt no_image at pick & e5)
    t_slices_uids = {"T20": [101, 102, 103, 104, 105, 106], "T10": [201, 202, 203, 204, 205, 206]}
    main_passes: list[dict[str, Any]] = []
    main_scores: list[dict[str, Any]] = []
    main_models: list[dict[str, Any]] = []

    def _write_fake_gen_and_score(
        gid: str,
        sid: str,
        *,
        arm: str,
        seed: int,
        _cond: str,
        uids: list[int],
        base_rouge: float,
        base_green: float,
        out_fn,
    ) -> None:
        gdir = tmp_path / "runs" / gid
        gdir.mkdir(parents=True, exist_ok=True)
        with (gdir / "generations.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for u in uids:
                fh.write(
                    json.dumps(
                        {
                            "run_id": gid,
                            "arm": arm,
                            "seed": seed,
                            "case_id": str(u),
                            "output": out_fn(u),
                            "hit_cap": False,
                        }
                    )
                    + "\n"
                )
        (gdir / "gen_summary.json").write_text(
            json.dumps({"n": len(uids), "cap_hits": 0, "empty": 0}) + "\n", encoding="utf-8"
        )
        runs.set_status(gdir, runs.DONE)

        sdir = tmp_path / "runs" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        with (sdir / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for form in ("stripped", "raw"):
                for idx_u, u in enumerate(uids):
                    bump = 0.01 * (idx_u % 3)
                    row = {
                        "run_id": gid,
                        "arm": arm,
                        "seed": seed,
                        "case_id": str(u),
                        "form": form,
                        "rougeL_f1": base_rouge + bump,
                        "radgraph_partial": base_rouge - 0.05 + bump,
                        "green_sig_count": max(0.0, base_green - 0.02 * (idx_u % 2)),
                        "green_sig_a": 0.2,
                        "green_sig_b": max(0.0, base_green - 0.2),
                        "green_sig_c": 0.0,
                        "green_sig_d": 0.0,
                        "green_sig_e": 0.0,
                        "green_sig_f": 0.0,
                        "bertscore_f1": base_rouge,
                        "radeval_bertscore": base_rouge,
                        "radgraph_simple": base_rouge - 0.04,
                        "radgraph_complete": base_rouge - 0.06,
                        "radgraph_relation_f1": base_rouge - 0.08,
                        "chexbert_acc_all": 0.85,
                        "chexbert_acc_top5": 0.88,
                        "ratescore": base_rouge,
                        "srrbert": base_rouge,
                        "green_score": max(0.0, 1.0 - 0.3 * base_green),
                        "green_insig_count": 0.1,
                        "green_matched": 1.5,
                        "green_total_count": base_green + 0.1,
                    }
                    fh.write(json.dumps(row) + "\n")
        (sdir / "pair_cache.jsonl").write_text(
            json.dumps({"header": {"fingerprint": "fp_v3"}}) + "\n", encoding="utf-8"
        )
        runs.set_status(sdir, runs.DONE)

    for arm, cond, base_r, base_g in (("A1", "real", 0.62, 0.60), ("Bt", "no_image", 0.63, 0.61)):
        for s in seeds:
            main_models.append(
                {
                    "arm": arm,
                    "seed": s,
                    "checkpoint": "checkpoint-240",
                    "final_checkpoint": "checkpoint-600",
                }
            )
            for ckpt, tag, view in (
                ("checkpoint-240", "c240", "pick"),
                ("checkpoint-600", "c600", "e5"),
            ):
                for sl, uids in t_slices_uids.items():
                    gid = f"main-gen-{arm}-s{s}-{tag}-{sl}-20261211-000001-abcdef"
                    sid = f"main-score-{arm}-s{s}-{tag}-{sl}-20261211-000002-abcdef"
                    _write_fake_gen_and_score(
                        gid,
                        sid,
                        arm=arm,
                        seed=s,
                        _cond=cond,
                        uids=uids,
                        base_rouge=base_r,
                        base_green=base_g,
                        out_fn=lambda u: (
                            "No acute cardiopulmonary process."
                            if u % 2 == 1
                            else "Mild cardiomegaly."
                        ),
                    )
                    main_passes.append(
                        {
                            "arm": arm,
                            "seed": s,
                            "condition": cond,
                            "checkpoint": ckpt,
                            "view": view,
                            "slice": sl,
                            "repeat": None,
                            "is_d055": False,
                            "gen_run": gid,
                            "result": "done",
                        }
                    )
                    main_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

    # Append D-055 sensitivity decoys for A1 s1000 AFTER primary passes (must be excluded! C-3)
    for sl, uids in t_slices_uids.items():
        d_gid = f"main-gen-A1-s1000-c240-mlr1e-4-{sl}-20261211-000099-abcdef"
        d_sid = f"main-score-A1-s1000-c240-mlr1e-4-{sl}-20261211-000099-abcdef"
        _write_fake_gen_and_score(
            d_gid,
            d_sid,
            arm="A1",
            seed=1000,
            _cond="real",
            uids=uids,
            base_rouge=0.01,
            base_green=9.99,
            out_fn=lambda _u: "DECOY D055",
        )
        main_passes.append(
            {
                "arm": "A1",
                "seed": 1000,
                "condition": "real",
                "checkpoint": "checkpoint-240",
                "view": "pick",
                "slice": sl,
                "repeat": None,
                "is_d055": True,
                "gen_run": d_gid,
                "result": "done",
            }
        )
        main_scores.append({"gen_run": d_gid, "score_run": d_sid, "result": "done"})

    main_t_id = "main-mgent-20261211-115922"
    mt_dir = tmp_path / "analysis" / main_t_id
    mt_dir.mkdir(parents=True)
    (mt_dir / "main_gen_result.json").write_text(
        json.dumps(
            {
                "stage": "T",
                "f6_tag": "a" * 40,
                "models": main_models,
                "carried_scores": main_scores[:4],
                "gens": main_passes,
                "scores": main_scores[4:],
            }
        ),
        encoding="utf-8",
    )
    runs.set_status(mt_dir, runs.DONE)

    # Fake subprocess runner for a15_eval_job
    counter = [0]

    def fake_runner(cmd: list[str], *, out_file: Path, **_kw: Any):
        counter[0] += 1
        c = counter[0]
        if "-m" in cmd and "vlsft.generate" in cmd:
            sl = cmd[cmd.index("--slice") + 1]
            cond = cmd[cmd.index("--condition") + 1]
            ckpt = cmd[cmd.index("--checkpoint") + 1]
            tr = Path(cmd[cmd.index("--train-run") + 1]).name
            seed = int(tr.split("-s")[1].split("-")[0])
            gid = f"a15-gen-A15-s{seed}-{cond[:3]}-{ckpt.split('-')[1]}-{sl}-{c:02d}"
            gdir = tmp_path / "runs" / gid
            gdir.mkdir(parents=True)
            uids = t_slices_uids[sl]
            # Real A15 predicts abnormal on even uids; opposite_label swaps predictions!
            with (gdir / "generations.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
                for u in uids:
                    if cond == "opposite_label":
                        txt = (
                            "Mild cardiomegaly."
                            if u % 2 == 1
                            else "No acute cardiopulmonary process."
                        )
                    else:
                        txt = (
                            "No acute cardiopulmonary process."
                            if u % 2 == 1
                            else "Mild cardiomegaly."
                        )
                    fh.write(
                        json.dumps(
                            {
                                "run_id": gid,
                                "arm": "A15",
                                "seed": seed,
                                "case_id": str(u),
                                "output": txt,
                                "hit_cap": False,
                            }
                        )
                        + "\n"
                    )
            (gdir / "gen_summary.json").write_text(
                json.dumps({"n": len(uids), "cap_hits": 0, "empty": 0}) + "\n", encoding="utf-8"
            )
            runs.set_status(gdir, runs.DONE)
            out_file.write_text(str(gdir) + "\n", encoding="utf-8")
            return gdir, 0

        # Scoring step
        if "pairs" in cmd:
            sid = f"a15-score-pairs-s0-normtmpl-{c:02d}"
            sdir = tmp_path / "runs" / sid
            sdir.mkdir(parents=True)
            all_uids = [*t_slices_uids["T20"], *t_slices_uids["T10"]]
            with (sdir / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
                for form in ("stripped", "raw"):
                    for u in all_uids:
                        # Normal template: high on normal (odd), low on abnormal (even)
                        r_val = 0.70 if u % 2 == 1 else 0.15
                        g_val = 0.20 if u % 2 == 1 else 2.20
                        fh.write(
                            json.dumps(
                                {
                                    "case_id": str(u),
                                    "form": form,
                                    "rougeL_f1": r_val,
                                    "radgraph_partial": r_val - 0.05,
                                    "green_sig_count": g_val,
                                    "green_sig_a": 0.1,
                                    "green_sig_b": g_val - 0.1,
                                    "green_sig_c": 0.0,
                                    "green_sig_d": 0.0,
                                    "green_sig_e": 0.0,
                                    "green_sig_f": 0.0,
                                    "bertscore_f1": r_val,
                                    "radeval_bertscore": r_val,
                                    "radgraph_simple": r_val,
                                    "radgraph_complete": r_val,
                                    "radgraph_relation_f1": r_val,
                                    "chexbert_acc_all": 0.7,
                                    "chexbert_acc_top5": 0.7,
                                    "ratescore": r_val,
                                    "srrbert": r_val,
                                    "green_score": 0.5,
                                    "green_insig_count": 0.1,
                                    "green_matched": 1.0,
                                    "green_total_count": g_val + 0.1,
                                }
                            )
                            + "\n"
                        )
            (sdir / "pair_cache.jsonl").write_text(
                json.dumps({"header": {"fingerprint": "fp_v3"}}) + "\n", encoding="utf-8"
            )
            runs.set_status(sdir, runs.DONE)
            out_file.write_text(str(sdir) + "\n", encoding="utf-8")
            return sdir, 0

        gid = cmd[cmd.index("--runs") + 1]
        sid = f"a15-score-A15-{c:02d}"
        is_opp = "-opp-" in gid
        g_rows = [
            json.loads(x)
            for x in (tmp_path / "runs" / gid / "generations.jsonl").read_text("utf-8").splitlines()
        ]
        uids = [int(r["case_id"]) for r in g_rows]
        seed = int(g_rows[0]["seed"])
        _write_fake_gen_and_score(
            gid,
            sid,
            arm="A15",
            seed=seed,
            _cond="opposite_label" if is_opp else "image_only",
            uids=uids,
            base_rouge=0.32 if is_opp else 0.50,
            base_green=1.60 if is_opp else 0.90,
            out_fn=lambda u: next(r["output"] for r in g_rows if int(r["case_id"]) == u),
        )
        out_file.write_text(str(tmp_path / "runs" / sid) + "\n", encoding="utf-8")
        return tmp_path / "runs" / sid, 0

    cfg = load_cfg("A15", "ablation", False)
    args = Namespace(
        lr=2e-4,
        sched="cosine",
        main_t_from=main_t_id,
        donor_map=dm_id,
        cache_from=[],
        exclude=[],
        gpus=["0"],
        score_from=None,
        no_score=False,
        no_donor=False,
        no_e5=False,
        no_normtmpl=False,
        no_push=True,
        check_only=False,
    )
    eval_dir, eval_rec = a15_eval.a15_eval_job(cfg, tmp_path, args, step_runner=fake_runner)
    assert runs.read_status(eval_dir) == runs.DONE
    # 5 pick*2 + 5 opp*2 + 4 non-aliased e5*2 = 28 generation passes + 2 e5 aliases for s5000
    assert len(eval_rec["generations"]) == 28
    assert len(eval_rec["aliases"]) == 2
    assert len(eval_rec["scores"]) == 28
    assert eval_rec["normtmpl"]["result"] == "done"

    # Now run CPU-only a15_analysis_job!
    ana_dir, ana_res = a15_analysis.a15_analysis_job(
        cfg,
        tmp_path,
        a15_eval_ref=eval_dir.name,
        main_t_ref=main_t_id,
        n_boot=1000,
        n_perm=200,
        load_mesh=False,
    )
    assert runs.read_status(ana_dir) == runs.DONE
    assert (ana_dir / "a15_analysis_result.json").is_file()
    assert (ana_dir / "a15_analysis_report.md").is_file()

    # Orientation check: A15_pick (ROUGE ~0.51, GREEN ~0.89) beats normtmpl (~0.425, ~1.20)
    c_nt = ana_res["contrasts"]["stripped"]["A15_pick_minus_normtmpl"]
    assert c_nt["rougeL_f1"]["mean_delta"] > 0
    assert (
        c_nt["green_sig_count"]["mean_delta"] > 0
    )  # positive = A15 has FEWER errors than normtmpl!

    # Orientation check: A1_pick (0.62, 0.60) beats A15_pick (0.50, 0.90) & D-055 decoy excluded!
    c_a1 = ana_res["contrasts"]["stripped"]["A1_pick_minus_A15_pick"]
    assert c_a1["rougeL_f1"]["mean_delta"] > 0
    assert c_a1["green_sig_count"]["mean_delta"] > 0
    assert c_a1["rougeL_f1"]["p_exact252"] is not None
    assert ana_res["cells"]["stripped"]["A1_pick"]["rougeL_f1"]["mean"] > 0.55

    # Donor swap check: A15_pick beats A15_opp_donor & 100% outputs changed in synthetic flip
    c_sw = ana_res["contrasts"]["stripped"]["A15_pick_minus_A15_opp_donor"]
    assert c_sw["rougeL_f1"]["mean_delta"] > 0
    assert c_sw["rougeL_f1"]["p_exact252"] is None  # within-model paired contrast (m-2)
    assert (
        ana_res["contrasts"]["stripped"]["A15_e5_minus_A15_pick"]["rougeL_f1"]["p_exact252"] is None
    )
    assert ana_res["donor_swap"]["pooled"]["mean_output_changed_rate"] == pytest.approx(1.0)
    assert ana_res["donor_swap"]["normal_to_abnormal"][
        "pred_abnormal_shift_donor_minus_real"
    ] == pytest.approx(1.0)

    # Privacy check (D-143): zero raw Open-i text leaked into report or JSON
    rep_text = (ana_dir / "a15_analysis_report.md").read_text(encoding="utf-8")
    res_text = (ana_dir / "a15_analysis_result.json").read_text(encoding="utf-8")
    assert "No acute cardiopulmonary process" not in rep_text
    assert "No acute cardiopulmonary process" not in res_text

    # Resume check (--score-from): interrupt mid-scoring, verify atomic checkpoint + clean resume
    calls_before_crash = [0]

    def crashing_runner(cmd: list[str], *, out_file: Path, **kw: Any):
        calls_before_crash[0] += 1
        if calls_before_crash[0] == 3:
            raise SystemExit("signal 15")
        return fake_runner(cmd, out_file=out_file, **kw)

    aid_seq = [0]
    orig_build_aid = runs.build_analysis_id

    def _next_aid(phase: str, what: str, **kw: Any) -> str:
        aid_seq[0] += 1
        if what == "eval":
            return f"{phase}-eval-20261216-09000{aid_seq[0]}"
        return orig_build_aid(phase=phase, what=what, **kw)

    monkeypatch.setattr(runs, "build_analysis_id", _next_aid)

    partial_args = Namespace(**{**vars(args), "no_donor": True, "no_e5": True})
    with pytest.raises(SystemExit):
        a15_eval.a15_eval_job(cfg, tmp_path, partial_args, step_runner=crashing_runner)

    # Find the interrupted a15-eval-* directory and verify it is non-running with 2 saved gens
    crashed_dirs = sorted(
        d for d in (tmp_path / "analysis").glob("a15-eval-*") if d.name != eval_dir.name
    )
    assert len(crashed_dirs) == 1
    crashed_dir = crashed_dirs[0]
    assert runs.read_status(crashed_dir).startswith("failed:")
    crashed_rec = json.loads((crashed_dir / "a15_eval_result.json").read_text(encoding="utf-8"))
    assert len(crashed_rec["generations"]) == 2

    resumed_calls = [0]

    def counting_runner(cmd: list[str], *, out_file: Path, **kw: Any):
        resumed_calls[0] += 1
        return fake_runner(cmd, out_file=out_file, **kw)

    resume_args = Namespace(**{**vars(partial_args), "score_from": crashed_dir.name})
    resumed_dir, resumed_rec = a15_eval.a15_eval_job(
        cfg, tmp_path, resume_args, step_runner=counting_runner
    )
    assert runs.read_status(resumed_dir) == runs.DONE
    # 10 total pick gens - 2 already done = 8 gens + 1 normtmpl + 10 scores = 19 calls
    assert resumed_calls[0] == 19
    assert len(resumed_rec["generations"]) == 10
    assert len(resumed_rec["scores"]) == 10


def test_a15_eval_run_step_handles_watchdog_return_and_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C-1 regression guard: run_watched returns (rc, elapsed_seconds), raises StallError."""
    from vlsft import watchdog

    child_ok = tmp_path / "runs" / "a15-gen-ok"
    child_ok.mkdir(parents=True)
    out_file = tmp_path / "step.out"
    log_file = tmp_path / "step.log"

    def ok_watched(_cmd, **_kw):
        out_file.write_text(str(child_ok) + "\n", encoding="utf-8")
        return 0, 42.5  # positive elapsed_seconds MUST mean success!

    monkeypatch.setattr(watchdog, "run_watched", ok_watched)
    got_path, rc = a15_eval.run_step(
        ["echo", "ok"], env={}, log_file=log_file, label="ok", out_file=out_file
    )
    assert rc == 0 and got_path == child_ok

    child_stall = tmp_path / "runs" / "a15-gen-stall"
    child_stall.mkdir(parents=True)
    runs.set_status(child_stall, runs.RUNNING)

    def stall_watched(_cmd, *, env, **_kw):
        Path(env[runs.ANNOUNCE_ENV]).write_text(str(child_stall) + "\n", encoding="utf-8")
        raise watchdog.StallError("stalled")

    monkeypatch.setattr(watchdog, "run_watched", stall_watched)
    got_path2, rc2 = a15_eval.run_step(
        ["echo", "stall"], env={}, log_file=log_file, label="stall", out_file=out_file
    )
    assert got_path2 is None and rc2 == 124
    assert runs.read_status(child_stall) == "failed: stalled"


def test_paired_cluster_contrast_guards_single_cluster() -> None:
    """BUG-FIR-19 regression guard: G < 2 returns insufficient_groups instead of ValueError."""
    a = np.ones((4, 5))
    b = np.zeros((4, 5))
    groups = np.zeros(4, dtype=np.int64)  # G = 1
    r = a15_analysis.paired_cluster_contrast(
        a,
        b,
        "rougeL_f1",
        groups,
        boot_rng=np.random.default_rng(0),
        perm_rng=np.random.default_rng(1),
        n_boot=100,
        n_perm=100,
    )
    assert r["insufficient_groups"] is True
    assert r["n_groups"] == 1 and r["ci95"] is None and r["p_signflip"] is None


def test_a15_slurm_scripts_hygiene_and_exclusions() -> None:
    slurm_dir = REPO / "slurm"
    gpu_scripts = [
        "a15_01_lrcheck_array.sbatch",
        "a15_02_train_array.sbatch",
        "a15_03_eval_t.sbatch",
    ]
    cpu_scripts = [
        "a15_01b_p7_decide_cpu.sbatch",
        "a15_04_analysis_cpu.sbatch",
    ]
    for name in gpu_scripts:
        text = (slurm_dir / name).read_text(encoding="utf-8")
        assert "\r\n" not in text, f"CRLF in {name}"
        assert "#SBATCH --account=def-glaucia_gpu" in text
        assert "#SBATCH --exclude=fc10610,fc10611" in text
        assert "code-drac-a15" in text
        assert "drac_check_gpu_health" in text
        assert "drac_check_cuda_sanity" in text
    for name in cpu_scripts:
        text = (slurm_dir / name).read_text(encoding="utf-8")
        assert "\r\n" not in text, f"CRLF in {name}"
        assert "#SBATCH --account=def-glaucia_cpu" in text
        assert "code-drac-a15" in text
    push_text = (slurm_dir / "a15_05_push_results_login.sh").read_text(encoding="utf-8")
    assert "\r\n" not in push_text
    assert "drac-a15-imgonly" in push_text
    assert "results-a15" in push_text
