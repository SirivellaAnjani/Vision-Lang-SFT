"""End-to-end tests for Step 2: D-147 gates, D-200 validity read, and RadGraph-XL P1 DSP."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vlsft import d200, frozen, runs, schema, seeds, step2_perturb
from vlsft.analysis import main as MA
from vlsft.analysis import step2 as S2
from vlsft.analysis import table as T
from vlsft.config import load_config

REPO = Path(__file__).resolve().parents[2]
SCORE_DIR = REPO / "score"
SEEDS = (1000, 2000, 3000, 4000, 5000)


def _load_p1_module():
    if str(SCORE_DIR) not in sys.path:
        sys.path.insert(0, str(SCORE_DIR))
    spec = importlib.util.spec_from_file_location(
        "step2_p1_radgraph", SCORE_DIR / "step2_p1_radgraph.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_workspace(tmp_path: Path) -> tuple[Path, Any, str, str, str]:
    """Create a realistic synthetic Stage-T workspace (120 normal + 80 abnormal test cases)."""
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = tmp_path / "srv"
    (root / "runs").mkdir(parents=True)
    (root / "analysis").mkdir(parents=True)
    split_dir = root / "data" / "processed" / "split-v1"
    split_dir.mkdir(parents=True)

    n_norm, n_abn = 120, 80
    n_tot = n_norm + n_abn
    uids = [str(1000 + i) for i in range(n_tot)]

    # Use templates that produce rich fp1/fn/lat/fp2 eligibility for positive_control
    norm_templates = [
        "No acute cardiopulmonary abnormality.",
        "No pneumothorax. No pleural effusion.",
        "No acute cardiopulmonary process. No consolidation.",
    ]
    abn_templates = [
        "Right lower lobe opacity. Left pleural effusion.",
        "Cardiomegaly. Right basilar atelectasis.",
        "Left pneumothorax. Left lower lobe pneumonia.",
    ]
    refs: dict[str, str] = {}
    split_rows = []
    for i, uid in enumerate(uids):
        is_norm = i < n_norm
        refs[uid] = (
            norm_templates[i % len(norm_templates)]
            if is_norm
            else abn_templates[i % len(abn_templates)]
        )
        split_rows.append(
            {
                "uid": uid,
                "slice": "T20" if i < 130 else "T10",
                "group_id": str(5000 + (i // 2 if i < 20 else i)),
                "label_normal": "true" if is_norm else "false",
                "mesh_stratum": "clean_normal" if is_norm else "abnormal_ref",
                "dup_stratum": "multi" if i < 20 else "singleton",
                "big_group": "false",
            }
        )

    with (split_dir / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(split_rows[0].keys()))
        w.writeheader()
        w.writerows(split_rows)

    with (split_dir / "references.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in split_rows:
            fh.write(
                json.dumps(
                    {
                        "case_id": int(r["uid"]),
                        "slice": r["slice"],
                        "impression": refs[r["uid"]],
                        "group_id": int(r["group_id"]),
                    }
                )
                + "\n"
            )

    sha_file = split_dir / frozen.SUMS_FILE
    sha_file.write_text(frozen.sums_text(split_dir), encoding="utf-8")
    split_sha = frozen.sha256_file(sha_file)
    # Patch cfg's frozen.split sha256 in memory for this synthetic split
    sp_entry = cfg.entries["frozen.split"]
    if hasattr(sp_entry, "value"):
        sp_entry.value["sha256"] = split_sha
    else:
        sp_entry["sha256"] = split_sha

    # Deterministic donor map (normal -> abnormal, abnormal -> normal)
    norm_uids = uids[:n_norm]
    abn_uids = uids[n_norm:]
    don_opp_map = {}
    don_same_map = {}
    for i, uid in enumerate(uids):
        if i < n_norm:
            don_opp_map[uid] = abn_uids[i % n_abn]
            don_same_map[uid] = norm_uids[(i + 1) % n_norm]
        else:
            don_opp_map[uid] = norm_uids[i % n_norm]
            don_same_map[uid] = abn_uids[(i - n_norm + 1) % n_abn]

    rng = np.random.default_rng(123)
    gens_meta = []
    scores_meta = []

    conds = [
        ("A1", "checkpoint-240", "real", "real", None, "img"),
        ("A1", "checkpoint-240", "no_image", "no_image", None, "noimg"),
        ("Bt", "checkpoint-240", "no_image", "no_image", None, "bt"),
        ("A1", "checkpoint-240", "opposite_label", "donor", "opposite_label", "mismopp"),
        ("A1", "checkpoint-240", "same_label", "donor", "same_label", "mismsame"),
        ("A1", "checkpoint-240", "medoid", "medoid", None, "med"),
        ("A1", "checkpoint-600", "real", "real", None, "e5img"),
        ("A1", "checkpoint-600", "no_image", "no_image", None, "e5noimg"),
        ("Bt", "checkpoint-600", "no_image", "no_image", None, "e5bt"),
    ]

    for arm, ckpt, mg_cond, gen_cond, dpass, short in conds:
        for s in SEEDS:
            for sl in ("T20", "T10"):
                sl_uids = [r["uid"] for r in split_rows if r["slice"] == sl]
                gid = f"main-gen-{arm}-s{s}-{short}-{sl}-20261211-000001-aaaaaa"
                sid = f"main-score-{arm}-s{s}-{short}-{sl}-20261211-000002-aaaaaa"
                gdir = root / "runs" / gid
                sdir = root / "runs" / sid
                gdir.mkdir(parents=True)
                sdir.mkdir(parents=True)

                grows = []
                srows = []
                for uid in sl_uids:
                    idx_u = int(uid) - 1000
                    out_text = refs[uid]
                    # ~15% of normal opp outputs changed so P1/P2 have non-zero changed pairs
                    if (
                        mg_cond == "opposite_label"
                        and idx_u < n_norm
                        and (idx_u + s // 1000) % 7 == 0
                    ):
                        out_text = refs[uid] + " Mild vascular prominence."
                    elif (
                        mg_cond == "same_label" and idx_u < n_norm and (idx_u + s // 1000) % 8 == 0
                    ):
                        out_text = refs[uid] + " Clear lungs."
                    elif mg_cond == "no_image" and arm == "A1" and idx_u % 5 == 0:
                        out_text = refs[uid] + " Unremarkable."

                    grows.append(
                        {
                            "schema_version": schema.SCHEMA_VERSION,
                            "run_id": gid,
                            "parent_run": f"main-train-{arm}-s{s}",
                            "checkpoint": ckpt,
                            "arm": arm,
                            "seed": s,
                            "case_id": uid,
                            "split": "T",
                            "input_condition": gen_cond,
                            "donor_pass": dpass,
                            "donor_case_id": (
                                don_opp_map[uid]
                                if dpass == "opposite_label"
                                else (don_same_map[uid] if dpass == "same_label" else None)
                            ),
                            "frontal_image_id": None,
                            "flipped": False,
                            "medoid_id": "medoid-v1" if gen_cond == "medoid" else None,
                            "output": out_text,
                            "n_new_tokens": 10,
                            "hit_cap": False,
                            "starts_with_impression_prefix": False,
                            "decoding": {"do_sample": False},
                            "seconds": 0.01,
                        }
                    )
                    # Tight scores so Type (ii) and Mismatched pass TOST easily
                    noise = float(rng.normal(0.0, 0.002))
                    base_rl = 0.65 + noise
                    base_rg = 0.55 + noise
                    base_gr = 0.60 + float(rng.normal(0.0, 0.005))
                    if mg_cond == "no_image" and arm == "A1":
                        base_rl -= 0.015
                        base_rg -= 0.016
                        base_gr += 0.025
                    for form in ("stripped", "raw"):
                        srows.append(
                            {
                                "run_id": gid,
                                "arm": arm,
                                "seed": s,
                                "case_id": uid,
                                "split": "T",
                                "input_condition": gen_cond,
                                "donor_pass": dpass,
                                "form": form,
                                "rougeL_f1": base_rl,
                                "radgraph_partial": base_rg,
                                "green_sig_count": base_gr,
                                "rg_ref_zero_entities": False,
                                "output_empty": False,
                                "too_short": False,
                                "hit_cap": False,
                                "bertscore_f1": 0.5,
                                "radeval_bertscore": 0.5,
                                "radgraph_simple": 0.5,
                                "radgraph_complete": 0.5,
                                "radgraph_relation_f1": 0.5,
                                "chexbert_acc_all": 0.9,
                                "chexbert_acc_top5": 0.9,
                                "ratescore": 0.7,
                                "srrbert": 0.7,
                                "green_score": 0.8,
                                "green_insig_count": 0.1,
                                "green_matched": 2.0,
                                "green_total_count": 0.7,
                            }
                        )
                schema.write_generations(gdir / "generations.jsonl", grows)
                runs.set_status(gdir, runs.DONE)
                (sdir / "scores.jsonl").write_text(
                    "\n".join(json.dumps(x) for x in srows) + "\n", encoding="utf-8"
                )
                runs.set_status(sdir, runs.DONE)
                gens_meta.append(
                    {
                        "arm": arm,
                        "seed": s,
                        "train_run": f"main-train-{arm}-s{s}",
                        "checkpoint": ckpt,
                        "slice": sl,
                        "condition": mg_cond,
                        "view": "pick" if ckpt == "checkpoint-240" else "e5",
                        "repeat": None,
                        "result": "done",
                        "gen_run": gid,
                        "is_d055": False,
                    }
                )
                scores_meta.append({"gen_run": gid, "score_run": sid, "result": "done"})

    t_id = "main-mgent-20261211-115922"
    v_id = "main-mgenv-20261210-010525"
    t_dir = root / "analysis" / t_id
    t_dir.mkdir(parents=True)
    models_meta = [
        {
            "arm": arm,
            "seed": s,
            "train_run": f"main-train-{arm}-s{s}",
            "checkpoint": "checkpoint-240",
            "final_checkpoint": "checkpoint-600",
        }
        for arm in ("A1", "Bt")
        for s in SEEDS
    ]
    (t_dir / "main_gen_result.json").write_text(
        json.dumps(
            {
                "stage": "T",
                "f6_tag": "0" * 40,
                "v_from": v_id,
                "donor_map": "main-prep-A1-s7001-donormap-20261209-122337-19dfa0",
                "models": models_meta,
                "gens": gens_meta,
                "scores": scores_meta,
            }
        ),
        encoding="utf-8",
    )
    runs.set_status(t_dir, runs.DONE)

    # Run Step 1 final analysis (fast resamples) to produce realistic main-final-* baseline
    final_dir = MA.run_final_analysis(
        cfg, root, t_from=t_id, v_from=v_id, n_boot=1000, n_perm=1000, perm_batch=500
    )
    # Inject synthetic P3 + probe summary into final_analysis_result.json for BH joint-label test
    fjson_p = final_dir / "final_analysis_result.json"
    fdata = json.loads(fjson_p.read_text("utf-8"))
    fdata["d255"]["p3_teacher_forced_dlogp"] = {
        "primary_normal": {
            "n": n_norm,
            "n_groups": 50,
            "mean": -0.000231,
            "se": 0.0008,
            "detectable_2p8_se": 2.8 * 0.0008,
            "ci95": [-0.0018, 0.0013],
            "ci90": [-0.0015, 0.0010],
            "p": 0.7739,
            "p_mc_se": 0.0013,
            "degenerate": False,
        },
        "drop_opp_normal": {"mean": 0.00265, "ci95": [0.0010, 0.0043], "p": 0.0015},
        "drop_same_normal": {"mean": 0.00288, "ci95": [0.0012, 0.0046], "p": 0.0012},
    }
    fdata["d255"]["probe_summary"] = {
        "fits_R": {
            "abnormal": {
                "a1_mean": 0.7020,
                "a1_ci95": [0.6598, 0.7426],
                "base_merger": 0.7022,
                "d129_shift": "within the seed spread",
            }
        }
    }
    fjson_p.write_text(json.dumps(fdata, indent=2) + "\n", encoding="utf-8")
    return root, cfg, t_id, v_id, final_dir.name


def test_step2_end_to_end_perturb_d200_gate_and_p1_bh(tmp_path: Path) -> None:
    root, cfg, t_id, v_id, final_id = _make_synthetic_workspace(tmp_path)

    # 1. Phase A: CPU perturbations + D-200 sheet/blank + combined pairs validation
    prep_dir = step2_perturb.run_step2_perturb(cfg, root, t_from=t_id)
    prep = json.loads((prep_dir / "step2_prep.json").read_text("utf-8"))
    assert set(prep["comparators"]) == {
        "type_i_pick",
        "type_ii_pick",
        "mismatched_pick",
        "type_ii_e5",
    }
    assert prep["d200"] is not None and prep["d200"]["n_rows"] > 0

    # Verify combined pairs file passes score/vlsft_score/load.py with zero duplicate pair_ids
    if str(SCORE_DIR) not in sys.path:
        sys.path.insert(0, str(SCORE_DIR))
    from vlsft_score import load as score_load

    pairs_rows, pairs_info = score_load.load_pairs(prep_dir / "d147_pairs_all.jsonl")
    assert pairs_info.rows == prep["combined_pairs_rows"] == len(pairs_rows)

    # 2. D-200 human read fill + check
    sheet_path = root / prep["d200"]["read_sheet_rel"]
    blank_csv = root / prep["d200"]["blank_answers_rel"]
    filled_csv = prep_dir / "d200_answers.csv"
    rows_csv = list(csv.DictReader(blank_csv.open(encoding="utf-8", newline="")))
    for r in rows_csv:
        r["answer"] = "yes"
    with filled_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, d200.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows_csv)
    d200_res = d200.check(sheet_path, filled_csv, lowest_main_seed=1000)
    assert d200_res["yes_share"] == 1.0
    d200_json = prep_dir / "d200_result.json"
    d200_json.write_text(json.dumps(d200_res, indent=2) + "\n", encoding="utf-8")

    # 3. Synthetic scored D-147 pairs (large clear degradation -> every gate passes)
    d147_sid = "main-score-pairs-d147-20261212-000001-bbbbbb"
    d147_dir = root / "runs" / d147_sid
    d147_dir.mkdir(parents=True)
    scored_d147 = []
    for p in pairs_rows:
        for form in ("stripped", "raw"):
            scored_d147.append(
                {
                    "pair_id": p["pair_id"],
                    "label": p["label"],
                    "case_id": p["case_id"],
                    "arm": p["arm"],
                    "seed": p["seed"],
                    "form": form,
                    "rougeL_f1": 0.00,
                    "radgraph_partial": 0.00,
                    "green_sig_count": 3.50,
                }
            )
    (d147_dir / "scores.jsonl").write_text(
        "\n".join(json.dumps(x) for x in scored_d147) + "\n", encoding="utf-8"
    )
    runs.set_status(d147_dir, runs.DONE)

    # 4. Official P1 RadGraph-XL scorer (with fake scorer) + exact placebo draw check
    p1_mod = _load_p1_module()
    t_rec = json.loads((root / "analysis" / t_id / "main_gen_result.json").read_text("utf-8"))
    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    refs = T.read_references(split_folder)
    from vlsft import main_gen

    pick_sids = main_gen.select_score_runs(
        t_rec, view="pick", exclude_d055=True, require_complete=True
    )
    tab_pick = T.load(root / "runs", split_folder, pick_sids, list(SEEDS), primary_form="stripped")

    def _fake_scorer(r_list, h_list):
        # Null scorer: tiny deterministic noise -> P1 should NOT reject -> Rule 4 joint label
        vals = [0.25 + 0.01 * ((len(r) + len(h)) % 5) for r, h in zip(r_list, h_list, strict=True)]
        return {
            "radgraph_partial": vals,
            "radgraph_simple": vals,
            "radgraph_complete": vals,
            "rougeL_f1": vals,
        }

    p1_res = p1_mod.compute_p1_scores(
        tab_pick, refs, seeds.stream(cfg, "ir_analysis", "placebo"), score_pairs_fn=_fake_scorer
    )
    assert p1_res["n_normal"] == 120
    assert p1_res["changed_normal_seed_pairs"] > 0
    p1_json = prep_dir / "p1_radgraph_scores.json"
    p1_json.write_text(json.dumps(p1_res, indent=2) + "\n", encoding="utf-8")

    # 5. Step 2 analysis driver
    step2_dir = S2.run_step2_analysis(
        cfg,
        root,
        t_from=t_id,
        v_from=v_id,
        final_from=final_id,
        prep_from=prep_dir.name,
        d200_json=d200_json,
        d147_score_run=d147_sid,
        p1_radgraph_json=p1_json,
        n_boot=1000,
        n_perm=1000,
        perm_batch=500,
    )
    res = json.loads((step2_dir / "step2_result.json").read_text("utf-8"))
    assert res["parity_max_mean_delta_diff_vs_final"] < 1e-12

    # Type (ii) pick & e5 & Mismatched should now be certified equiv_both!
    assert (
        res["gated_contrasts"]["type_ii_pick_stripped"]["metrics"]["green_sig_count"]["wording"][
            "row"
        ]
        == "equiv_both"
    )
    assert (
        res["gated_contrasts"]["type_ii_e5_stripped"]["metrics"]["radgraph_partial"]["wording"][
            "row"
        ]
        == "equiv_both"
    )
    mm_m = res["gated_contrasts"]["mismatched_pick_stripped"]["metrics"]
    for m in T.PRIMARIES:
        assert mm_m[m]["wording"]["row"] == "equiv_both", (m, mm_m[m]["wording"])

    # Type (i) GREEN had delta ~ +0.025 (sig & inside ±0.05) -> P-6 sig_within!
    ti_g = res["gated_contrasts"]["type_i_pick_stripped"]["metrics"]["green_sig_count"]
    assert ti_g["wording"]["row"] == "sig_within"

    # Reliance family joint label should hit Rule 4 + ModaLens + probe sentence
    bhf = res["d255_official_p1"]["bh_reliance_family"]
    assert bhf["joint_label_rule"] == 4
    assert "no content-specific response to a wrong X-ray was shown" in bhf["joint_label_text"]
    assert bhf["modalens_pattern_triggered"] is True
    assert "linear probe" in bhf["probe_sentence"].lower()
    assert (step2_dir / "step2_report.md").is_file()

    # Fail-closed check: tampered D-200 sha must refuse
    bad_d200 = prep_dir / "bad_d200.json"
    bad_d200.write_text(json.dumps(d200_res | {"sheet_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sheet_sha256 mismatch"):
        S2.run_step2_analysis(
            cfg,
            root,
            t_from=t_id,
            v_from=v_id,
            final_from=final_id,
            prep_from=prep_dir.name,
            d200_json=bad_d200,
            d147_score_run=d147_sid,
            p1_radgraph_json=p1_json,
            n_boot=1000,
            n_perm=1000,
            perm_batch=500,
        )


def test_donor_placebo_swap_test_power_and_null() -> None:
    rng = np.random.default_rng(77)
    # Strong planted donor pull in column 0 vs 5 null placebos
    v_pos = rng.normal(0.0, 0.05, size=(120, 6))
    v_pos[:, 0] += 0.08
    r_pos = S2.donor_placebo_swap_test(v_pos, n_perm=2000, rng=np.random.default_rng(1), batch=500)
    assert r_pos["obs_dsp"] > 0.05
    assert r_pos["p"] < 0.005

    # Pure null (exchangeable columns)
    v_null = rng.normal(0.0, 0.05, size=(120, 6))
    r_null = S2.donor_placebo_swap_test(
        v_null, n_perm=2000, rng=np.random.default_rng(2), batch=500
    )
    assert r_null["p"] > 0.05


def test_push_results_step2_text_isolation() -> None:
    text = (REPO / "scripts" / "push_results.sh").read_text("utf-8")
    # Every text-bearing Step-2 artifact must be in NEVER_PUSH
    never_block = text.split("NEVER_PUSH=(")[1].split("\n)")[0]
    for forbidden in ("assignment.jsonl", "pairs.jsonl", "d147_pairs_all.jsonl", "read_sheet.md"):
        assert forbidden in never_block
    # Every numeric Step-2 summary artifact must be in ALLOW_EXACT
    allow_block = text.split("ALLOW_EXACT=(")[1].split("\n)")[0]
    for allowed_name in (
        "pc_summary.json",
        "d200_answers.csv",
        "d200_result.json",
        "step2_prep.json",
        "p1_radgraph_scores.json",
        "step2_result.json",
        "step2_report.md",
    ):
        assert allowed_name in allow_block
