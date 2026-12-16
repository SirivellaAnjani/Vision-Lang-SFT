"""Offline unit tests for Tier-1 zero-training follow-ups (N1, N8, N3a, N5) on drac-tier1-eval."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageOps
from scipy import stats as sps

from conftest import CONFIGS, REPO
from vlsft import frozen, generate, prompts, runs, schema, tier1_driver, tier1_n1, watchdog
from vlsft import model as M
from vlsft.analysis import tier1 as T1
from vlsft.config import load_config


def _asymmetric_png(size: tuple[int, int] = (40, 28)) -> bytes:
    """Create a non-symmetric RGB PNG so ImageOps.mirror produces distinct pixel bytes."""
    img = Image.new("RGB", size, (10, 20, 30))
    for x in range(size[0] // 2):
        for y in range(size[1]):
            img.putpixel((x, y), (200, 150, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fake_case(
    uid: int,
    findings: str = "Heart size normal. Lungs are clear.",
    impression: str = "No acute cardiopulmonary abnormality.",
    frontal: bytes | None = None,
) -> SimpleNamespace:
    data = frontal or _asymmetric_png()
    return SimpleNamespace(
        uid=uid,
        findings=findings,
        impression=impression,
        frontal=data,
        frontal_bytes_sha256=hashlib.sha256(data).hexdigest(),
    )


# ----- 1. runs / schema / prompts / model extensions -----


def test_tier1_phase_allowed_and_fits_run_id_budget() -> None:
    runs.check_phase_matches_stage("tier1", "main")
    runs.check_phase_matches_stage("tier1", "pilot")
    for arm, seed, variant in (
        ("A1", 1000, "black-c240"),
        ("A1", 5000, "flip-c240"),
        ("base", 0, "zs-mism-opp"),
        ("N1copy", 0, "copy"),
        ("N1lead1", 0, "lead1"),
        ("N1tmpl", 0, "tmpl"),
    ):
        rid = runs.build_run_id(
            phase="tier1", stage="gen", arm=arm, seed=seed, variant=variant, cfg6="f0e12a"
        )
        assert rid.startswith("tier1-gen-") and len(rid) <= 64
    aid = runs.build_analysis_id(phase="tier1", what="eval")
    assert aid.startswith("tier1-eval-") and len(aid) <= 64


def test_schema_and_prompts_support_black_and_flipped() -> None:
    assert "black" in schema.INPUT_CONDITIONS
    assert schema.CONDITION_TO_VARIANT["black"] == "black"
    assert set(schema.VARIANT_TO_CONDITION.values()) == set(schema.INPUT_CONDITIONS)

    img = Image.new("RGB", (28, 28), (0, 0, 0))
    row = prompts.build_row(
        case_id=1,
        findings="Lungs clear.",
        impression="No acute disease.",
        condition="black",
        image=img,
        arm_has_image=True,
    )
    assert row["input_condition"] == "black" and len(row["images"]) == 1
    with pytest.raises(prompts.PromptError, match="D-054"):
        prompts.build_row(
            case_id=1,
            findings="Lungs clear.",
            impression="No acute disease.",
            condition="black",
            image=img,
            arm_has_image=False,
        )


def test_model_make_rows_black_flipped_and_base() -> None:
    assert M.arm_has_image("A1") is True
    assert M.arm_has_image("base") is True
    assert M.arm_has_image("Bt") is False

    c = _fake_case(101)
    orig = Image.open(io.BytesIO(c.frontal))

    r_black = M.make_rows([c], "A1", "black")[0]
    img_b = r_black["images"][0]
    assert img_b.mode == "RGB"
    assert img_b.size == orig.size
    assert img_b.getextrema() == ((0, 0), (0, 0), (0, 0))

    r_flip = M.make_rows([c], "A1", "flipped")[0]
    img_f = r_flip["images"][0]
    assert img_f.size == orig.size
    assert img_f.tobytes() == ImageOps.mirror(orig).tobytes()
    assert img_f.tobytes() != orig.tobytes()

    r_base_real = M.make_rows([c], "base", "real")[0]
    r_base_noimg = M.make_rows([c], "base", "no_image")[0]
    assert len(r_base_real["images"]) == 1 and r_base_noimg["images"] == []
    assert r_base_real["prompt"] == r_base_noimg["prompt"]


def test_same_grid_as_real_checker_passes_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _fake_case(7)

    class FakeTensor:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    def fake_encode(_proc: Any, row: Mapping[str, Any]) -> dict[str, Any]:
        img = row["images"][0]
        return {"image_grid_thw": FakeTensor([[1, img.size[1], img.size[0]]])}

    monkeypatch.setattr(generate, "encode", fake_encode)

    chk_black = generate.same_grid_as_real_checker(object(), [c], "black")
    row_b = M.make_rows([c], "A1", "black")[0]
    chk_black(row_b, fake_encode(None, row_b))

    # Non-zero pixel in black image fails closed
    bad_b = dict(row_b, images=[Image.new("RGB", row_b["images"][0].size, (1, 0, 0))])
    with pytest.raises(generate.InputCheckError, match="all-zero RGB"):
        chk_black(bad_b, fake_encode(None, bad_b))

    # Wrong size fails closed
    wrong_sz = dict(row_b, images=[Image.new("RGB", (14, 14), (0, 0, 0))])
    with pytest.raises(generate.InputCheckError, match="image size"):
        chk_black(wrong_sz, fake_encode(None, wrong_sz))

    # Flipped passes on true mirror, fails on unflipped image
    chk_flip = generate.same_grid_as_real_checker(object(), [c], "flipped")
    row_f = M.make_rows([c], "A1", "flipped")[0]
    chk_flip(row_f, fake_encode(None, row_f))
    row_r = M.make_rows([c], "A1", "real")[0]
    with pytest.raises(generate.InputCheckError, match=r"ImageOps\.mirror"):
        chk_flip(row_r, fake_encode(None, row_r))


def test_generation_rows_flipped_and_black_pass_schema() -> None:
    c = _fake_case(11)
    out = [{"ids": [1, 2], "output": "No acute disease.", "hit_cap": False, "seconds": 0.1}]
    dec = {"do_sample": False, "num_beams": 1, "max_new_tokens": 128}

    rows_flip = generate.generation_rows(
        run_id="tier1-gen-A1-s1000-flip-c240-20261216-000000-abcdef",
        parent_run="main-train-A1-s1000",
        checkpoint="checkpoint-240",
        arm="A1",
        seed=1000,
        split="T",
        condition="flipped",
        cases=[c],
        outs=out,
        dec=dec,
    )
    assert rows_flip[0]["flipped"] is True
    assert rows_flip[0]["frontal_image_id"] == c.frontal_bytes_sha256
    schema.validate_generation_row(rows_flip[0])

    rows_black = generate.generation_rows(
        run_id="tier1-gen-A1-s1000-black-c240-20261216-000000-abcdef",
        parent_run="main-train-A1-s1000",
        checkpoint="checkpoint-240",
        arm="A1",
        seed=1000,
        split="T",
        condition="black",
        cases=[c],
        outs=out,
        dec=dec,
    )
    assert rows_black[0]["flipped"] is False
    assert rows_black[0]["frontal_image_id"] is None
    schema.validate_generation_row(rows_black[0])


# ----- 2. N1 baselines & D-143 privacy guard -----


def test_n1_first_sentence_and_r_only_template() -> None:
    assert (
        tier1_n1.first_sentence("Heart size is normal. Lungs are clear without effusion.")
        == "Heart size is normal."
    )
    assert (
        tier1_n1.first_sentence("Nodule measuring approx. 2.5 cm. No pneumothorax.")
        == "Nodule measuring approx. 2.5 cm."
    )
    assert (
        tier1_n1.first_sentence("1. Mild cardiomegaly. 2. Clear lungs.") == "1. Mild cardiomegaly."
    )
    assert (
        tier1_n1.first_sentence("Single sentence without period")
        == "Single sentence without period"
    )

    # R-split mode wins even if T has a different majority; ties break lexicographically
    r_imps = ["No acute disease.", "No acute disease.", "Normal chest.", "Normal chest."]
    info = tier1_n1.select_normal_template(r_imps)
    assert info["template"] == "No acute disease."
    assert info["r_count"] == 2 and info["r_total"] == 4


def test_n1_build_baselines_and_d143_privacy(tmp_path: Path) -> None:
    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="main", pilot=False
    )
    (tmp_path / "runs").mkdir()
    secret_finding = "SECRET_FINDING_TOKEN_ALPHA. Second sentence here."
    secret_r_imp = "SECRET_TEMPLATE_IMPRESSION_OMEGA."
    cases_r = [_fake_case(1, "F1.", secret_r_imp), _fake_case(2, "F2.", secret_r_imp)]
    cases_t = [_fake_case(10, secret_finding, "TEST_IMPRESSION_DIFFERENT.")]

    folders = tier1_n1.build_n1_baselines(
        cfg,
        tmp_path,
        cases_r=cases_r,
        cases_t=cases_t,
        inputs={"split/SHA256SUMS": "0" * 64},
    )
    assert set(folders) == {"copy_findings", "lead1_findings", "normal_template"}
    for name, folder in folders.items():
        assert folder.name.startswith("tier1-n1-")
        assert runs.read_status(folder) == runs.DONE
        rows = list(schema.read_generations(folder / "generations.jsonl"))
        assert len(rows) == 1
        if name == "copy_findings":
            assert rows[0]["output"] == secret_finding
        elif name == "lead1_findings":
            assert rows[0]["output"] == "SECRET_FINDING_TOKEN_ALPHA."
        else:
            assert rows[0]["output"] == secret_r_imp
            assert (folder / "n1_template_local.json").is_file()
        # No raw Open-i text in pushable summary files
        for safe_name in ("gen_summary.json", "n1_summary.json", "run_meta.json"):
            body = (folder / safe_name).read_text(encoding="utf-8")
            assert secret_finding not in body
            assert secret_r_imp not in body

    # Verify push_results.sh blocks *-n1-* & n1_summary.json generations.jsonl + n1_template_local
    push_text = (REPO / "scripts" / "push_results.sh").read_text(encoding="utf-8")
    assert '[[ "$ID" == *-n1-* ]]' in push_text
    assert '[[ -f "$SRC/n1_summary.json" ]]' in push_text
    assert "n1_template_local.json" in push_text
    for allowed_name in (
        "n1_summary.json",
        "tier1_driver_result.json",
        "tier1_eval_result.json",
        "tier1_eval_report.md",
    ):
        assert allowed_name in push_text


# ----- 3. tier1_driver planning, lane assignment, and watched execution -----


def test_tier1_driver_plan_and_lanes() -> None:
    assert tier1_driver.parse_tracks(["all"]) == ["N1", "N8", "N3a", "N5"]
    assert tier1_driver.parse_tracks(["N8,N5"]) == ["N8", "N5"]
    assert tier1_driver.parse_tracks(["N8 N5"]) == ["N8", "N5"]
    assert tier1_driver.parse_tracks(["N8, N5", "N3a"]) == ["N8", "N5", "N3a"]
    with pytest.raises(tier1_driver.Tier1DriverError):
        tier1_driver.parse_tracks(["N99"])

    # Unique driver_what tags for parallel jobs, all valid analysis IDs
    whats = {
        tier1_driver.driver_what(ts)
        for ts in (["N1"], ["N8"], ["N3a"], ["N5"], ["N1", "N8", "N3a", "N5"])
    }
    assert len(whats) == 5
    for w in whats:
        aid = runs.build_analysis_id(phase="tier1", what=w)
        assert len(aid) <= 64

    models = [
        {"arm": "A1", "seed": s, "train_run": f"main-train-A1-s{s}", "checkpoint": "checkpoint-240"}
        for s in (1000, 2000, 3000, 4000, 5000)
    ]
    planned = tier1_driver.plan_tier1_passes(
        ["N1", "N8", "N3a", "N5"], a1_models=models, donor_map="main-prep-A1-s7001-donormap"
    )
    assert len(planned) == 3 + 5 + 4 + 5  # 17 total passes

    # Unique score variants per (arm, seed, condition) and every score run ID fits <= 64 chars
    seen_score_keys: set[tuple[str, int, str]] = set()
    for p in planned:
        v = tier1_driver.score_variant(p)
        key = (p.arm, p.seed, v)
        assert key not in seen_score_keys
        seen_score_keys.add(key)
        sid = runs.build_run_id(
            phase="tier1", stage="score", arm=p.arm, seed=p.seed, variant=v, cfg6="f0e12a"
        )
        assert len(sid) <= 64

    gpu_passes = [p for p in planned if p.kind != "n1"]
    lanes = tier1_driver._assign_gpu_lanes(gpu_passes, ["0", "1"])
    # Each trained seed stays on one GPU (D-073)
    for s in (1000, 2000, 3000, 4000, 5000):
        cards = {g for g, ps in lanes.items() for p in ps if p.kind == "trained" and p.seed == s}
        assert len(cards) == 1


def _setup_mock_driver_root(tmp_path: Path) -> tuple[str, str]:
    """Minimal server root with Stage-V/T anchors, one A1 checkpoint, and one prior tier1 cache."""
    runs_dir = tmp_path / "runs"
    ana_dir = tmp_path / "analysis"
    runs_dir.mkdir(parents=True)
    ana_dir.mkdir(parents=True)

    train_id = "main-train-A1-s1000-20261201-000000-aaaaaa"
    (runs_dir / train_id / "checkpoints" / "checkpoint-240").mkdir(parents=True)
    donor_id = "main-prep-A1-s7001-donormap-20261209-000000-aaaaaa"
    (runs_dir / donor_id).mkdir()
    runs.set_status(runs_dir / donor_id, runs.DONE)

    # Prior Stage-T score cache + prior Tier-1 score cache on disk
    main_cache = "main-score-A1-s1000-all-20261211-000000-aaaaaa"
    (runs_dir / main_cache).mkdir()
    (runs_dir / main_cache / "pair_cache.jsonl").write_text("{}\n", encoding="utf-8")
    runs.set_status(runs_dir / main_cache, runs.DONE)

    prior_t1_cache = "tier1-score-N1tmpl-s0-n1-tmpl-20261215-000000-aaaaaa"
    (runs_dir / prior_t1_cache).mkdir()
    (runs_dir / prior_t1_cache / "pair_cache.jsonl").write_text("{}\n", encoding="utf-8")
    runs.set_status(runs_dir / prior_t1_cache, runs.DONE)

    v_id = "main-mgenv-20261210-010525"
    (ana_dir / v_id).mkdir()
    (ana_dir / v_id / "main_gen_result.json").write_text(
        json.dumps({"stage": "V", "models": [], "scores": []}), encoding="utf-8"
    )
    runs.set_status(ana_dir / v_id, runs.DONE)

    t_id = "main-mgent-20261211-115922"
    (ana_dir / t_id).mkdir()
    (ana_dir / t_id / "main_gen_result.json").write_text(
        json.dumps(
            {
                "stage": "T",
                "donor_map": donor_id,
                "models": [
                    {
                        "arm": "A1",
                        "seed": 1000,
                        "train_run": train_id,
                        "checkpoint": "checkpoint-240",
                        "is_d055": False,
                    }
                ],
                "scores": [{"score_run": main_cache, "result": "done"}],
            }
        ),
        encoding="utf-8",
    )
    runs.set_status(ana_dir / t_id, runs.DONE)
    return t_id, v_id


def test_tier1_driver_run_success_resume_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="main", pilot=False
    )
    t_id, v_id = _setup_mock_driver_root(tmp_path)
    monkeypatch.setattr(runs, "pin_code", lambda _repo: "0" * 40)
    monkeypatch.setattr(tier1_driver, "check_score_keys", lambda _cfg: None)
    stamps = iter(f"20261216-0000{i:02d}" for i in range(1, 20))
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: next(stamps))

    seen_calls: list[dict[str, Any]] = []

    def fake_watched_ok(
        cmd: list[str], *, env: Mapping[str, str], **kwargs: Any
    ) -> tuple[int, float]:
        seen_calls.append({"cmd": list(cmd), "env": dict(env), "has_probe": "cpu_probe" in kwargs})
        out_path = Path(cmd[cmd.index("--out-file") + 1])
        if "vlsft.generate" in cmd:
            gid = "tier1-gen-A1-s1000-black-c240-20261216-000001-aaaaaa"
            gdir = tmp_path / "runs" / gid
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "gen_summary.json").write_text(
                json.dumps({"n": 962, "cap_hits": 0, "empty": 0}), encoding="utf-8"
            )
            runs.set_status(gdir, runs.DONE)
            out_path.write_text(str(gdir) + "\n", encoding="utf-8")
        else:
            assert "--variant" in cmd
            assert cmd[cmd.index("--variant") + 1] == "n8-black"
            # Both main Stage-T cache and pre-existing Tier-1 cache auto-discovered
            assert "main-score-A1-s1000-all-20261211-000000-aaaaaa" in cmd
            assert "tier1-score-N1tmpl-s0-n1-tmpl-20261215-000000-aaaaaa" in cmd
            sid = "tier1-score-A1-s1000-n8-black-20261216-000002-aaaaaa"
            sdir = tmp_path / "runs" / sid
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "guards.json").write_text(
                json.dumps({"cache_stats": {"hits": 10, "misses": 952}}), encoding="utf-8"
            )
            (sdir / "pair_cache.jsonl").write_text("{}\n", encoding="utf-8")
            runs.set_status(sdir, runs.DONE)
            out_path.write_text(str(sdir) + "\n", encoding="utf-8")
        return 0, 1.5

    folder = tier1_driver.run_driver(
        cfg,
        tmp_path,
        t_from=t_id,
        v_from=v_id,
        tracks=["N8"],
        gpus=["0"],
        say_=lambda _m: None,
        watched=fake_watched_ok,
        poll_s=0.01,
    )
    assert folder.name.startswith("tier1-drivern8-")
    assert runs.read_status(folder) == runs.DONE
    assert len(seen_calls) == 2
    assert all(c["has_probe"] for c in seen_calls)
    assert runs.ANNOUNCE_ENV in seen_calls[0]["env"]
    assert seen_calls[0]["env"]["VLSFT_SERVER_ROOT"] == str(tmp_path)
    rec = json.loads((folder / "tier1_driver_result.json").read_text(encoding="utf-8"))
    assert len(rec["gens"]) == 1 and len(rec["scores"]) == 1

    # Resume carries both gen & score with zero subprocess invocations
    called_resume = 0

    def fail_if_called(*_a: Any, **_kw: Any) -> tuple[int, float]:
        nonlocal called_resume
        called_resume += 1
        return 0, 0.1

    folder2 = tier1_driver.run_driver(
        cfg,
        tmp_path,
        t_from=t_id,
        v_from=v_id,
        tracks=["N8"],
        gpus=["0"],
        resume_from=[folder.name],
        say_=lambda _m: None,
        watched=fail_if_called,
        poll_s=0.01,
    )
    assert called_resume == 0 and runs.read_status(folder2) == runs.DONE

    # Non-zero exit marks announced folder failed and raises Tier1DriverError
    bad_gen_dir = tmp_path / "runs" / "tier1-gen-A1-s1000-flip-c240-20261216-000003-aaaaaa"

    def fake_watched_rc2(
        _cmd: list[str], *, env: Mapping[str, str], **_kw: Any
    ) -> tuple[int, float]:
        bad_gen_dir.mkdir(parents=True)
        runs.set_status(bad_gen_dir, runs.RUNNING)
        Path(env[runs.ANNOUNCE_ENV]).write_text(f"{bad_gen_dir}\n", encoding="utf-8")
        return 2, 0.4

    with pytest.raises(tier1_driver.Tier1DriverError, match="generation pass"):
        tier1_driver.run_driver(
            cfg,
            tmp_path,
            t_from=t_id,
            v_from=v_id,
            tracks=["N5"],
            gpus=["0"],
            no_score=True,
            say_=lambda _m: None,
            watched=fake_watched_rc2,
            poll_s=0.01,
        )
    assert runs.read_status(bad_gen_dir).startswith("failed:")

    # StallError inside worker lane must propagate and mark announced folder failed
    stall_dir = tmp_path / "runs" / "tier1-gen-base-s0-zs-real-20261216-000004-aaaaaa"

    def fake_watched_stall(
        _cmd: list[str], *, env: Mapping[str, str], **_kw: Any
    ) -> tuple[int, float]:
        stall_dir.mkdir(parents=True)
        runs.set_status(stall_dir, runs.RUNNING)
        Path(env[runs.ANNOUNCE_ENV]).write_text(f"{stall_dir}\n", encoding="utf-8")
        raise watchdog.StallError("simulated stall")

    with pytest.raises(watchdog.StallError, match="simulated stall"):
        tier1_driver.run_driver(
            cfg,
            tmp_path,
            t_from=t_id,
            v_from=v_id,
            tracks=["N3a"],
            gpus=["0"],
            no_score=True,
            say_=lambda _m: None,
            watched=fake_watched_stall,
            poll_s=0.01,
        )
    assert runs.read_status(stall_dir).startswith("failed: stalled")


def test_cluster_mean_nonzero_constant_delta_runs_perm() -> None:
    """D-209 / M5: constant non-zero deltas must run group sign-flip, not return p = 1.0."""
    groups = np.arange(20, dtype=np.int64)
    rng = np.random.default_rng(12345)

    res_pos = T1.cluster_mean_and_test(
        np.full(20, 0.5),
        groups,
        n_boot=200,
        n_perm=2000,
        perm_batch=1000,
        rng_boot=rng,
        rng_perm=np.random.default_rng(12345),
        run_perm=True,
    )
    assert res_pos["degenerate"] is True
    assert res_pos["mean"] == pytest.approx(0.5)
    assert res_pos["p"] is not None and res_pos["p"] < 0.01

    res_zero = T1.cluster_mean_and_test(
        np.zeros(20),
        groups,
        n_boot=200,
        n_perm=2000,
        perm_batch=1000,
        rng_boot=rng,
        rng_perm=np.random.default_rng(12345),
        run_perm=True,
    )
    assert res_zero["degenerate"] is True
    assert res_zero["p"] == 1.0


def test_collect_driver_runs_status_and_score_merge(tmp_path: Path) -> None:
    ana = tmp_path / "analysis"
    ana.mkdir()
    # Missing STATUS file must fail closed
    d_missing = ana / "tier1-drivern8-20261216-000000"
    d_missing.mkdir()
    (d_missing / "tier1_driver_result.json").write_text(
        json.dumps({"gens": [], "scores": []}), encoding="utf-8"
    )
    with pytest.raises(T1.Tier1AnalysisError, match="missing STATUS"):
        T1._collect_driver_runs(tmp_path, [d_missing.name])

    # Later unscored driver must NOT clobber earlier scored driver's score_run
    d_scored = ana / "tier1-drivern8-20261216-000001"
    d_scored.mkdir()
    runs.set_status(d_scored, runs.DONE)
    gen_entry = {
        "track": "N8",
        "arm": "A1",
        "seed": 1000,
        "condition": "black",
        "gen_run": "tier1-gen-A1-s1000-black",
        "result": "done",
    }
    (d_scored / "tier1_driver_result.json").write_text(
        json.dumps(
            {
                "gens": [gen_entry],
                "scores": [
                    {
                        "gen_run": "tier1-gen-A1-s1000-black",
                        "score_run": "tier1-score-A1-s1000-n8-black",
                        "result": "done",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    d_unscored = ana / "tier1-drivern8-20261216-000002"
    d_unscored.mkdir()
    runs.set_status(d_unscored, runs.DONE)
    (d_unscored / "tier1_driver_result.json").write_text(
        json.dumps({"gens": [gen_entry], "scores": []}), encoding="utf-8"
    )
    merged = T1._collect_driver_runs(tmp_path, [d_scored.name, d_unscored.name])
    assert merged["N8"][0]["score_run"] == "tier1-score-A1-s1000-n8-black"


# ----- 4. D-119 proportion stats & end-to-end Tier-1 exploratory analysis -----


def test_d119_proportion_and_newcombe_math() -> None:
    # Check against SciPy exact Wilson & Clopper-Pearson at n=100, k=0 and k=3
    for k, n in ((0, 100), (3, 100), (50, 100), (10, 80)):
        w_lo, w_hi = T1.wilson_ci(k, n)
        ref_w = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert w_lo == pytest.approx(ref_w.low, abs=1e-9)
        assert w_hi == pytest.approx(ref_w.high, abs=1e-9)

        cp_lo, cp_hi = T1.clopper_pearson_ci(k, n)
        ref_cp = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        assert cp_lo == pytest.approx(ref_cp.low, abs=1e-9)
        assert cp_hi == pytest.approx(ref_cp.high, abs=1e-9)

    assert T1.zero_event_upper_bound(100) == pytest.approx(1.0 - 0.05**0.01, abs=1e-12)
    # Worked example (n5_swap_rate_statistics_choice.md §3.1): 40/100 vs 100/500 -> [+0.102, +0.303]
    lo, hi = T1.newcombe_diff_ci(40, 100, 100, 500)
    assert lo == pytest.approx(0.102, abs=0.005)
    assert hi == pytest.approx(0.303, abs=0.005)


def test_n5_side_classifiers() -> None:
    assert T1.simple_side("Small left pleural effusion.") == "left"
    assert T1.simple_side("Right upper lobe opacity.") == "right"
    assert T1.simple_side("Left and right effusions.") == "both"
    assert T1.simple_side("No acute cardiopulmonary abnormality.") == "none"

    assert T1.classify_side_transition("left", "left") == "kept"
    assert T1.classify_side_transition("left", "right") == "swapped"
    assert T1.classify_side_transition("left", "both") == "both"
    assert T1.classify_side_transition("left", "none") == "dropped"

    # Clinical sides.py filters negated side words whereas D-119 simple_side keeps them
    assert T1.simple_side("No left pleural effusion.") == "left"
    assert T1.clinical_side("No left pleural effusion.") == "none"


def _write_done_gen_and_score(
    runs_dir: Path,
    *,
    gen_id: str,
    score_id: str,
    arm: str,
    seed: int,
    condition: str,
    case_ids: Sequence[str],
    outputs: Sequence[str],
    rouge_vals: Sequence[float],
    rg_vals: Sequence[float],
    green_sig_vals: Sequence[float],
    green_c_vals: Sequence[float] | None = None,
    donor_pass: str | None = None,
    split: str = "T",
) -> None:
    gdir = runs_dir / gen_id
    gdir.mkdir(parents=True)
    gen_rows = []
    for cid, out in zip(case_ids, outputs, strict=True):
        gen_rows.append(
            {
                "schema_version": 1,
                "run_id": gen_id,
                "parent_run": None,
                "checkpoint": "checkpoint-240" if arm in ("A1", "Bt") else None,
                "arm": arm,
                "seed": seed,
                "case_id": cid,
                "split": split,
                "input_condition": "donor" if donor_pass else condition,
                "donor_pass": donor_pass,
                "donor_case_id": ("999" if donor_pass else None),
                "frontal_image_id": None,
                "flipped": condition == "flipped",
                "medoid_id": ("3347" if condition == "medoid" else None),
                "output": out,
                "n_new_tokens": len(out.split()),
                "hit_cap": False,
                "starts_with_impression_prefix": False,
                "decoding": {"do_sample": False, "max_new_tokens": 128},
                "seconds": 0.1,
            }
        )
    schema.write_generations(gdir / "generations.jsonl", gen_rows)
    runs.set_status(gdir, runs.DONE)

    sdir = runs_dir / score_id
    sdir.mkdir(parents=True)
    score_rows = []
    c_vals = green_c_vals or [0.0] * len(case_ids)
    for form in ("stripped", "raw"):
        for cid, r, rg, gs, gc in zip(
            case_ids, rouge_vals, rg_vals, green_sig_vals, c_vals, strict=True
        ):
            row = {
                "run_id": gen_id,
                "arm": arm,
                "seed": seed,
                "case_id": cid,
                "split": split,
                "input_condition": "donor" if donor_pass else condition,
                "donor_pass": donor_pass,
                "form": form,
                "rougeL_f1": r,
                "radgraph_partial": rg,
                "green_sig_count": gs,
                "green_score": 1.0 / (1.0 + gs),
                "green_total_count": gs,
                "green_matched": 1.0,
                "green_sig_a": 0.0,
                "green_sig_b": 0.0,
                "green_sig_c": gc,
                "green_sig_d": 0.0,
                "green_sig_e": 0.0,
                "green_sig_f": 0.0,
                "radgraph_simple": rg,
                "radgraph_complete": rg,
                "radgraph_relation_f1": rg,
                "bertscore_f1": r,
                "radeval_bertscore": r,
                "chexbert_acc_all": 0.9,
                "chexbert_acc_top5": 0.9,
                "ratescore": r,
                "srrbert": r,
            }
            score_rows.append(row)
    (sdir / "scores.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in score_rows), encoding="utf-8"
    )
    runs.set_status(sdir, runs.DONE)


def test_analyze_tier1_end_to_end_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end Tier-1 analysis across N8, N3a, N5, and N1 on a synthetic server root."""
    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="main", pilot=False
    )
    runs_dir = tmp_path / "runs"
    ana_dir = tmp_path / "analysis"
    proc_dir = tmp_path / "data" / "processed" / "split-v1"
    runs_dir.mkdir(parents=True)
    ana_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # 20 synthetic cases: 10 normal (5 groups) + 10 abnormal (8 single-side left/right)
    n_cases = 20
    case_ids = [str(100 + i) for i in range(n_cases)]
    secret_tmpl = "SYNTH_SECRET_NORMAL_BOILERPLATE."
    split_rows = []
    ref_rows = []
    for i, cid in enumerate(case_ids):
        is_norm = i < 10
        gid = (i // 2) if is_norm else (10 + i)
        if is_norm:
            imp = secret_tmpl
        elif i < 14:
            imp = f"Small left pleural effusion case {i}."
        elif i < 18:
            imp = f"Right lower lobe opacity case {i}."
        else:
            imp = f"Bilateral interstitial edema case {i}."
        split_rows.append(
            {
                "uid": cid,
                "slice": "T20" if i < 12 else "T10",
                "group_id": str(gid),
                "label_normal": "True" if is_norm else "False",
                "mesh_stratum": "clean_normal" if is_norm else "abnormal_ref",
                "dup_stratum": "multi" if is_norm else "singleton",
                "big_group": "False",
            }
        )
        ref_rows.append(
            {
                "case_id": int(cid),
                "slice": split_rows[-1]["slice"],
                "impression": imp,
                "group_id": gid,
            }
        )
    with (proc_dir / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(split_rows[0]))
        w.writeheader()
        w.writerows(split_rows)
    (proc_dir / "references.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ref_rows), encoding="utf-8"
    )
    (proc_dir / "SOURCE").write_text("synthetic\n", encoding="utf-8")
    (proc_dir / "SHA256SUMS").write_text(frozen.sums_text(proc_dir), encoding="utf-8")
    split_sha = frozen.sha256_file(proc_dir / "SHA256SUMS")
    monkeypatch.setattr(
        cfg,
        "get",
        lambda k, _orig=cfg.get: (
            {"name": "split", "version": 1, "sha256": split_sha}
            if k == "frozen.split"
            else _orig(k)
        ),
    )

    main_seeds = (1000, 2000, 3000, 4000, 5000)
    t_gens = []
    t_scores = []
    tier1_gens = []
    tier1_scores = []

    def make_outputs(mode: str, seed_idx: int) -> list[str]:
        outs = []
        for i in range(n_cases):
            if i < 10:
                outs.append(secret_tmpl if mode != "base_real" else f"Detailed normal summary {i}.")
            elif i < 14:
                # Flip swaps case 10 on seeds 0 and 1 -> non-zero controlled swap rate
                if mode == "flipped" and i == 10 and seed_idx < 2:
                    outs.append(f"Small right pleural effusion case {i}.")
                else:
                    outs.append(f"Small left pleural effusion case {i}.")
            elif i < 18:
                outs.append(f"Right lower lobe opacity case {i}.")
            else:
                outs.append(f"Bilateral interstitial edema case {i}.")
        return outs

    # Populate main Stage-T pick runs
    for s_idx, s in enumerate(main_seeds):
        for arm, cond, dpass, r_base, g_base in (
            ("A1", "real", None, 0.62, 0.60),
            ("A1", "no_image", None, 0.60, 0.63),
            ("A1", "medoid", None, 0.62, 0.61),
            ("A1", "opposite_label", "opposite_label", 0.62, 0.61),
            ("A1", "same_label", "same_label", 0.62, 0.61),
            ("Bt", "no_image", None, 0.63, 0.60),
        ):
            gid = f"main-gen-{arm}-s{s}-{cond}-20261211-000000-aaaaaa"
            sid = f"main-score-{arm}-s{s}-{cond}-20261211-000001-aaaaaa"
            _write_done_gen_and_score(
                runs_dir,
                gen_id=gid,
                score_id=sid,
                arm=arm,
                seed=s,
                condition=cond,
                donor_pass=dpass,
                case_ids=case_ids,
                outputs=make_outputs(cond, s_idx),
                rouge_vals=[r_base + 0.001 * i for i in range(n_cases)],
                rg_vals=[r_base - 0.05 + 0.001 * i for i in range(n_cases)],
                green_sig_vals=[g_base] * n_cases,
            )
            t_gens.append(
                {
                    "arm": arm,
                    "seed": s,
                    "slice": "T20",
                    "condition": cond,
                    "repeat": None,
                    "view": "pick",
                    "is_d055": False,
                    "gen_run": gid,
                    "result": "done",
                }
            )
            t_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

        # Tier-1 N8 (black) & N5 (flipped)
        for tr, cond, r_val, g_val, gc_val in (
            ("N8", "black", 0.618, 0.605, 0.0),
            ("N5", "flipped", 0.615, 0.612, 0.05),
        ):
            gid = f"tier1-gen-A1-s{s}-{cond}-20261216-000000-bbbbbb"
            sid = f"tier1-score-A1-s{s}-{cond}-20261216-000001-bbbbbb"
            _write_done_gen_and_score(
                runs_dir,
                gen_id=gid,
                score_id=sid,
                arm="A1",
                seed=s,
                condition=cond,
                case_ids=case_ids,
                outputs=make_outputs(cond, s_idx),
                rouge_vals=[r_val + 0.001 * i for i in range(n_cases)],
                rg_vals=[r_val - 0.05 + 0.001 * i for i in range(n_cases)],
                green_sig_vals=[g_val] * n_cases,
                green_c_vals=[gc_val] * n_cases,
            )
            tier1_gens.append(
                {
                    "track": tr,
                    "arm": "A1",
                    "seed": s,
                    "condition": cond,
                    "gen_run": gid,
                    "result": "done",
                }
            )
            tier1_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

    # Tier-1 N3a (base model x 4)
    for cond, dpass, r_val, g_val in (
        ("real", None, 0.35, 1.20),
        ("no_image", None, 0.33, 1.25),
        ("medoid", None, 0.34, 1.22),
        ("opposite_label", "opposite_label", 0.34, 1.23),
    ):
        gid = f"tier1-gen-base-s0-zs-{cond}-20261216-000000-cccccc"
        sid = f"tier1-score-base-s0-zs-{cond}-20261216-000001-cccccc"
        _write_done_gen_and_score(
            runs_dir,
            gen_id=gid,
            score_id=sid,
            arm="base",
            seed=0,
            condition=cond,
            donor_pass=dpass,
            case_ids=case_ids,
            outputs=make_outputs("base_real" if cond == "real" else cond, 0),
            rouge_vals=[r_val + 0.001 * i for i in range(n_cases)],
            rg_vals=[r_val - 0.04 + 0.001 * i for i in range(n_cases)],
            green_sig_vals=[g_val] * n_cases,
        )
        tier1_gens.append(
            {
                "track": "N3a",
                "arm": "base",
                "seed": 0,
                "condition": cond,
                "gen_run": gid,
                "result": "done",
            }
        )
        tier1_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

    # Tier-1 N1 baselines (3)
    for bname, arm, outs, r_val, g_val in (
        ("copy_findings", "N1copy", [f"SYNTH_FINDING_{i}." for i in range(n_cases)], 0.30, 1.50),
        ("lead1_findings", "N1lead1", [f"SYNTH_LEAD1_{i}." for i in range(n_cases)], 0.28, 1.60),
        ("normal_template", "N1tmpl", [secret_tmpl] * n_cases, 0.50, 0.90),
    ):
        gid = f"tier1-n1-{arm}-s0-{bname[:4]}-20261216-000000-dddddd"
        sid = f"tier1-score-{arm}-s0-{bname[:4]}-20261216-000001-dddddd"
        _write_done_gen_and_score(
            runs_dir,
            gen_id=gid,
            score_id=sid,
            arm=arm,
            seed=0,
            condition="no_image",
            case_ids=case_ids,
            outputs=outs,
            rouge_vals=[r_val] * n_cases,
            rg_vals=[r_val - 0.05] * n_cases,
            green_sig_vals=[g_val] * n_cases,
        )
        tier1_gens.append(
            {
                "track": "N1",
                "arm": arm,
                "seed": 0,
                "condition": bname,
                "gen_run": gid,
                "result": "done",
            }
        )
        tier1_scores.append({"gen_run": gid, "score_run": sid, "result": "done"})

    # Write main-mgent and tier1-driver records
    t_id = "main-mgent-20261211-115922"
    (ana_dir / t_id).mkdir()
    (ana_dir / t_id / "main_gen_result.json").write_text(
        json.dumps({"stage": "T", "models": [], "gens": t_gens, "scores": t_scores}),
        encoding="utf-8",
    )
    runs.set_status(ana_dir / t_id, runs.DONE)

    d_id = "tier1-driver-20261216-000000"
    (ana_dir / d_id).mkdir()
    (ana_dir / d_id / "tier1_driver_result.json").write_text(
        json.dumps({"gens": tier1_gens, "scores": tier1_scores}), encoding="utf-8"
    )
    runs.set_status(ana_dir / d_id, runs.DONE)

    # Test non-divisible n_perm vs default perm_batch=10_000 (m2 fix)
    out_dir = T1.analyze_tier1(
        cfg,
        tmp_path,
        t_from=t_id,
        v_from=None,
        driver_ids=[d_id],
        n_boot=1000,
        n_perm=1500,
    )
    assert out_dir.name.startswith("tier1-eval-")
    assert runs.read_status(out_dir) == runs.DONE
    res_json = (out_dir / "tier1_eval_result.json").read_text(encoding="utf-8")
    res_md = (out_dir / "tier1_eval_report.md").read_text(encoding="utf-8")
    res = json.loads(res_json)

    # All 4 Tier-1 tracks present
    for key in ("N8_black_image", "N3a_zero_shot_base", "N5_horizontal_flip", "N1_text_baselines"):
        assert key in res

    # N3a and N1 contrast keys use unambiguous `_vs_` orientation naming (m4)
    assert "sft_A1_real_vs_base_real" in res["N3a_zero_shot_base"]["before_vs_after_sft"]
    assert (
        "A1_real_vs_copy_findings" in res["N1_text_baselines"]["vs_trained_models"]["copy_findings"]
    )

    # N5: 8 single-side ref cases; case 10 swapped on 2/5 seeds -> rate = (2/5)/8 = 0.05
    n5_p = res["N5_horizontal_flip"]["d119_primary_whole_word"]
    n5_hl = n5_p["headline_5seed"]
    assert n5_p["n_ref_single_side"] == 8
    assert n5_hl["seed_averaged_swap_rate"] == pytest.approx(0.05, abs=1e-9)
    assert n5_hl["any_seed_swapped_cases"] == 1
    assert n5_hl["majority_ge3_swapped_cases_descriptive"] == 0
    assert "donor_swap_rate" in n5_p["per_seed"][0]["vs_donor"]["same_label"]
    assert "green_sig_c" in res["N5_horizontal_flip"]["real_vs_flipped_metrics"]["full_test_962"]

    # N1 template collapse uses case-unit (n_cases=20, n_seeds=5) D-037 CI, never flattened 5*n (M4)
    coll = res["N1_text_baselines"]["template_collapse_rates"]["A1_real"]
    assert coll["overall"]["n_cases"] == 20
    assert coll["overall"]["n_seeds"] == 5
    assert coll["overall"]["rate"] == pytest.approx(0.50, abs=1e-9)
    assert coll["overall"]["ci95_d037"] is not None
    assert len(coll["overall"]["per_seed_rates"]) == 5
    assert coll["normal"]["rate"] == pytest.approx(1.00, abs=1e-9)
    assert coll["abnormal"]["rate"] == pytest.approx(0.00, abs=1e-9)

    # Dynamic n_normal/n_abnormal in report header (m3) + None-safe formatting
    assert "Normal (`n=10`) | Abnormal (`n=10`)" in res_md
    res_with_none = json.loads(res_json)
    res_with_none["N5_horizontal_flip"]["d119_primary_whole_word"]["per_seed"][0]["swap_rate"][
        "rate"
    ] = None
    assert "n/a" in T1.render_markdown_report(res_with_none)

    # D-143 check: ZERO raw synthetic findings or template strings in JSON or Markdown!
    for forbidden in (secret_tmpl, "SYNTH_FINDING_", "SYNTH_LEAD1_", "Small left pleural effusion"):
        assert forbidden not in res_json
        assert forbidden not in res_md


# ----- 5. Fir Slurm script static guards -----


def test_tier1_slurm_scripts_fir_rules() -> None:
    slurm_dir = REPO / "slurm"
    for name in (
        "09a_tier1_gen_score_gpu.sbatch",
        "09b_tier1_analysis_cpu.sbatch",
        "09c_tier1_push_results_login.sh",
    ):
        text = (slurm_dir / name).read_text(encoding="utf-8")
        assert "\r\n" not in text, f"CRLF in {name}"
        assert "code-drac-tier1" in text
        assert "archive-tier1" in text

    gpu_txt = (slurm_dir / "09a_tier1_gen_score_gpu.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --account=def-glaucia_gpu" in gpu_txt
    assert "#SBATCH --gpus-per-node=h100:1" in gpu_txt
    assert "#SBATCH --exclude=fc10610,fc10611" in gpu_txt
    assert "THIS_JOB_ARCHIVED" in gpu_txt
    assert "TRACK_ARR" in gpu_txt

    cpu_txt = (slurm_dir / "09b_tier1_analysis_cpu.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --account=def-glaucia_cpu" in cpu_txt

    push_txt = (slurm_dir / "09c_tier1_push_results_login.sh").read_text(encoding="utf-8")
    assert 'EXPECTED_BRANCH="${EXPECTED_BRANCH:-drac-tier1-eval}"' in push_txt
    assert "results-tier1" in push_txt
    assert "tier1-*" in push_txt
    assert "ls-tree -d '@{u}'" in push_txt
