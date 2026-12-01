"""M3/M4 (track m3m4): the four "could corrupt numbers" tests (work_by_phase 1.7) and the helpers.

1. the loss covers only ``<impression><|im_end|>\\n`` (through the M3 trainer's own collator), and
   the logged D-044 target-token counts equal the supervised tokens;
2. no image reaches Bt (the trainer guard raises; no batch carries pixels; no merger wrapper);
3. the trainable count per arm: the formula on the tiny model, and the exact 3B numbers
   (Bt 29,933,568; A1 66,642,176) from the pinned 3B ``config.json`` on the meta device;
4. A1 save -> reload **in bf16**: the merger copy comes back fp32 and bitwise equal to
   ``adapter_model.safetensors``, greedy tokens are identical, and a naive reload fails the same
   check (so the test can see the bug: ``research/merger_fp32_risk_status.md``).

The ``train_env`` tests train the tiny Qwen2.5-VL on the CPU (CI and server only).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")
pytest.importorskip("pyarrow")

import conftest
from fixtures import synth
from vlsft import model as M
from vlsft import nll, pchecks, prompts, schema
from vlsft.config import override
from vlsft.data import cohort, source
from vlsft.train import load_cfg, lr_tag, pre_clip_group_norms, steps_plan

# ----- light tests (laptop) -----


def test_lr_tags_fit_the_run_id_rule() -> None:
    assert [lr_tag(x) for x in (1e-4, 5e-5, 2e-4, 4e-4, 2.5e-5, 1e-5)] == [
        "lr1e-4",
        "lr5e-5",
        "lr2e-4",
        "lr4e-4",
        "lr2p5e-5",
        "lr1e-5",
    ]


def test_nll_condition_defaults_to_the_arms_own_and_refuses_others() -> None:
    assert nll.resolve_condition("A1", None) == "real"
    assert nll.resolve_condition("Bt", None) == "no_image"
    assert nll.resolve_condition("A1", "no_image") == "no_image"
    for arm, cond in (("Bt", "real"), ("A1", "donor"), ("A1", "medoid")):
        with pytest.raises(SystemExit):
            nll.resolve_condition(arm, cond)


def test_nll_input_check_catches_image_content_in_the_wrong_row() -> None:
    np = pytest.importorskip("numpy")
    pad = 7
    with_img = {"input_ids": np.array([[1, pad, pad, 2]]), "pixel_values": np.zeros((4, 3))}
    no_img = {"input_ids": np.array([[1, 2, 3]])}
    nll.check_image_content(with_img, 1, pad)
    nll.check_image_content(no_img, 0, pad)
    for batch, n in ((with_img, 0), (no_img, 1), ({"input_ids": with_img["input_ids"]}, 0)):
        with pytest.raises(nll.InputCheckError):
            nll.check_image_content(batch, n, pad)


def test_no_image_f5_run_ids_fit_at_their_longest() -> None:
    from vlsft import runs

    for lr in (5e-5, 1e-4, 2e-4, 4e-4):  # D-208 (c) grid; the constant run adds -const
        for sl in ("V", "T20"):
            rid = runs.build_run_id(
                phase="pilot",
                stage="nll",
                arm="A1",
                seed=9000,
                variant=f"{sl}-{schema.CONDITION_TO_VARIANT['no_image']}-{lr_tag(lr)}-const",
                cfg6="abcdef",
            )
            assert len(rid) <= 64 and "-noimg-" in rid


def test_half_epoch_plan_on_the_frozen_r_slice() -> None:
    cfg = load_cfg("Bt")
    assert steps_plan(1911, cfg) == {"steps_per_epoch": 120, "save_steps": 60, "max_steps": 600}
    with pytest.raises(SystemExit, match="odd"):
        steps_plan(1911 - 16, cfg)  # 119 steps per epoch


def test_arm_files_set_the_merger_rules() -> None:
    a1, bt = load_cfg("A1"), load_cfg("Bt")
    assert (a1.get("merger.train"), a1.get("merger.lr")) == (True, 1e-5)  # D-055
    assert (bt.get("merger.train"), bt.get("merger.lr")) == (False, None)  # D-054
    assert a1.get("lora.target_regex") == bt.get("lora.target_regex")
    assert a1.get("generation.autocast_bf16") is True  # D-187
    assert a1.get("tracking.wandb_mode") == bt.get("tracking.wandb_mode") == "offline"  # D-189


def test_override_records_the_old_value_and_changes_the_hash() -> None:
    cfg = load_cfg("Bt")
    before = cfg.cfg6()
    override(cfg, "optim.lr", 5e-5, "--lr")
    assert cfg.get("optim.lr") == 5e-5
    assert "was 0.0002" in cfg.leaf("optim.lr").note  # Bt's decided 2e-4 (D-262)
    assert cfg.cfg6() != before


def test_val_loss_forms() -> None:
    pairs = [(2.0, 2), (9.0, 3), (1.0, 1)]
    assert nll.token_loss(pairs) == pytest.approx(12 / 6)  # guide §4 item 1
    assert nll.batch_mean_loss(pairs, 2) == pytest.approx(((11 / 5) + 1.0) / 2)  # the Trainer's


def test_p5_cases_are_8_normal_8_abnormal_distinct() -> None:
    class C:
        def __init__(self, uid: int, normal: bool, f: str, i: str) -> None:
            self.uid, self.label_normal, self.findings, self.impression = uid, normal, f, i

    cases = [C(u, u % 2 == 0, f"f{u // 3}", f"i{u}") for u in range(1, 80)]
    got = pchecks.pick_p5_cases(cases)
    assert len(got) == 16 and sum(c.label_normal for c in got) == 8
    assert len({c.findings for c in got}) == 16 and len({c.impression for c in got}) == 16


def test_pre_clip_group_norms_undo_the_shared_clip_factor() -> None:
    """D-213: one global clip factor c = min(1, cap / (total + 1e-6)) is divided back out."""
    # pre-clip groups 3 and 4 -> total 5, cap 1: c = 1 / (5 + 1e-6); post-clip squares c²·9, c²·16
    c = 1.0 / (5.0 + 1e-6)
    pre = pre_clip_group_norms({"lora": c * c * 9.0, "merger": c * c * 16.0}, 5.0, 1.0)
    assert math.isclose(pre["lora"], 3.0, rel_tol=1e-9)
    assert math.isclose(pre["merger"], 4.0, rel_tol=1e-9)
    # not clipped (total below the cap) and no cap: the post-clip norm is the pre-clip norm
    assert pre_clip_group_norms({"lora": 0.25}, 0.5, 1.0) == {"lora": 0.5}
    assert pre_clip_group_norms({"lora": 4.0}, 2.0, 0.0) == {"lora": 2.0}
    assert pre_clip_group_norms({"lora": 4.0}, float("nan"), 1.0) == {"lora": 2.0}


def test_english_proxy() -> None:
    assert pchecks.is_english("No acute cardiopulmonary disease.")
    assert not pchecks.is_english("   ") and not pchecks.is_english("。。。。")


# ----- train_env: the four tests on the tiny model -----


@pytest.fixture
def cases(tmp_path: Path) -> list[cohort.Case]:
    rows = [
        synth.row(
            uid,
            f"Finding {uid}: heart size normal, lungs clear.",
            f"No acute disease {uid}." if uid % 2 == 0 else f"Impression {uid}.",
        )
        for uid in range(1, 13)
    ]
    sums = synth.write_shards(rows, tmp_path / "shards")
    got = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases
    assert len(got) >= 10
    return got


def tiny_cfg(arm: str) -> Any:
    cfg = load_cfg(arm)
    for key, value in (
        ("train.per_device_batch", 2),
        ("train.num_workers", 0),
        ("optim.name", "adamw_torch"),
    ):
        override(cfg, key, value, "tiny CPU test")
    return cfg


def train_tiny(
    tmp_path: Path, hf_assets: Any, arm: str, cases: list, *, dtype: Any = None, keep: bool = False
) -> tuple[Path, dict, Any, Any]:
    torch = pytest.importorskip("torch")
    from vlsft.train import train_job

    (tmp_path / "runs").mkdir(exist_ok=True)
    cfg = tiny_cfg(arm)
    folder, summary, trainer = train_job(
        cfg,
        tmp_path,
        arm,
        8000,
        phase="pilot",
        stage="train",
        variant="tiny",
        model_dir=hf_assets(conftest.TINY),
        train_cases=cases[:8],
        eval_cases=cases[8:10],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": 4, "save_steps": 2, "max_steps": 4},
        report_to=[],
        device="cpu",
        dtype=dtype or torch.float32,
        keep_trainer=keep,
    )
    return folder, summary, trainer, cfg


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_1_loss_covers_only_the_impression_and_counts_match(tmp_path, hf_assets, cases, arm):
    folder, summary, trainer, _cfg = train_tiny(tmp_path, hf_assets, arm, cases, keep=True)
    tok = trainer.processing_class.tokenizer
    want = {c.impression + prompts.TARGET_SUFFIX for c in cases[:8]}
    batch = next(iter(trainer.get_train_dataloader()))
    for ids, labels in zip(batch["input_ids"], batch["labels"], strict=True):
        assert tok.decode(ids[labels != -100].tolist()) in want  # D-162, through M3's collator
    coll = M.collator(trainer.processing_class)
    expected = sum(
        int((coll([M.RowDataset([r])[0]])["labels"] != -100).sum())
        for r in M.make_rows(cases[:8], arm)
    )
    logs = [json.loads(x) for x in (folder / "metrics.jsonl").read_text("utf-8").splitlines()]
    epoch1 = [x["target_tokens"] for x in logs if "loss" in x and x["step"] <= 4]
    assert len(epoch1) == 4 and sum(epoch1) == expected  # D-044 counts = supervised tokens
    assert summary["first_epoch_target_tokens"] == expected
    assert [x["step"] for x in logs if "eval_loss" in x] == [0, 2, 4]  # eval_on_start + half-epochs
    for x in (x for x in logs if "grad_norm" in x):  # D-213: per-group pre-clip norms add up
        groups = [x["grad_norm_lora"]] + ([x["grad_norm_merger"]] if arm == "A1" else [])
        assert ("grad_norm_merger" in x) == (arm == "A1")
        assert math.isclose(math.hypot(*groups), x["grad_norm"], rel_tol=1e-3)
    assert summary["checkpoints"] == ["checkpoint-2", "checkpoint-4"]  # every one kept


@pytest.mark.train_env
def test_2_no_image_reaches_bt(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    _folder, summary, trainer, _cfg = train_tiny(tmp_path, hf_assets, "Bt", cases, keep=True)
    for batch in trainer.get_train_dataloader():
        assert batch.get("pixel_values") is None and batch.get("image_grid_thw") is None
        assert not bool((batch["input_ids"] == trainer.image_pad_id).any())
    assert M.merger_wrappers(trainer.model) == []
    assert summary["first_step_grads"]["merger_total"] == 0
    assert summary["first_step_grads"]["vision_with_grad"] == 0
    a1_batch = M.collator(trainer.processing_class)([M.RowDataset(M.make_rows(cases[:1], "A1"))[0]])
    with pytest.raises(M.ModelCheckError, match="image"):
        trainer.compute_loss(trainer.model, a1_batch)
    assert torch.is_tensor(a1_batch["pixel_values"])
    with pytest.raises(prompts.PromptError):
        M.make_rows(cases[:1], "Bt", "real")


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_3_trainable_count_per_arm(tmp_path, hf_assets, cases, arm):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    _, summary, _, _cfg = train_tiny(tmp_path, hf_assets, arm, cases)
    assert summary["trainable"] == summary["expected_trainable"] > 0
    tiny = transformers.AutoConfig.from_pretrained(hf_assets(conftest.TINY))
    with torch.device("meta"):
        base = transformers.Qwen2_5_VLForConditionalGeneration(tiny)
    merger = sum(p.numel() for p in M.base_merger(base).parameters())
    lora_only = M.expected_trainable(base, load_cfg("Bt"))
    assert summary["trainable"] == lora_only + (merger if arm == "A1" else 0)
    big = transformers.AutoConfig.from_pretrained(hf_assets(conftest.QWEN_3B))
    with torch.device("meta"):
        model_3b = transformers.Qwen2_5_VLForConditionalGeneration(big)
    assert M.expected_trainable(model_3b, load_cfg(arm)) == M.EXPECTED_3B[arm]  # guide P4


@pytest.mark.train_env
def test_4_a1_save_reload_in_bf16_keeps_the_fp32_merger(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    from peft import PeftModel

    from vlsft import generate as G

    bf16 = torch.bfloat16
    folder, summary, trainer, cfg = train_tiny(
        tmp_path, hf_assets, "A1", cases, dtype=bf16, keep=True
    )
    assert summary["merger_dtype"] == "float32" and summary["merger_max_change"] > 0
    model_dir = hf_assets(conftest.TINY)
    ckpt = folder / "checkpoints" / "checkpoint-4"
    saved = M.saved_merger_tensors(ckpt)
    assert saved and all(t.dtype == torch.float32 for t in saved.values())
    live = {
        k: v.detach().cpu().clone() for k, v in M.merger_copy(trainer.model).state_dict().items()
    }
    assert all(torch.equal(live[k], saved[k]) for k in saved)

    proc = trainer.processing_class
    rows = M.make_rows(cases[8:10], "A1")
    dec = {**G.decoding(cfg), "max_new_tokens": 8}
    before = G.generate(trainer.model.eval(), proc, rows, "cpu", dec)

    naive = PeftModel.from_pretrained(M.load_model(model_dir, bf16, "cpu"), ckpt).eval()
    assert M.merger_matches_saved(naive, saved)  # the bug: rounded to bf16 on reload

    model, info = M.load_trained(model_dir, ckpt, cfg, bf16, "cpu")
    assert info["merger_fix"] == "fix1"  # Fix 1 alone holds (no fallback needed)
    assert M.merger_matches_saved(model, saved) == []  # fp32 and bitwise equal
    assert any(p.dtype == bf16 for p in model.parameters())  # the bug's setting: a bf16 base
    after = G.generate(model, proc, rows, "cpu", dec)
    assert [a["ids"] for a in after] == [b["ids"] for b in before]
    assert (
        pchecks.states_equal(pchecks.adapter_state(trainer.model), pchecks.adapter_state(model))
        == []
    )

    gen_folder, _out = G.gen_job(
        cfg,
        tmp_path,
        arm="A1",
        seed=8000,
        phase="pilot",
        model=model,
        proc=proc,
        cases=cases[8:10],
        slice_="V",
        condition="real",
        variant="img-c4",
        inputs={"synthetic": "0" * 64},
        parent_run=folder.name,
        checkpoint="checkpoint-4",
        device="cpu",
        extra=info,
    )
    got = list(schema.read_generations(gen_folder / "generations.jsonl"))
    assert [g["case_id"] for g in got] == [str(c.uid) for c in cases[8:10]]
    assert all(g["parent_run"] == folder.name and g["split"] == "V" for g in got)


@pytest.mark.train_env
def test_bt_reload_has_no_merger_and_same_tokens(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    from vlsft import generate as G

    folder, _, trainer, cfg = train_tiny(tmp_path, hf_assets, "Bt", cases, keep=True)
    ckpt = folder / "checkpoints" / "checkpoint-4"
    assert M.saved_merger_tensors(ckpt) == {}
    rows = M.make_rows(cases[8:10], "Bt")
    dec = {**G.decoding(cfg), "max_new_tokens": 8}
    before = G.generate(trainer.model.eval(), trainer.processing_class, rows, "cpu", dec)
    model, info = M.load_trained(hf_assets(conftest.TINY), ckpt, cfg, torch.float32, "cpu")
    assert info["merger_fix"] is None
    after = G.generate(model, trainer.processing_class, rows, "cpu", dec)
    assert [a["ids"] for a in after] == [b["ids"] for b in before]


@pytest.mark.train_env
def test_per_case_nll_matches_the_trainer_eval_loss_form(tmp_path, hf_assets, cases):
    _, _, trainer, cfg = train_tiny(tmp_path, hf_assets, "Bt", cases, keep=True)
    rows = M.make_rows(cases[8:10], "Bt")
    pairs = nll.per_case_nll(trainer.model, trainer.processing_class, rows, "cpu", amp=False)
    assert all(t > 0 and x > 0 for x, t in pairs)
    ev = trainer.evaluate()["eval_loss"]
    assert nll.batch_mean_loss(pairs, cfg.get("train.eval_batch")) == pytest.approx(ev, abs=1e-4)


# ----- train_env: every job the user will paste, on the tiny model (CPU) -----


def _check(tmp_path: Path, cfg: Any, tag: str, arm: str) -> pchecks.Check:
    (tmp_path / "runs").mkdir(exist_ok=True)
    return pchecks.Check(
        cfg,
        tmp_path,
        tag=tag,
        arm=arm,
        seed=8000,
        variant="tiny",
        inputs={"synthetic": "0" * 64},
        determinism="test",
    )


def _result(chk: pchecks.Check) -> dict:
    from vlsft import runs

    assert runs.read_status(chk.folder) == runs.DONE
    return json.loads((chk.folder / f"{chk.tag}_result.json").read_text("utf-8"))


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_p1_runs_and_writes_schema_valid_generations(tmp_path, hf_assets, cases, arm):
    torch = pytest.importorskip("torch")
    cfg = tiny_cfg(arm)
    chk = _check(tmp_path, cfg, "p1", arm)
    chk.run(
        lambda c: pchecks.p1_body(
            c,
            model_dir=hf_assets(conftest.TINY),
            cases=cases[8:10],
            arm=arm,
            seed=8000,
            root=tmp_path,
            inputs={"synthetic": "0" * 64},
            device="cpu",
            dtype=torch.float32,
        )
    )
    res = _result(chk)
    assert res["criteria"]["system message present"]["verdict"] == "PASS"
    gen = tmp_path / "runs" / res["info"]["gen_run"]
    got = list(schema.read_generations(gen / "generations.jsonl"))
    assert len(got) == 2 and all(g["parent_run"] == chk.run_id for g in got)
    assert not (chk.folder / "log.txt").read_text("utf-8").count("finding: Finding")


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_p3_mask_audit_passes(tmp_path, hf_assets, cases, arm):
    chk = _check(tmp_path, tiny_cfg(arm), "p3", arm)
    ok = chk.run(
        lambda c: pchecks.p3_body(
            c,
            model_dir=hf_assets(conftest.TINY),
            slices={"R": cases[:8], "V": cases[8:10]},
            arm=arm,
        )
    )
    assert ok, _result(chk)
    assert _result(chk)["info"]["n_rows"] == 10


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_p4_step0_checks_pass(tmp_path, hf_assets, cases, arm):
    torch = pytest.importorskip("torch")
    chk = _check(tmp_path, tiny_cfg(arm), "p4", arm)
    ok = chk.run(
        lambda c: pchecks.p4_body(
            c,
            model_dir=hf_assets(conftest.TINY),
            r_cases=cases[:8],
            v_cases=cases[8:10],
            arm=arm,
            seed=8000,
            device="cpu",
            dtype=torch.float32,
            train_sum=True,
        )
    )
    res = _result(chk)
    assert ok, res
    assert (
        res["criteria"]["P4b |step-0 val loss - reference| < 1e-3 (all of V)"]["verdict"] == "PASS"
    )
    assert res["info"]["d044_base_train_sum"]["n_cases"] == 8


@pytest.mark.train_env
@pytest.mark.parametrize("check", ["p5", "p6"])
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_p5_p6_run_end_to_end(tmp_path, hf_assets, cases, monkeypatch, check, arm):
    torch = pytest.importorskip("torch")
    for name, value in (("P5_N", 4), ("P5_STEPS", 2), ("P6_STEPS", 2), ("P6_N", 2)):
        monkeypatch.setattr(pchecks, name, value)
    (tmp_path / "runs").mkdir()
    pchecks.run_p5_p6(
        check,
        tiny_cfg(arm),
        tmp_path,
        arm,
        8000,
        model_dir=hf_assets(conftest.TINY),
        slices={"R": cases[:8], "V": cases[8:10]},
        inputs={"synthetic": "0" * 64},
        report_to=[],
        warn_only=False,
        device="cpu",
        dtype=torch.float32,
    )
    (judge,) = (tmp_path / "runs").glob(f"pilot-{check}judge-*")
    res = json.loads((judge / f"{check}judge_result.json").read_text("utf-8"))
    assert res["overall"] in ("PASS", "FAIL")  # ran to the end; the tiny model can't overfit
    if check == "p6":
        crit = res["criteria"]
        assert crit["2/2 identical greedy outputs after reload (batch 1)"]["verdict"] == "PASS"
        assert crit["trained tensors equal after reload (bitwise, dtype)"]["verdict"] == "PASS"
        assert crit["LoRA gets gradients; vision tower none"]["verdict"] == "PASS"
    else:
        assert len(res["info"]["case_ids"]) == 4
        assert len(list((tmp_path / "runs").glob(f"pilot-p5-{arm}-s8000-detlean-*"))) == 1


@pytest.mark.train_env
def test_p5_timing_run_trains_only(tmp_path, hf_assets, cases, monkeypatch):
    """research/p5_determinism_speed_choice.md §8: --steps N --phase xdet trains N steps of the
    P5 recipe in an x-phase folder, with no generation and no judge."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(pchecks, "P5_N", 4)
    (tmp_path / "runs").mkdir()
    ok = pchecks.run_p5_p6(
        "p5",
        tiny_cfg("Bt"),
        tmp_path,
        "Bt",
        8000,
        model_dir=hf_assets(conftest.TINY),
        slices={"R": cases[:8], "V": cases[8:10]},
        inputs={"synthetic": "0" * 64},
        report_to=[],
        warn_only=False,
        device="cpu",
        dtype=torch.float32,
        det_mode="hf",
        steps=2,
        phase="xdet",
    )
    assert ok
    folders = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert len(folders) == 1 and folders[0].startswith("xdet-p5-Bt-s8000-dethf-t2-")
    summary = json.loads((tmp_path / "runs" / folders[0] / "train_summary.json").read_text("utf-8"))
    assert summary["sec_per_step_wall"] is not None


@pytest.mark.train_env
def test_nll_job_and_job_config_read_a_training_run(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    from vlsft.train import job_config

    folder, _, _, _ = train_tiny(tmp_path, hf_assets, "A1", cases)
    _cfg, root, arm, seed, meta = job_config(folder)
    assert (root, arm, seed, meta["variant"]) == (tmp_path, "A1", 8000, "tiny")
    out = nll.nll_job(
        tiny_cfg("A1"),
        tmp_path,
        arm=arm,
        seed=seed,
        train_meta=meta,
        train_run=folder,
        model_dir=hf_assets(conftest.TINY),
        cases=cases[8:10],
        slice_="V",
        inputs={"synthetic": "0" * 64},
        device="cpu",
        dtype=torch.float32,
    )
    lines = (out / "nll.csv").read_text("utf-8").splitlines()
    assert lines[0] == "step,case_id,nll_sum,n_tokens"
    assert sorted({int(x.split(",")[0]) for x in lines[1:]}) == [0, 2, 4]
    assert len(lines) == 1 + 3 * 2
    assert out.name.startswith("pilot-nll-A1-s8000-V-tiny-")


@pytest.mark.train_env
def test_nll_no_image_condition_on_a1(tmp_path, hf_assets, cases, monkeypatch):
    """D-056 F5 pass: no image reaches the model, the input equals Bt's and the generation
    prompt (D-116), token counts match, the default job is unchanged, and the condition is
    recorded in the run ID, run_meta.json and nll_summary.json."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from vlsft import generate as G
    from vlsft import runs
    from vlsft.train import job_config

    folder, _, _, _ = train_tiny(tmp_path, hf_assets, "A1", cases)
    _cfg, root, arm, seed, meta = job_config(folder)
    stamps = iter(f"20261127-1200{i:02d}" for i in range(10))
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: next(stamps))
    model_dir = hf_assets(conftest.TINY)
    kw = {
        "arm": arm,
        "seed": seed,
        "train_meta": meta,
        "train_run": folder,
        "model_dir": model_dir,
        "cases": cases[8:10],
        "slice_": "V",
        "inputs": {"synthetic": "0" * 64},
        "device": "cpu",
        "dtype": torch.float32,
    }
    default = nll.nll_job(tiny_cfg("A1"), root, **kw)
    real = nll.nll_job(tiny_cfg("A1"), root, condition="real", **kw)
    noimg = nll.nll_job(tiny_cfg("A1"), root, condition="no_image", **kw)

    # the default job: same ID shape and bytes as an explicit "real" job
    assert default.name.startswith("pilot-nll-A1-s8000-V-tiny-") and "noimg" not in default.name
    assert (default / "nll.csv").read_bytes() == (real / "nll.csv").read_bytes()
    # ... and its step-0 rows equal the pre-change call, per_case_nll(M.iter_rows(cases, arm))
    proc = M.load_processor(model_dir, tiny_cfg("A1"))
    base = M.load_model(model_dir, torch.float32, "cpu")
    M.cast_merger_fp32(base)
    old = nll.per_case_nll(base.eval(), proc, M.iter_rows(cases[8:10], "A1"), "cpu")
    lines = (default / "nll.csv").read_text("utf-8").splitlines()[1:]
    assert [ln for ln in lines if ln.startswith("0,")] == [
        f"0,{c.uid},{x!r},{t}" for c, (x, t) in zip(cases[8:10], old, strict=True)
    ]

    # the no-image job: its own folder, condition recorded everywhere
    assert noimg.name.startswith("pilot-nll-A1-s8000-V-noimg-tiny-")
    rm = json.loads((noimg / "run_meta.json").read_text("utf-8"))
    assert (rm["input_condition"], rm["arm_own_condition"]) == ("no_image", False)
    sm = json.loads((noimg / "nll_summary.json").read_text("utf-8"))
    assert (sm["condition"], sm["arm_own_condition"]) == ("no_image", False)
    rd = json.loads((default / "run_meta.json").read_text("utf-8"))
    assert (rd["input_condition"], rd["arm_own_condition"]) == ("real", True)

    def rows(path):
        return [ln.split(",") for ln in (path / "nll.csv").read_text("utf-8").splitlines()[1:]]

    img_rows, no_rows = rows(default), rows(noimg)
    assert [(r[0], r[1], r[3]) for r in img_rows] == [(r[0], r[1], r[3]) for r in no_rows]
    assert any(a[2] != b[2] for a, b in zip(img_rows, no_rows, strict=True))  # image mattered

    # no image token or pixel reaches the model under no_image
    pad = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)

    class Spy:
        training = False

        def __init__(self):
            self.seen = []

        def eval(self):
            return self

        def train(self, _mode=True):
            return self

        def __call__(self, **b):
            self.seen.append(b)
            return SimpleNamespace(
                logits=torch.zeros(1, b["input_ids"].shape[1], len(proc.tokenizer))
            )

    spy = Spy()
    nll.per_case_nll(spy, proc, M.iter_rows(cases[8:10], "A1", "no_image"), "cpu", amp=False)
    assert len(spy.seen) == 2
    for b in spy.seen:
        assert b.get("pixel_values") is None and b.get("image_grid_thw") is None
        assert not bool((b["input_ids"] == pad).any())

    # the same input as Bt's own rows and as the no-image generation prompt (D-116)
    coll = M.collator(proc)
    for c in cases[8:10]:
        a1 = coll([M.RowDataset(M.make_rows([c], "A1", "no_image"))[0]])
        bt = coll([M.RowDataset(M.make_rows([c], "Bt"))[0]])
        assert torch.equal(a1["input_ids"], bt["input_ids"])
        assert torch.equal(a1["labels"], bt["labels"])
        row = M.make_rows([c], "A1", "no_image")[0]
        enc = proc(
            text=[G.render(proc, row)], images=None, return_tensors="pt", add_special_tokens=False
        )
        n = int((a1["labels"][0] == -100).sum())
        assert torch.equal(a1["input_ids"][0, :n], enc["input_ids"][0])


def test_launcher_reads_the_folder_from_the_out_file(tmp_path) -> None:
    import importlib.util
    import sys

    path = Path(__file__).resolve().parent.parent / "scripts" / "lrcheck_launch.py"
    spec = importlib.util.spec_from_file_location("lrcheck_launch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    target = tmp_path / "runs" / "pilot-train-Bt-s9000-lr1e-4-x"
    code = f"import sys, pathlib; pathlib.Path(sys.argv[2]).write_text({str(target)!r})"
    assert mod.run_job([sys.executable, "-c", code], "test") == target
    assert mod.run_job([sys.executable, "-c", "raise SystemExit(3)"], "test") is None


def test_wandb_start_falls_back_to_offline(monkeypatch) -> None:
    """A failed online W&B start must not fail the run (2026-11-25, Bt P5 timeout)."""
    from vlsft.train import init_wandb

    calls, said = [], []

    class FakeWandb:
        def init(self, **kw):
            calls.append(kw.get("mode"))
            if kw.get("mode") != "offline":
                raise TimeoutError("Timed out waiting for response")
            return "offline-run"

    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert init_wandb(FakeWandb(), said.append, project="p") == "offline-run"
    assert calls == [None, "offline"] and "offline" in said[0]
    calls.clear()
    monkeypatch.setenv("WANDB_MODE", "offline")
    with pytest.raises(TimeoutError):  # offline asked for explicitly: no retry loop
        init_wandb(FakeWandb(), said.append, project="p")


@pytest.mark.train_env
def test_main_stage_train_and_f5_read_only_decided_keys(tmp_path, hf_assets, cases):
    """D-262 & D-283: at stage main (pilot=False) a tiny training and its F5 job run with unused
    candidate keys still undecided (scoring keys decided by D-283); every key read is decided."""
    torch = pytest.importorskip("torch")
    from vlsft.train import TRAIN_KEYS, job_config, train_job

    (tmp_path / "runs").mkdir(exist_ok=True)
    cfg = load_cfg("A1", "main", False)
    assert not any(k.key.startswith("scoring.") for k in cfg.placeholders())  # D-283: all decided
    assert any(k.key == "prompt.image_only_user_text" for k in cfg.placeholders())  # candidate
    for key, value in (("train.per_device_batch", 2), ("train.num_workers", 0)):
        override(cfg, key, value, "tiny CPU test")
    folder, _, _ = train_job(
        cfg,
        tmp_path,
        "A1",
        1000,
        phase="main",
        stage="train",
        variant="tiny",
        model_dir=hf_assets(conftest.TINY),
        train_cases=cases[:8],
        eval_cases=cases[8:10],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": 4, "save_steps": 2, "max_steps": 4},
        report_to=[],
        device="cpu",
        dtype=torch.float32,
    )
    assert folder.name.startswith("main-train-A1-s1000-tiny-")
    assert set(cfg.keys_read) <= set(TRAIN_KEYS)
    meta = json.loads((folder / "train_meta.json").read_text("utf-8"))
    assert (meta["stage"], meta["pilot"]) == ("main", False)
    jcfg, root, arm, seed, meta = job_config(folder)
    assert (jcfg.pilot, jcfg.peek("run.stage")) == (False, "main")
    out = nll.nll_job(
        jcfg,
        root,
        arm=arm,
        seed=seed,
        train_meta=meta,
        train_run=folder,
        model_dir=hf_assets(conftest.TINY),
        cases=cases[8:10],
        slice_="V",
        inputs={"synthetic": "0" * 64},
        device="cpu",
        dtype=torch.float32,
    )
    assert out.name.startswith("main-nll-A1-s1000-V-tiny-")
    assert all(jcfg.leaf(k) is None or jcfg.leaf(k).is_final for k in jcfg.keys_read)
