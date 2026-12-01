"""A26 (track a26-adaptive-ft) on the tiny Qwen2.5-VL, CPU: the real Trainer runs A26's schedule.

- A1 (both optimizer groups): a scripted val loss forces trigger -> resumption -> trigger -> stop;
  every update's logged LR (LoRA and merger) equals the hand-written schedule, the run stops at
  the end of the cool-down, every half-epoch checkpoint is on disk (the last one at the stop step,
  with the scheduler state), and the readouts file says what happened.
- Bt: a run that keeps improving stops at the cap; the in-run ``eval_token_loss`` equals F5's
  per-case token-level loss on the same model (guide section 4 item 1's quantity), and evals in
  batches of one make the two loss forms differ, so the test tells them apart; the F5 job
  reads an A26 run.
- The pre-trigger and cool-down LR lambdas equal transformers' own schedules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")
pytest.importorskip("pyarrow")

import conftest
from fixtures import synth
from vlsft import aft as A
from vlsft import model as M
from vlsft import nll
from vlsft.config import override
from vlsft.data import cohort, source

SPE = 4  # 8 training cases, batch 2, no accumulation


@pytest.fixture
def cases(tmp_path: Path) -> list[cohort.Case]:
    """The same 12 synthetic cases as ``test_m3m4.py``'s fixture."""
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


def tiny_a26_cfg(arm: str) -> Any:
    cfg = A.a26_config(arm)
    for key, value in (
        ("train.per_device_batch", 2),
        ("train.num_workers", 0),
        ("optim.name", "adamw_torch"),
        ("sched.warmup_steps", 1),
    ):
        override(cfg, key, value, "tiny CPU test")
    return cfg


def train_tiny_a26(
    tmp_path: Path, hf_assets: Any, arm: str, cases, ctl, script, keep=False, eval_batch=None
):
    torch = pytest.importorskip("torch")
    from transformers import TrainerCallback

    from vlsft.train import train_job

    class GroupLRs(TrainerCallback):
        """The LR each optimizer group really holds when update ``step + 1`` begins."""

        def __init__(self) -> None:
            self.seen: dict[int, list[float]] = {}

        def on_step_begin(self, _args, state, _control, **kw):
            self.seen[state.global_step + 1] = [g["lr"] for g in kw["optimizer"].param_groups]

    rec = GroupLRs()

    (tmp_path / "runs").mkdir(exist_ok=True)
    cfg = tiny_a26_cfg(arm)
    if eval_batch is not None:
        override(cfg, "train.eval_batch", eval_batch, "tiny CPU test: tell the loss forms apart")

    def val_of(metrics: dict, step: int) -> float:
        return script.get(step, float(metrics[A.VAL_KEY]))

    mixin, cb = A.trainer_hooks(ctl, val_of)
    folder, summary, trainer = train_job(
        cfg,
        tmp_path,
        arm,
        1000,
        phase=A.PHASE,
        stage="train",
        variant=A.variant_for(cfg.get("optim.lr")),
        model_dir=hf_assets(conftest.TINY),
        train_cases=cases[:8],
        eval_cases=cases[8:10],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": SPE, "save_steps": SPE // 2, "max_steps": ctl.max_steps},
        report_to=[],
        device="cpu",
        dtype=torch.float32,
        keep_trainer=keep,
        run_kind=A.RUN_KIND,
        trainer_mixin=mixin,
        extra_callbacks=[cb, rec],
    )
    summary["group_lrs"] = rec.seen
    return folder, summary, trainer, cfg


def logged(folder: Path) -> list[dict]:
    return [json.loads(x) for x in (folder / "metrics.jsonl").read_text("utf-8").splitlines()]


def cool(step: int, start: int, n: int) -> float:
    return max(0.0, (n - (step - start)) / n)


@pytest.mark.train_env
def test_a1_trigger_resume_trigger_stop_on_the_real_trainer(tmp_path, hf_assets, cases):
    ctl = A.Controller(SPE, 1, patience_epochs=2, cap_epochs=10)
    script = {4: 1.0, 8: 0.9, 12: 0.95, 16: 0.96, 20: 0.8, 24: 0.85, 28: 0.9, 32: 0.9}
    folder, summary, _t, cfg = train_tiny_a26(tmp_path, hf_assets, "A1", cases, ctl, script)
    assert folder.name.startswith("ablA26-train-A1-s1000-aft-lr2e-4-")
    assert (folder / "STATUS").read_text().strip() == "done"
    n = 2 * SPE
    # factor for update k is f(k - 1): warm-up 1; constant; cool-down from 12; resumed at 20;
    # cool-down from 24; stop at 32 (2 epochs after the trigger, LR reaches 0 there)
    f = [0.0] + [1.0] * 12 + [cool(s, 12, n) for s in range(13, 20)]
    f += [1.0] * 5 + [cool(s, 24, n) for s in range(25, 32)]
    assert len(f) == 32
    steps = {r["step"]: r for r in logged(folder) if "learning_rate" in r}
    assert sorted(steps) == list(range(1, 33))  # stopped at 32, not the cap (40)
    lr, mlr = cfg.get("optim.lr"), cfg.get("merger.lr")
    assert [steps[k]["learning_rate"] for k in range(1, 33)] == pytest.approx([lr * x for x in f])
    assert [steps[k]["learning_rate_merger"] for k in range(1, 33)] == pytest.approx(
        [mlr * x for x in f]
    )
    # the optimizer's own groups (not only the logged value), incl. the resumption at step 20
    seen = summary["group_lrs"]
    assert sorted(seen) == list(range(1, 33))
    assert [seen[k] for k in range(1, 33)] == [pytest.approx([lr * x, mlr * x]) for x in f]
    evals = [r for r in logged(folder) if A.VAL_KEY in r]
    assert [r["step"] for r in evals] == list(range(0, 33, 2))  # every half epoch, incl. step 0
    assert all("eval_loss" in r for r in evals)
    ckpts = sorted(int(p.name.split("-")[1]) for p in (folder / "checkpoints").glob("checkpoint-*"))
    assert ckpts == list(range(2, 33, 2))
    assert (folder / "checkpoints" / "checkpoint-32" / "scheduler.pt").is_file()
    s = json.loads((folder / A.TRACE_JSON).read_text("utf-8"))
    assert (s["stop_reason"], s["final_step"], s["final_checkpoint"]) == (
        "cooldown_end",
        32,
        "checkpoint-32",
    )
    assert (s["trigger_epochs"], s["resume_epochs"], s["final_lr_factor"]) == ([3, 6], [5], 0.0)
    assert s["best_epoch_step"] == 20
    trace = [json.loads(x) for x in (folder / A.TRACE_JSONL).read_text("utf-8").splitlines()]
    assert [t["kind"] for t in trace if t["kind"] not in ("start", "half")] == [
        "best",
        "best",
        "trigger",
        "cooldown",
        "resume",
        "trigger",
        "cooldown",
        "stop",
    ]
    meta = json.loads((folder / "train_meta.json").read_text("utf-8"))
    assert (meta["phase"], meta["sched"], meta["run_kind"]) == ("ablA26", "constant", A.RUN_KIND)
    assert "checkpoint-32" in summary["checkpoints"]  # train_job sorts these as text


@pytest.mark.train_env
def test_bt_cap_and_the_in_run_val_loss_is_f5s_token_level_loss(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    from vlsft.train import job_config

    ctl = A.Controller(SPE, 1, patience_epochs=2, cap_epochs=3)
    script = {4: 1.0, 8: 0.9, 12: 0.8}
    folder, _s, trainer, cfg = train_tiny_a26(
        tmp_path, hf_assets, "Bt", cases, ctl, script, keep=True, eval_batch=1
    )
    s = json.loads((folder / A.TRACE_JSON).read_text("utf-8"))
    assert (s["stop_reason"], s["final_step"], s["trigger_epochs"]) == ("cap", 12, [])
    steps = {r["step"]: r for r in logged(folder) if "learning_rate" in r}
    lr = cfg.get("optim.lr")
    assert [steps[k]["learning_rate"] for k in range(1, 13)] == pytest.approx([0.0] + [lr] * 11)
    # the trigger's quantity: sum NLL / sum target tokens over V, as F5 computes it per case
    last = [r for r in logged(folder) if A.VAL_KEY in r][-1]
    assert last["step"] == 12
    rows = M.make_rows(cases[8:10], "Bt")
    pairs = nll.per_case_nll(trainer.model, trainer.processing_class, rows, "cpu", amp=False)
    token, case_mean = nll.token_loss(pairs), nll.batch_mean_loss(pairs, 1)
    assert pairs[0][1] != pairs[1][1] and abs(token - case_mean) > 1e-4  # the forms differ here
    assert last[A.VAL_KEY] == pytest.approx(token, abs=1e-6)
    assert last["eval_loss"] == pytest.approx(case_mean, abs=1e-6)
    # the F5 job reads an A26 run (stage ablation; loading keys unchanged by A26's overrides)
    jcfg, root, arm, seed, meta = job_config(folder)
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
    assert out.name.startswith("ablA26-nll-Bt-s1000-V-aft-lr2e-4-")


@pytest.mark.train_env
def test_missing_mixin_is_refused(tmp_path, hf_assets, cases):
    """The callback alone (the mixin forgotten) must fail the run, never train plain constant."""
    torch = pytest.importorskip("torch")
    from vlsft.train import train_job

    (tmp_path / "runs").mkdir()
    ctl = A.Controller(SPE, 1, patience_epochs=2, cap_epochs=3)
    _mixin, cb = A.trainer_hooks(ctl)
    with pytest.raises(A.AFTError, match="not in place"):
        train_job(
            tiny_a26_cfg("Bt"),
            tmp_path,
            "Bt",
            1000,
            phase=A.PHASE,
            stage="train",
            variant="tiny",
            model_dir=hf_assets(conftest.TINY),
            train_cases=cases[:8],
            eval_cases=cases[8:10],
            inputs={"synthetic": "0" * 64},
            plan={"steps_per_epoch": SPE, "save_steps": SPE // 2, "max_steps": ctl.max_steps},
            report_to=[],
            device="cpu",
            dtype=torch.float32,
            extra_callbacks=[cb],
        )
    folder = next((tmp_path / "runs").iterdir())
    assert (folder / "STATUS").read_text().startswith("failed: AFTError")


@pytest.mark.train_env
def test_lambdas_equal_transformers_own_schedules():
    torch = pytest.importorskip("torch")
    from transformers import get_constant_schedule_with_warmup, get_linear_schedule_with_warmup

    def lam(make):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        return make(opt).lr_lambdas[0]

    ctl = A.Controller(120, 25)
    hf_const = lam(lambda o: get_constant_schedule_with_warmup(o, 25))
    assert [ctl.factor(s) for s in range(400)] == [hf_const(s) for s in range(400)]
    ctl.observe(240, 1.0)
    ctl.observe(360, 1.0)  # trigger at epoch 3 (step 360)
    n = 7 * 120
    hf_lin = lam(lambda o: get_linear_schedule_with_warmup(o, 0, n))
    assert [ctl.factor(360 + k) for k in range(n + 5)] == [hf_lin(k) for k in range(n + 5)]
