"""A26 adaptive fine-tuning (track a26-adaptive-ft): the controller, the job's set-up and the queue.

Light tests (no torch). The tiny-model training tests are in ``test_aft_train.py`` (CI/server).
Expected values are written out by hand from the rule in ``vlsft.aft``'s docstring (Stollenwerk
2022 p. 3; nerblackbox v0.0.12: trigger at Lightning wait_count 1, stop at 1 + 7).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from vlsft import aft as A

SPE = 4  # steps per epoch in these tests


def cool(step: int, start: int, n: int) -> float:
    return max(0.0, (n - (step - start)) / n)


def feed(ctl: A.Controller, by_epoch: dict[int, float]) -> list[str]:
    """Every eval a run makes (step 0, then each half epoch), whole-epoch values from by_epoch."""
    kinds = [ctl.observe(0, 9.9)]
    for e in sorted(by_epoch):
        kinds.append(ctl.observe(e * SPE - SPE // 2, 5.0))  # half-epoch values never count
        kinds.append(ctl.observe(e * SPE, by_epoch[e]))
        if ctl.stopped:
            break
    return [k for k in kinds if k not in ("start", "half")]


def test_warmup_then_constant_matches_the_hf_constant_with_warmup_rule() -> None:
    ctl = A.Controller(SPE * 25, 25)
    assert [ctl.factor(s) for s in range(0, 30)] == [s / 25 for s in range(25)] + [1.0] * 5


def test_first_non_best_epoch_triggers_and_the_cool_down_is_linear_to_zero() -> None:
    ctl = A.Controller(SPE, 1, patience_epochs=7, cap_epochs=20)
    kinds = feed(ctl, {1: 1.0, 2: 0.9, 3: 0.95, **dict.fromkeys(range(4, 11), 1.0)})
    assert kinds == ["best", "best", "trigger"] + ["cooldown"] * 6 + ["stop"]
    assert ctl.trigger_epochs == [3] and ctl.cool_start == 12 and ctl.stopped == "cooldown_end"
    n = 7 * SPE
    assert [ctl.factor(s) for s in range(12, 12 + n + 1)] == [cool(s, 12, n) for s in range(12, 41)]
    assert ctl.factor(12) == 1.0 and ctl.factor(40) == 0.0  # peak at the trigger, 0 at the stop
    assert ctl.events[-1].step == 40  # 7 epochs after the trigger epoch


def test_a_tie_is_not_a_new_best() -> None:
    ctl = A.Controller(SPE, 1)
    assert feed(ctl, {1: 1.0, 2: 1.0}) == ["best", "trigger"]


def lr_factors(ctl: A.Controller, by_epoch: dict[int, float], end: int) -> list[float]:
    """What the optimizer sees: the scheduler steps to ``s``, the eval at ``s`` runs (and may change
    the state), then update ``s + 1`` uses ``factor(s)``. Returns factor(s) for s = 0..end."""
    out = []
    for s in range(end + 1):
        if s == 0 or s % (SPE // 2) == 0:
            if not ctl.stopped:
                ctl.observe(s, by_epoch.get(s // SPE, 5.0) if s % SPE == 0 and s else 5.0)
        out.append(ctl.factor(s))
    return out


def test_new_best_in_the_cool_down_resumes_at_peak_and_the_next_miss_starts_a_fresh_cool_down():
    ctl = A.Controller(SPE, 1, patience_epochs=3, cap_epochs=20)
    lam = lr_factors(ctl, {1: 1.0, 2: 1.1, 3: 1.05, 4: 0.9, 5: 0.95, 6: 0.95, 7: 0.95, 8: 0.95}, 32)
    kinds = [e.kind for e in ctl.events if e.kind not in ("start", "half")]
    assert kinds == [
        "best",
        "trigger",
        "cooldown",
        "resume",
        "trigger",
        "cooldown",
        "cooldown",
        "stop",
    ]
    assert ctl.trigger_epochs == [2, 5] and ctl.resume_epochs == [4]
    want = [0.0] + [1.0] * 7  # warm-up 1, then constant
    want += [cool(s, 8, 12) for s in range(8, 16)]  # cool-down from epoch 2's end
    want += [1.0] * 4  # resumed at epoch 4's end (step 16), at peak
    want += [cool(s, 20, 12) for s in range(20, 33)]  # fresh cool-down from epoch 5, to 0
    assert lam == pytest.approx(want, abs=0, rel=1e-12)
    assert ctl.events[-1].step == 32 and lam[-1] == 0.0


def test_a_new_best_at_the_last_cool_down_eval_resumes_instead_of_stopping() -> None:
    ctl = A.Controller(SPE, 1, patience_epochs=2, cap_epochs=20)
    assert feed(ctl, {1: 1.0, 2: 1.2, 3: 1.1, 4: 0.5}) == ["best", "trigger", "cooldown", "resume"]
    assert ctl.stopped is None and ctl.factor(16) == 1.0


def test_the_cap_stops_a_run_that_keeps_improving_and_one_mid_cool_down() -> None:
    ctl = A.Controller(SPE, 1, patience_epochs=7, cap_epochs=5)
    feed(ctl, {e: 1.0 - e / 10 for e in range(1, 6)})
    assert ctl.stopped == "cap" and ctl.events[-1].step == 20 and ctl.factor(20) == 1.0
    ctl = A.Controller(SPE, 1, patience_epochs=7, cap_epochs=5)
    feed(ctl, {1: 1.0, 2: 0.9, 3: 0.95, 4: 0.96, 5: 0.97})
    assert ctl.stopped == "cap" and ctl.factor(20) == cool(20, 12, 28) > 0
    s = ctl.summary(20)
    assert s["stop_reason"] == "cap" and s["final_checkpoint"] == "checkpoint-20"
    assert s["final_lr_factor"] == pytest.approx(cool(20, 12, 28))


def test_non_finite_val_loss_and_evals_after_the_stop_are_errors() -> None:
    ctl = A.Controller(SPE, 1)
    with pytest.raises(A.AFTError, match="non-finite"):
        ctl.observe(SPE, math.nan)
    ctl = A.Controller(SPE, 1, cap_epochs=1)
    ctl.observe(SPE, 1.0)
    with pytest.raises(A.AFTError, match="after the stop"):
        ctl.observe(SPE + 2, 1.0)


def test_warmup_must_end_inside_the_first_epoch() -> None:
    with pytest.raises(A.AFTError, match="warm-up"):
        A.Controller(20, 25)


def test_summary_readouts() -> None:
    ctl = A.Controller(SPE, 1, patience_epochs=2, cap_epochs=20)
    ctl.observe(0, 3.0)
    ctl.observe(2, 0.7)  # a half-epoch value can be the lowest checkpoint (secondary readout)
    ctl.observe(4, 0.9)
    ctl.observe(6, 0.9)
    ctl.observe(8, 0.95)
    ctl.observe(12, 0.95)
    with pytest.raises(A.AFTError, match="no stop decision"):
        ctl.summary(12)
    ctl.observe(16, 0.96)
    s = ctl.summary(16)
    assert s["stop_reason"] == "cooldown_end" and s["trigger_epochs"] == [2]
    assert s["final_epoch"] == 4.0 and s["final_lr_factor"] == 0.0
    assert s["lowest_val_checkpoint_in_run"] == "checkpoint-2"
    assert s["best_epoch_step"] == 4 and list(s["val_by_epoch"]) == ["4", "8", "12", "16"]
    json.dumps(s)


def test_decided_constants() -> None:
    assert (A.PATIENCE_EPOCHS, A.CAP_EPOCHS, A.MIN_DELTA, A.PHASE) == (7, 20, 0.0, "ablA26")


# ----- the job's set-up (no GPU, no torch: train_job and the hooks are faked) -----


def _fake(monkeypatch, tmp_path: Path) -> dict:
    from vlsft import frozen
    from vlsft import model as M
    from vlsft import train as T

    got: dict = {}
    monkeypatch.setenv(A.WATCHED_ENV, "1")
    monkeypatch.setattr(T, "require_one_gpu", lambda: None)
    monkeypatch.setattr(frozen, "verify_model", lambda *_a, **_k: None)
    monkeypatch.setattr(frozen, "sha256_file", lambda *_a, **_k: "0" * 64)
    monkeypatch.setattr(M, "sha_file_of", lambda d: Path(str(d) + ".sha256"))
    cases = {"R": list(range(1911)), "V": list(range(320))}  # split-v1 sizes (D-196)
    monkeypatch.setattr(M, "load_cases", lambda _cfg, _root, _s: (cases, {}))
    monkeypatch.setattr(A, "trainer_hooks", lambda ctl: (("mixin", ctl), "callback"))

    def fake_job(cfg, _root, arm, seed, **kw):
        got.update(cfg=cfg, arm=arm, seed=seed, **kw)
        return tmp_path, {}, None

    monkeypatch.setattr(T, "train_job", fake_job)
    return got


@pytest.mark.parametrize("arm", ["A1", "Bt"])
def test_train_launches_the_main_recipe_with_only_the_two_a26_overrides(monkeypatch, tmp_path, arm):
    from vlsft.train import load_cfg

    got = _fake(monkeypatch, tmp_path)
    A.main(["train", "--arm", arm, "--seed", "1000", "--server-root", str(tmp_path)])
    cfg, main = got["cfg"], load_cfg(arm, "main", False)
    assert (cfg.pilot, cfg.peek("run.stage"), got["phase"]) == (False, "ablation", "ablA26")

    def val(c, k):
        return getattr(c.entries[k], "value", c.entries[k])

    assert set(cfg.entries) == set(main.entries)
    changed = {k for k in main.entries if k != "run.stage" and val(cfg, k) != val(main, k)}
    assert changed == {"sched.type", "train.epochs"}  # everything else is the main recipe
    assert cfg.peek("sched.type") == "constant" and cfg.peek("train.epochs") == 20
    assert "D-229" in cfg.leaf("sched.type").note and cfg.leaf("train.epochs").is_final
    assert got["variant"] == "aft-lr2e-4" and got["run_kind"] == A.RUN_KIND
    plan = got["plan"]
    assert plan == {"steps_per_epoch": 120, "save_steps": 60, "max_steps": 2400}
    (_m, ctl), cb = got["trainer_mixin"], got["extra_callbacks"]
    assert cb == ["callback"] and (ctl.steps_per_epoch, ctl.warmup_steps) == (120, 25)
    assert ctl.max_steps == plan["max_steps"]


def test_train_refuses_a_seed_outside_seeds_main(monkeypatch, tmp_path) -> None:
    _fake(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match=r"seeds\.main"):
        A.main(["train", "--arm", "Bt", "--seed", "9000", "--server-root", str(tmp_path)])


def test_train_alone_refuses_outside_the_queue(monkeypatch, tmp_path) -> None:
    _fake(monkeypatch, tmp_path)
    monkeypatch.delenv(A.WATCHED_ENV)
    with pytest.raises(SystemExit, match="through its queue"):
        A.main(["train", "--arm", "Bt", "--seed", "1000", "--server-root", str(tmp_path)])


def test_lr_override_is_recorded_and_named() -> None:
    cfg = A.a26_config("A1", 1e-4)
    assert cfg.peek("optim.lr") == 1e-4 and "A23" in cfg.leaf("optim.lr").note
    assert A.variant_for(1e-4) == "aft-lr1e-4"


def test_run_ids_fit_at_their_longest() -> None:
    from vlsft import runs

    for stage, variant in (
        ("train", A.variant_for(1.5e-4)),
        ("nll", "V-" + A.variant_for(1.5e-4)),
        ("nll", "V-noimg-" + A.variant_for(1.5e-4)),
        ("gen", "noimg-c2400"),  # vlsft.generate: <condition>-c<step>
    ):
        rid = runs.build_run_id(
            phase=A.PHASE, stage=stage, arm="A1", seed=5000, variant=variant, cfg6="abcdef"
        )
        assert len(rid) <= 64, rid
    runs.check_phase_matches_stage(A.PHASE, "ablation")


# ----- the queue -----


def test_parse_items() -> None:
    assert A.parse_item("A1:1000") == A.Item("A1", 1000)
    assert A.parse_item("A1:2000:lr=1e-4") == A.Item("A1", 2000, 1e-4)
    for bad in (
        "A1:1000:merger=1e-4",
        "X:1",
        "Bt",
        "A1:1000:lr=",
        "A1:1:lr=e",
        "A1:1:lr=1e",
        "A1:1:lr=0",
        "A1:1:lr=-1",
        "A1:1:lr=1e400",
        "A1:1:lr=1",
    ):
        with pytest.raises(SystemExit):
            A.parse_item(bad)


def _root(tmp_path: Path) -> Path:
    (tmp_path / "runs").mkdir()
    return tmp_path


def test_queue_trains_then_f5_and_goes_on_after_a_failure(tmp_path) -> None:
    root = _root(tmp_path)
    calls: list[list[str]] = []

    def job(cmd, _what, _log):
        calls.append(cmd)
        if "train" in cmd and "1000" in cmd and "A1" in cmd:
            return None  # A1 s1000's training fails
        if "vlsft.aft" in cmd:
            run = root / "runs" / f"ablA26-train-{cmd[cmd.index('--arm') + 1]}"
            run.mkdir()
            (run / A.TRACE_JSON).write_text(
                json.dumps(
                    {
                        "stop_reason": "cooldown_end",
                        "final_epoch": 10.0,
                        "trigger_epochs": [3],
                        "n_resumptions": 0,
                    }
                )
            )
            return run
        return root / "runs" / "nll"

    items = [A.Item("A1", 1000), A.Item("Bt", 1000)]
    done = A.run_queue(items, root=root, log_file=tmp_path / "w.log", job=job, min_free_gb=0)
    assert [d["result"] for d in done] == ["train failed", "ok"]
    assert done[1]["aft"]["stop_reason"] == "cooldown_end"
    assert calls[0][2:] == ["vlsft.aft", "train", "--arm", "A1", "--seed", "1000"]
    assert A.train_cmd(A.Item("A1", 3000, 1e-4), True, root)[2:] == [
        "vlsft.aft",
        "train",
        "--arm",
        "A1",
        "--seed",
        "3000",
        "--lr",
        "0.0001",
        "--server-root",
        str(root),
        "--no-wandb",
    ]
    assert calls[2][2:5] == ["vlsft.nll", "--train-run", str(root / "runs" / "ablA26-train-Bt")]
    assert calls[2][5:] == ["--slice", "V"]


def test_queue_stops_before_an_item_when_the_disk_is_short(tmp_path) -> None:
    root = _root(tmp_path)
    done = A.run_queue(
        [A.Item("Bt", 1000)],
        root=root,
        log_file=tmp_path / "w.log",
        job=lambda *_a: pytest.fail("must not start"),
        min_free_gb=1e12,
    )
    assert done[0]["result"].startswith("not started")


def test_queue_refuses_while_a_main_run_job_is_running(tmp_path) -> None:
    root = _root(tmp_path)
    for name, status in (
        ("main-train-A1-s1000-x", "running\n"),
        ("main-nll-Bt-s1000-y", "done\n"),
        ("main-gen-A1-s1000-img-c600-w", "running\n"),  # main eval may share the GPUs
        ("pilot-train-Bt-s9000-z", "running\n"),
    ):
        (root / "runs" / name).mkdir()
        (root / "runs" / name / "STATUS").write_text(status)
    assert A.running_main_jobs(root / "runs") == ["main-train-A1-s1000-x"]
    with pytest.raises(SystemExit, match="main-run training still running"):
        A.check_queue([A.Item("Bt", 1000)], root, 0)
    (root / "runs" / "main-train-A1-s1000-x" / "STATUS").write_text("done\n")
    A.check_queue([A.Item("Bt", 1000)], root, 0)


def test_check_only_reports_both_arms(tmp_path, capsys) -> None:
    root = _root(tmp_path)
    assert A.main(["queue", "--check-only", "--server-root", str(root), "--min-free-gb", "0"]) == 0
    out = capsys.readouterr().out
    assert "A26 config OK for A1: stage ablation, optim.lr 0.0002, merger.lr 1e-05" in out
    assert "cap 20 epochs" in out and "A26 config OK for Bt" in out


def test_check_refuses_a_non_main_seed(tmp_path) -> None:
    with pytest.raises(SystemExit, match=r"seeds\.main"):
        A.check_queue([A.Item("A1", 9000)], _root(tmp_path), 0)


def test_queue_sets_the_gate_its_training_children_need(monkeypatch, tmp_path) -> None:
    root = _root(tmp_path)
    monkeypatch.delenv(A.WATCHED_ENV, raising=False)
    seen: dict = {}

    def fake_run_queue(items, **_kw):
        import os

        seen["gate"] = os.environ.get(A.WATCHED_ENV)
        return [{"item": i.label, "result": "ok"} for i in items]

    monkeypatch.setattr(A, "run_queue", fake_run_queue)
    from vlsft import runs

    monkeypatch.setattr(runs, "pin_code", lambda: "0" * 40)
    args = ["queue", "Bt:1000", "--server-root", str(root), "--min-free-gb", "0"]
    assert A.main([*args, "--log-file", str(tmp_path / "w.log")]) == 0
    assert seen["gate"] == "1"


def test_a_live_main_queue_between_items_blocks_the_launch(tmp_path) -> None:
    """Post-merge check M1: during a main item's F5 no main-train folder is running, but the
    main queue (which will start the next training) is alive."""
    root, proc = _root(tmp_path), tmp_path / "proc"
    for pid, args in (
        ("11", [b"python", b"-m", b"vlsft.nll", b"--train-run", b"x"]),
        ("12", [b"bash"]),
        ("13", [b"python", b"-m", b"vlsft.aft", b"queue", b"--check-only"]),
    ):
        (proc / pid).mkdir(parents=True)
        (proc / pid / "cmdline").write_bytes(b"\0".join(args) + b"\0")
    assert A.main_training_processes(proc) == []
    A.check_queue([A.Item("Bt", 1000)], root, 0, proc)  # main eval / F5 alone may run
    (proc / "14").mkdir()
    (proc / "14" / "cmdline").write_bytes(b"python\0-m\0vlsft.main_queue\0A1:5000\0")
    with pytest.raises(SystemExit, match="main-run training still running"):
        A.check_queue([A.Item("Bt", 1000)], root, 0, proc)
    (proc / "14" / "cmdline").write_bytes(b"python\0-m\0vlsft.train\0--phase\0main\0")
    assert len(A.main_training_processes(proc)) == 1
    (proc / "14" / "cmdline").write_bytes(b"python\0-m\0vlsft.train\0--phase\0pilot\0")
    assert A.main_training_processes(proc) == []


def test_push_allow_list_carries_the_a26_readouts() -> None:
    text = (Path(__file__).parents[1] / "scripts" / "push_results.sh").read_text("utf-8")
    allow = text[text.index("ALLOW_EXACT=(") : text.index("ALLOW_GLOBS=")]
    assert A.TRACE_JSON in allow.split() and A.TRACE_JSONL in allow.split()
