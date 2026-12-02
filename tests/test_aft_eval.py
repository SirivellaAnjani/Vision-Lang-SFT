"""Tests for A26 test generation & scoring driver (vlsft.aft_eval) and push_results allow-list."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from vlsft import aft, runs, watchdog
from vlsft import aft_eval as AE
from vlsft.train import load_cfg, lr_tag

SPE = 4
SAVE = 2
CAP = 20
CAP_STEPS = CAP * SPE
UIDS = list(range(101, 113))
SEEDS = (1000, 2000, 3000, 4000, 5000)
F6 = "a" * 40


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def make_split() -> dict[int, tuple[str, int]]:
    return {u: ("V", (u - 101) // 2) for u in UIDS} | {u: ("R", 100 + u) for u in range(1, 9)}


def make_aft_run(
    root: Path,
    arm: str,
    seed: int,
    *,
    final_epoch: int = 10,
    pick_epoch: float = 2.0,
    lr: float = 2e-4,
    stamp: str = "000001",
    f5_curve_override: dict[int, float] | None = None,
    status: str = runs.DONE,
) -> Path:
    """Create a finished ablA26 (train, F5) pair with valid aft_summary.json and checkpoints."""
    final_step = final_epoch * SPE
    ckpts = list(range(SAVE, final_step + 1, SAVE))
    variant = f"aft-{lr_tag(lr)}"
    run_id = f"ablA26-train-{arm}-s{seed}-{variant}-20261202-{stamp}-abcdef"
    t = root / "runs" / run_id
    t.mkdir(parents=True)
    meta = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "phase": "ablA26",
        "variant": variant,
        "stage": "ablation",
        "pilot": False,
        "lr": lr,
        "merger_lr": 1e-5 if arm == "A1" else None,
        "sched": "constant",
        "n_train": 8,
        "steps_per_epoch": SPE,
        "save_steps": SAVE,
        "max_steps": CAP_STEPS,
    }
    _json(t / "train_meta.json", meta)
    _json(t / "train_summary.json", {"checkpoints": [f"checkpoint-{s}" for s in ckpts]})
    for s in ckpts:
        (t / "checkpoints" / f"checkpoint-{s}").mkdir(parents=True)

    # Build a loss curve consistent with trigger at e3 and stop at e10 (unless overridden)
    curve: dict[int, float] = {0: 2.5}
    for s in ckpts:
        ep = s / SPE
        if ep == pick_epoch:
            curve[s] = 0.90
        elif ep < pick_epoch:
            curve[s] = 1.20 - 0.1 * ep
        else:
            curve[s] = 0.95 + 0.02 * ep

    ctl = aft.Controller(SPE, 1, patience_epochs=7, cap_epochs=CAP)
    for s in (0, *ckpts):
        ctl.observe(s, curve[s])
        if ctl.stopped:
            break
    assert ctl.stopped is not None
    _json(t / aft.TRACE_JSON, ctl.summary(final_step))
    (t / aft.TRACE_JSONL).write_text('{"step": 0}\n', encoding="utf-8")

    with (t / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(1, final_step + 1):
            rec = {"step": i, "epoch": i / SPE, "loss": 1.0, "grad_norm": 0.5, "learning_rate": lr}
            fh.write(json.dumps({**rec, "target_tokens": 40}) + "\n")
    resolved = {
        "sched": {"warmup_steps": {"value": 1, "status": "decided"}},
        "optim": {"max_grad_norm": {"value": 1.0, "status": "decided"}},
    }
    (t / "config.resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    runs.set_status(t, status)

    f5_curve = f5_curve_override if f5_curve_override is not None else curve
    n = root / "runs" / f"ablA26-nll-{arm}-s{seed}-V-{variant}-20261202-1{stamp[1:]}-abcdef"
    n.mkdir()
    rows = []
    for s in (0, *ckpts):
        for u in UIDS:
            tok = 5 + u % 4
            rows.append([s, u, repr(tok * f5_curve[s]), tok])
    random.Random(seed).shuffle(rows)
    with (n / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        w.writerows(rows)
    _json(n / "run_meta.json", {"run_id": n.name, "parent_run": t.name})
    _json(n / "nll_summary.json", {"slice": "V"})
    runs.set_status(n, runs.DONE)
    return t


def make_main_t(root: Path, *, with_cache: bool = True) -> str:
    aid = "main-mgent-20261201-120000"
    adir = root / "analysis" / aid
    adir.mkdir(parents=True)
    scores = []
    if with_cache:
        sid = "main-score-A1-s1000-all-20261201-120100-abcdef"
        sdir = root / "runs" / sid
        sdir.mkdir(parents=True)
        (sdir / "pair_cache.jsonl").write_text("{}\n", encoding="utf-8")
        runs.set_status(sdir, runs.DONE)
        scores.append({"gen_run": "main-gen-x", "score_run": sid, "result": "done"})
    _json(adir / "main_gen_result.json", {"stage": "T", "f6_tag": F6, "scores": scores})
    runs.set_status(adir, runs.DONE)
    return aid


@pytest.fixture()
def cfgs() -> dict[str, Any]:
    return {arm: load_cfg(arm, "ablation", False) for arm in AE.ARMS}


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import vlsft.model as M

    (tmp_path / "runs").mkdir()
    (tmp_path / "analysis").mkdir()
    (tmp_path / "results" / "runs").mkdir(parents=True)
    (tmp_path / "results" / "analysis").mkdir(parents=True)
    split = make_split()
    monkeypatch.setattr(M, "frozen_split", lambda _cfg, _root: tmp_path)
    monkeypatch.setattr("vlsft.p7.groups_of", lambda _folder: split)
    for i, seed in enumerate(SEEDS):
        for j, arm in enumerate(AE.ARMS):
            make_aft_run(tmp_path, arm, seed, stamp=f"00{i}{j}01")
    return tmp_path


def test_pick_aft_models_and_f5_replay_match(tree: Path, cfgs: dict[str, Any]) -> None:
    models = AE.pick_aft_models(cfgs, tree)
    assert len(models) == 10
    for m in models:
        assert m["stop_reason"] == "cooldown_end"
        assert m["final_checkpoint"] == f"checkpoint-{10 * SPE}"
        assert m["pick_checkpoint"] == f"checkpoint-{2 * SPE}"
        assert m["pick_equals_final"] is False
        assert m["f5_replay"]["in_run_matches_f5"] is True
        assert m["f5_replay"]["f5_trigger_epochs"] == [3]


def test_replay_aft_on_f5_detects_trigger_mismatch() -> None:
    ctl = aft.Controller(SPE, 1, patience_epochs=7, cap_epochs=CAP)
    in_run = {0: 2.5} | {s: (0.9 if s == 8 else 1.0 + 0.01 * s) for s in range(2, 41, 2)}
    for s in sorted(in_run):
        ctl.observe(s, in_run[s])
        if ctl.stopped:
            break
    summ = ctl.summary(40)
    # F5 keeps improving at e3 (step 12), so F5 triggers at e4 and doesn't stop by step 40
    f5 = dict(in_run)
    f5[12] = 0.85
    rep = AE.replay_aft_on_f5(f5, summ)
    assert rep["in_run_matches_f5"] is False
    assert rep["f5_trigger_epochs"] == [4]
    assert rep["f5_stop_reason"] == "not_stopped_by_final_step"


def test_plan_passes_deduplicates_when_pick_equals_final_and_scores_final_first(
    tree: Path, cfgs: dict[str, Any]
) -> None:
    models = AE.pick_aft_models(cfgs, tree)
    # 5 seeds x 2 slices x 2 views x (2 A1 conds + 1 Bt cond) = 60 passes
    passes = AE.plan_aft_passes(models, ("final", "pick"))
    assert len(passes) == 60
    # Mark one A1 seed as pick == final -> drops 2 slices x 2 conds = 4 passes -> 56
    models[0]["pick_checkpoint"] = models[0]["final_checkpoint"]
    models[0]["pick_equals_final"] = True
    passes2 = AE.plan_aft_passes(models, ("final", "pick"))
    assert len(passes2) == 56

    # Lanes keep each seed on a single card
    by_gpu = AE.lanes(passes, ["0", "1"])
    seeds_gpu0 = {p.seed for p in by_gpu["0"]}
    seeds_gpu1 = {p.seed for p in by_gpu["1"]}
    assert seeds_gpu0.isdisjoint(seeds_gpu1)
    assert seeds_gpu0 | seeds_gpu1 == set(SEEDS)

    # ordered_to_score puts ALL final passes strictly before ALL pick passes
    gens = [
        {
            "arm": p.arm,
            "seed": p.seed,
            "slice": p.slice,
            "condition": p.condition,
            "view": p.view,
            "gen_run": f"ablA26-gen-{p.arm}-s{p.seed}-{p.slice}-{p.condition}-{p.view}",
            "result": "done",
        }
        for p in reversed(passes)
    ]
    ordered = AE.ordered_to_score(gens, set())
    assert len(ordered) == 60
    assert all(x.endswith("-final") for x in ordered[:30])
    assert all(x.endswith("-pick") for x in ordered[30:])


def test_main_t_context_and_f6_validation(tree: Path) -> None:
    mid = make_main_t(tree, with_cache=True)
    ctx = AE.load_main_t_context(tree, mid)
    assert ctx["f6_tag"] == F6
    assert len(ctx["cache_runs"]) == 1

    # Refuses without --f6-tag or --main-t-from
    with pytest.raises(SystemExit, match="F6"):
        AE.main(["--server-root", str(tree), "--no-score", "--no-push"])

    # Refuses conflicting --f6-tag
    with pytest.raises(SystemExit, match="!="):
        AE.main(
            ["--server-root", str(tree), "--main-t-from", mid, "--f6-tag", "b" * 40, "--check-only"]
        )

    # --check-only passes cleanly
    assert AE.main(["--server-root", str(tree), "--main-t-from", mid, "--check-only"]) == 0

    # Refuses when a main-* run folder says running (D-052)
    running_main = tree / "runs" / "main-train-A1-s1000-running"
    running_main.mkdir()
    runs.set_status(running_main, runs.RUNNING)
    with pytest.raises(SystemExit, match="D-052"):
        AE.main(["--server-root", str(tree), "--main-t-from", mid, "--check-only"])
    runs.set_status(running_main, runs.DONE)

    # Also refuses when analysis/main-* (main_gen) says running (M2 / D-052)
    running_mgen = tree / "analysis" / "main-mgent-20261202-010101"
    running_mgen.mkdir()
    runs.set_status(running_mgen, runs.RUNNING)
    with pytest.raises(SystemExit, match="D-052"):
        AE.main(["--server-root", str(tree), "--main-t-from", mid, "--check-only"])


def test_aft_eval_no_score_then_score_from_and_cache_chaining(
    tree: Path, cfgs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    mid = make_main_t(tree, with_cache=True)
    ctx = AE.load_main_t_context(tree, mid)
    score_calls: list[list[str]] = []
    counter = [0]

    def fake_run_step(cmd, *, env=None, log_file=None, label=None, **_kw):
        _ = (env, log_file, label)
        counter[0] += 1
        if "vlsft.generate" in cmd:
            gid = f"ablA26-gen-fake-{counter[0]:03d}"
            gdir = tree / "runs" / gid
            gdir.mkdir()
            _json(gdir / "gen_summary.json", {"n": 10, "cap_hits": 0, "empty": 0})
            runs.set_status(gdir, runs.DONE)
            return gdir, 1.0
        score_calls.append(list(cmd))
        sid = f"ablA26-score-fake-{counter[0]:03d}"
        sdir = tree / "runs" / sid
        sdir.mkdir()
        (sdir / "pair_cache.jsonl").write_text("{}\n", encoding="utf-8")
        runs.set_status(sdir, runs.DONE)
        return sdir, 2.0

    import itertools

    stamps = itertools.count()
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: f"20261201-0100{next(stamps):02d}")
    monkeypatch.setattr(AE, "run_step", fake_run_step)
    monkeypatch.setattr("vlsft.p2.prepare_scorers", lambda *_a, **_k: tree)
    monkeypatch.setattr("vlsft.p2.score_env", lambda *_a, **_k: {})
    monkeypatch.setattr(AE, "push_aft_all", lambda *_a, **_k: None)

    # Phase 1: --no-score (generates all 60 passes, scores 0)
    ns1 = argparse.Namespace(
        gpus=["0", "1"],
        views=["final", "pick"],
        main_t_from=mid,
        no_score=True,
        score_from=None,
        no_push=True,
        exclude=[],
    )
    rc1 = AE.aft_eval_job(
        cfgs, tree, ns1, f6_tag=F6, initial_caches=ctx["cache_runs"], lr_override={}
    )
    assert rc1 == 0
    eval1 = sorted((tree / "analysis").glob("ablA26-eval-*"))[-1]
    rec1 = json.loads((eval1 / "aft_eval_result.json").read_text("utf-8"))
    assert len(rec1["gens"]) == 60
    assert "scores" not in rec1
    assert runs.read_status(eval1) == runs.DONE

    # --score-from + --check-only validates prev record (m6)
    assert AE.main(["--server-root", str(tree), "--score-from", eval1.name, "--check-only"]) == 0
    # Conflicting --f6-tag with --score-from is refused (m6)
    with pytest.raises(SystemExit, match="!="):
        AE.main(
            [
                "--server-root",
                str(tree),
                "--score-from",
                eval1.name,
                "--f6-tag",
                "b" * 40,
                "--check-only",
            ]
        )

    # Phase 2: --score-from eval1 (scores all 60 passes, seeding from main-T cache and chaining)
    ns2 = argparse.Namespace(
        gpus=["0", "1"],
        views=["final", "pick"],
        main_t_from=None,
        no_score=False,
        score_from=eval1.name,
        no_push=True,
        exclude=[],
    )
    rc2 = AE.aft_eval_job(cfgs, tree, ns2, f6_tag=None, initial_caches=[], lr_override={})
    assert rc2 == 0
    assert len(score_calls) == 60
    # First score call already has the 1 main-T cache; last has 1 + 59 = 60 caches
    first_cf = score_calls[0][score_calls[0].index("--cache-from") + 1 :]
    last_cf = score_calls[-1][score_calls[-1].index("--cache-from") + 1 :]
    assert first_cf == ctx["cache_runs"]
    assert len(last_cf) == 60
    assert "--phase" in score_calls[0] and "ablA26" in score_calls[0]
    assert "--stage" in score_calls[0] and "ablation" in score_calls[0]
    # M1: --root must be forwarded to score/score.py
    root_idx = score_calls[0].index("--root")
    assert score_calls[0][root_idx + 1] == str(tree)


def test_score_from_refuses_incomplete_generation_record(tree: Path, cfgs: dict[str, Any]) -> None:
    models = AE.pick_aft_models(cfgs, tree)
    prev = tree / "analysis" / "ablA26-eval-20261130-000001"
    prev.mkdir()
    _json(
        prev / "aft_eval_result.json",
        {"views": ["final", "pick"], "models": models, "gens": [], "f6_tag": F6},
    )
    runs.set_status(prev, "failed: partial")
    ns = argparse.Namespace(
        gpus=["0"],
        views=["final", "pick"],
        main_t_from=None,
        no_score=False,
        score_from=prev.name,
        no_push=True,
        exclude=[],
    )
    rc = AE.aft_eval_job(cfgs, tree, ns, f6_tag=None, initial_caches=[], lr_override={})
    assert rc == 1
    out = sorted((tree / "analysis").glob("ablA26-eval-*"))[-1]
    assert "missing" in runs.read_status(out)


def test_lr_override_and_exclude_and_cap_stop_and_empty_score_all(
    tree: Path, cfgs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Add a second finished LR (1e-4) for all 5 A1 seeds (m1)
    extra_runs = []
    for i, seed in enumerate(SEEDS):
        extra_runs.append(make_aft_run(tree, "A1", seed, lr=1e-4, stamp=f"09{i}001").name)
    # Without override or exclude, discovery refuses ambiguity
    with pytest.raises(AE.AFTEvalError, match="need exactly one"):
        AE.pick_aft_models(cfgs, tree)
    # With explicit lr_override={"A1": 1e-4}, selects the 1e-4 runs cleanly (m1)
    models_1e4 = AE.pick_aft_models(cfgs, tree, lr_override={"A1": 1e-4})
    assert all(m["lr"] == 1e-4 for m in models_1e4 if m["arm"] == "A1")
    # With exclude=extra_runs, selects default 2e-4 runs cleanly (m1)
    models_2e4 = AE.pick_aft_models(cfgs, tree, exclude=extra_runs)
    assert all(m["lr"] == 2e-4 for m in models_2e4 if m["arm"] == "A1")

    # Cap stop reason replay (m8): monotonically decreasing loss hits cap at e20
    ctl = aft.Controller(SPE, 1, patience_epochs=7, cap_epochs=CAP)
    cap_curve = {0: 3.0} | {s: 2.5 - 0.01 * s for s in range(SAVE, CAP_STEPS + 1, SAVE)}
    for s in sorted(cap_curve):
        ctl.observe(s, cap_curve[s])
        if ctl.stopped:
            break
    assert ctl.stopped == "cap"
    rep = AE.replay_aft_on_f5(cap_curve, ctl.summary(CAP_STEPS))
    assert rep["in_run_matches_f5"] is True and rep["f5_stop_reason"] == "cap"

    # N1: score_all with empty gen_ids does not call prepare_scorers
    called = []
    monkeypatch.setattr("vlsft.p2.prepare_scorers", lambda *_a, **_k: called.append(1))
    assert AE.score_all([], tree, ["0"], tree, tree / "work", cache_from=[]) == []
    assert not called


def test_push_aft_all_passes_dlproject_root_and_custom_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    msgs: list[str] = []

    def fake_watch(cmd, *, cwd, env, log_file, **_kw):
        _ = cwd
        seen["cmd"] = cmd
        seen["dlroot"] = env.get("DLPROJECT_ROOT")
        seen["log_file"] = log_file
        Path(log_file).write_text("ok\n", encoding="utf-8")
        return 0, 0.1

    monkeypatch.setattr(watchdog, "run_watched", fake_watch)
    AE.push_aft_all(tmp_path, ["ablA26-eval-1"], prefix="aft-eval-push", say_=msgs.append)
    assert seen["dlroot"] == str(tmp_path)
    assert list((tmp_path / "scratch").glob("aft-eval-push-*.log"))
    assert not any("failed" in m for m in msgs)


def test_multi_hop_score_from_and_duplicate_owner_refusal(tree: Path) -> None:
    # Duplicate owner is refused by load_earlier when another folder already scored from prev (m8)
    prev = tree / "analysis" / "ablA26-eval-20261130-000002"
    prev.mkdir()
    _json(
        prev / "aft_eval_result.json",
        {"views": ["final"], "models": [], "f6_tag": F6, "gens": []},
    )
    runs.set_status(prev, runs.DONE)

    other = tree / "analysis" / "ablA26-eval-20261130-000003"
    other.mkdir()
    _json(
        other / "aft_eval_result.json",
        {
            "views": ["final"],
            "models": [],
            "f6_tag": F6,
            "score_from": prev.name,
            "gens": [],
            "scores": [{"gen_run": "g1", "score_run": "s1", "result": "done"}],
        },
    )
    runs.set_status(other, "failed: partial")
    with pytest.raises(AE.AFTEvalError, match="already scores from it"):
        AE.load_earlier(tree, prev.name, "ablA26-eval-20261130-000004")
    # Following the chain from `other` (multi-hop) succeeds
    got = AE.load_earlier(tree, other.name, "ablA26-eval-20261130-000004")
    assert got["score_from"] == prev.name


def test_stall_marks_announced_folder_failed(tmp_path: Path) -> None:
    folder = tmp_path / "runs" / "ablA26-gen-stalled"
    folder.mkdir(parents=True)
    runs.set_status(folder, runs.RUNNING)

    def stalling_watch(_cmd, *, env, **_kw):
        Path(env[runs.ANNOUNCE_ENV]).write_text(str(folder) + "\n", encoding="utf-8")
        raise watchdog.StallError("no CPU")

    AE.STOPPED.clear()
    with pytest.raises(watchdog.StallError):
        AE.run_step(
            ["fake"], env={}, log_file=tmp_path / "x.log", label="stall", watched=stalling_watch
        )
    assert runs.read_status(folder).startswith("failed: stalled")
    assert folder.name in AE.STOPPED


def test_push_results_allows_every_aft_artifact() -> None:
    script = (AE.REPO / "scripts" / "push_results.sh").read_text(encoding="utf-8")
    m = re.search(r"^ALLOW_EXACT=\((.*?)^\)$", script, re.DOTALL | re.MULTILINE)
    assert m is not None
    exact = set(re.sub(r"#.*", "", m.group(1)).split())
    for name in (
        "aft_trace.jsonl",
        "aft_summary.json",
        "aft_eval_result.json",
        "aft_analysis_result.json",
        "aft_analysis_report.md",
    ):
        assert name in exact, f"{name} missing from scripts/push_results.sh ALLOW_EXACT"
    assert "'*_summary.txt'" in script
