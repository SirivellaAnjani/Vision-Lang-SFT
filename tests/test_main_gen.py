"""Main-run generation and scoring driver (track main-gen-score; D-031, D-055, D-073, D-231, D-238).

Light tests on synthetic run folders and fake steps (no torch, no GPU). The ``train_env`` test
runs a tiny generation at stage ``main`` on the CPU (CI and server only).
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from vlsft import main_gen as MG
from vlsft import runs, watchdog
from vlsft.train import load_cfg, lr_tag

SPE = 4  # steps per epoch
SAVE = 2
MAX = 8  # 2 epochs, 4 half-epoch checkpoints (the main run has 10; the rule is the same)
CKPTS = (2, 4, 6, 8)
UIDS = list(range(101, 113))
SEEDS = (1000, 2000, 3000, 4000, 5000)


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def make_split() -> dict[int, tuple[str, int]]:
    return {u: ("V", (u - 101) // 2) for u in UIDS} | {u: ("R", 100 + u) for u in range(1, 9)}


def make_run(
    root: Path,
    arm: str,
    seed: int,
    curve: dict[int, float],
    *,
    lr: float = 2e-4,
    stamp: str = "000001",
    run_kind: str | None = None,
    merger_lr: float | None = None,
    status: str = runs.DONE,
    ckpt_dirs: tuple[int, ...] = CKPTS,
    sched: str = "cosine",
) -> Path:
    """A finished phase-main training run plus its F5 job (per-case NLL = tokens x curve)."""
    variant = lr_tag(lr) + ("-mlr1e-4" if run_kind else "")
    run_id = f"main-train-{arm}-s{seed}-{variant}-20261201-{stamp}-abcdef"
    t = root / "runs" / run_id
    t.mkdir(parents=True)
    meta = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "phase": "main",
        "variant": variant,
        "stage": "main",
        "pilot": False,
        "lr": lr,
        "merger_lr": merger_lr,
        "sched": sched,
        "n_train": 8,
        "steps_per_epoch": SPE,
        "save_steps": SAVE,
        "max_steps": MAX,
    }
    if run_kind:
        meta["run_kind"] = run_kind
    _json(t / "train_meta.json", meta)
    _json(t / "train_summary.json", {"checkpoints": [f"checkpoint-{s}" for s in CKPTS]})
    for s in ckpt_dirs:
        (t / "checkpoints" / f"checkpoint-{s}").mkdir(parents=True)
    with (t / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(1, MAX + 1):
            rec = {"step": i, "epoch": i / SPE, "loss": 2.0 - 0.1 * i, "grad_norm": 0.5}
            fh.write(json.dumps({**rec, "learning_rate": lr, "target_tokens": 40}) + "\n")
    resolved = {
        "sched": {"warmup_steps": {"value": 0, "status": "decided"}},
        "optim": {"max_grad_norm": {"value": 1.0, "status": "decided"}},
    }
    (t / "config.resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    runs.set_status(t, status)
    n = root / "runs" / f"main-nll-{arm}-s{seed}-V-{variant}-20261201-1{stamp[1:]}-abcdef"
    n.mkdir()
    rows = []
    for s in (0, *CKPTS):
        for u in UIDS:
            tok = 5 + u % 4
            rows.append([s, u, repr(tok * curve[s]), tok])
    random.Random(seed).shuffle(rows)
    with (n / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        w.writerows(rows)
    _json(n / "run_meta.json", {"run_id": n.name, "parent_run": t.name})
    _json(n / "nll_summary.json", {"slice": "V"})
    runs.set_status(n, runs.DONE)
    return t


def curve_best_at(step: int) -> dict[int, float]:
    return {0: 2.0} | {s: (1.0 if s == step else 1.5 + 0.01 * s) for s in CKPTS}


@pytest.fixture()
def cfgs() -> dict[str, Any]:
    return {arm: load_cfg(arm, "main", False) for arm in MG.ARMS}


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import vlsft.model as M
    import vlsft.p7 as P7

    (tmp_path / "analysis").mkdir(parents=True)
    monkeypatch.setattr(M, "frozen_split", lambda _cfg, root: root / "split")
    monkeypatch.setattr(P7, "groups_of", lambda _folder: make_split())
    for i, seed in enumerate(SEEDS):
        make_run(tmp_path, "A1", seed, curve_best_at(CKPTS[i % 4]), stamp=f"00010{i}")
        make_run(tmp_path, "Bt", seed, curve_best_at(8), stamp=f"00020{i}")
    return tmp_path


def _gen_sink(fn):
    """Wrap a fake generate_all: its rows go into the driver's list, as the real one does."""

    def g(passes, root, gpus, logs, sink):
        sink.extend(fn(passes, root, gpus, logs))
        return sink

    return g


def _score_sink(fn):
    def g(ids, root, gpus, logs, work, sink, cache_from=(), *, parallel_cards=False):
        _ = (cache_from, parallel_cards)
        sink.extend(fn(ids, root, gpus, logs, work))
        return sink

    return g


# ----- 1. models and checkpoints -----


def test_pick_is_the_lowest_v_loss_and_skips_the_d055_run(tree: Path, cfgs) -> None:
    # D-055's merger-1e-4 run: same arm, seed and LoRA LR, its best loss far lower: never picked
    make_run(
        tree,
        "A1",
        1000,
        {0: 2.0} | dict.fromkeys(CKPTS, 0.1),
        stamp="000999",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
    )
    models = MG.pick_models(cfgs, tree)
    assert [(m["arm"], m["seed"]) for m in models] == [("A1", s) for s in SEEDS] + [
        ("Bt", s) for s in SEEDS
    ]
    a1 = {m["seed"]: m for m in models if m["arm"] == "A1"}
    assert [a1[s]["checkpoint"] for s in SEEDS] == [
        "checkpoint-2",
        "checkpoint-4",
        "checkpoint-6",
        "checkpoint-8",
        "checkpoint-2",
    ]
    assert "mlr1e-4" not in a1[1000]["train_run"]
    assert a1[1000]["excluded_sensitivity_runs"] == [
        "main-train-A1-s1000-lr2e-4-mlr1e-4-20261201-000999-abcdef"
    ]
    assert all(m["final_checkpoint"] == "checkpoint-8" for m in models)
    assert a1[2000]["best_epoch"] == 1.0


def test_pick_tie_goes_to_the_earlier_checkpoint(tree: Path, cfgs) -> None:
    old = tree / "old"
    old.mkdir()
    for d in list((tree / "runs").glob("main-*-A1-s1000-*")):
        d.rename(old / d.name)
    make_run(tree, "A1", 1000, {0: 2.0, 2: 1.4, 4: 1.2, 6: 1.2, 8: 1.3}, stamp="000777")
    a1 = [m for m in MG.pick_models(cfgs, tree) if (m["arm"], m["seed"]) == ("A1", 1000)]
    assert a1[0]["checkpoint"] == "checkpoint-4"


def test_pick_refuses_a_missing_checkpoint_folder_or_a_second_run(tree: Path, cfgs) -> None:
    t = next((tree / "runs").glob("main-train-Bt-s3000-*"))
    (t / "checkpoints" / "checkpoint-8").rmdir()
    with pytest.raises(MG.MainGenError, match="checkpoint folders missing"):
        MG.pick_models(cfgs, tree)
    (t / "checkpoints" / "checkpoint-8").mkdir()
    make_run(tree, "Bt", 3000, curve_best_at(8), stamp="000555")  # a second headline run
    with pytest.raises(Exception, match=r"finished training runs|need exactly one"):
        MG.pick_models(cfgs, tree)


def test_pick_refuses_a_running_training_run(tree: Path, cfgs) -> None:
    t = next((tree / "runs").glob("main-train-A1-s4000-*"))
    runs.set_status(t, runs.RUNNING)
    with pytest.raises(Exception, match="still running"):
        MG.pick_models(cfgs, tree)


def test_pick_refuses_a_run_at_another_lr(tree: Path, cfgs) -> None:
    for d in list((tree / "runs").glob("main-*-Bt-s5000-*")):
        (tree / "old2").mkdir(exist_ok=True)
        d.rename(tree / "old2" / d.name)
    make_run(tree, "Bt", 5000, curve_best_at(8), lr=1e-4, stamp="000444")
    with pytest.raises(MG.MainGenError, match="need exactly one"):
        MG.pick_models(cfgs, tree)


# ----- 2-3. passes and cards -----


def _models(pick: str = "checkpoint-4") -> list[dict[str, Any]]:
    out = []
    for arm in MG.ARMS:
        for s in SEEDS:
            ck = "checkpoint-8" if (arm, s) == ("Bt", 2000) else pick
            out.append(
                {
                    "arm": arm,
                    "seed": s,
                    "train_run": f"main-train-{arm}-s{s}-x",
                    "checkpoint": ck,
                    "final_checkpoint": "checkpoint-8",
                }
            )
    return out


def test_v_stage_is_d231_both_a1_conditions_the_d073_rerun_and_bt_for_d093() -> None:
    ps = MG.plan_passes(_models(), "V")
    assert len(ps) == 20  # 5 seeds x (A1 real, no image, real rerun; Bt in its own condition)
    assert {p.slice for p in ps} == {"V"} and {p.view for p in ps} == {"pick"}
    for s in SEEDS:
        mine = [(p.arm, p.condition, p.repeat) for p in ps if p.seed == s]
        assert mine == [
            ("A1", "real", None),
            ("A1", "no_image", None),
            ("A1", "real", 2),
            ("Bt", "no_image", None),
        ]


def test_t_stage_adds_e5_medoid_donor_and_d055_only_at_pick() -> None:
    models = _models()
    d055 = {
        "arm": "A1",
        "seed": 1000,
        "train_run": "main-train-A1-s1000-lr2e-4-mlr1e-4-x",
        "nll_run": "main-nll-A1-s1000-V-lr2e-4-mlr1e-4-x",
        "checkpoint": "checkpoint-6",
        "final_checkpoint": "checkpoint-8",
        "best_epoch": 1.5,
        "is_d055": True,
        "merger_lr": 1e-4,
    }
    ps = MG.plan_passes(
        models, "T", medoid=True, donor_map="/srv/runs/main-prep-A1-s7001-dm", d055_model=d055
    )
    # Headline A1: 5*2*2*2 = 40 (real/no_image pick+e5) + 10 medoid (pick) + 20 donor (pick) = 70
    # D-055: 4 (T20/T10 x real/no_image pick); Bt: 4*2*2 + 1*2*1 = 18
    assert sum(p.arm == "A1" and not p.is_d055 for p in ps) == 70
    assert sum(p.is_d055 for p in ps) == 4
    assert sum(p.arm == "Bt" for p in ps) == 18
    assert {(p.condition, p.view) for p in ps if p.is_d055} == {
        ("real", "pick"),
        ("no_image", "pick"),
    }
    assert all(
        p.view == "pick" for p in ps if p.condition in ("medoid", "opposite_label", "same_label")
    )
    assert all(
        p.donor_map == "main-prep-A1-s7001-dm"
        for p in ps
        if p.condition in ("opposite_label", "same_label")
    )
    bt2000 = [p for p in ps if (p.arm, p.seed) == ("Bt", 2000)]
    assert {(p.slice, p.view, p.checkpoint) for p in bt2000} == {
        ("T20", "pick", "checkpoint-8"),
        ("T10", "pick", "checkpoint-8"),
    }
    assert {p.condition for p in ps if p.arm == "Bt"} == {"no_image"}
    assert all(p.repeat is None for p in ps)
    assert {p.slice for p in ps} == {"T20", "T10"}
    # Lightweight plan without donor/d055/medoid keeps the exact 40+18 baseline
    ps_base = MG.plan_passes(models, "T", medoid=False)
    assert sum(p.arm == "A1" for p in ps_base) == 40 and sum(p.arm == "Bt" for p in ps_base) == 18


def test_lanes_keep_each_seed_both_arms_on_one_card() -> None:
    """Re-check M-3: no card difference inside a seed's type (i)/(ii) pair; D-055 on GPU 1."""
    for stage in ("V", "T"):
        ps = MG.plan_passes(_models(), stage)
        ln = MG.lanes(ps, ["0", "1"])
        assert sorted(map(str, (p for v in ln.values() for p in v))) == sorted(map(str, ps))
        cards: dict[int, str] = {}
        for g, items in ln.items():
            for p in items:
                assert cards.setdefault(p.seed, g) == g  # one card per seed, both arms
        for items in ln.values():  # D-073: the rerun right after its original, same card
            for s in {p.seed for p in items}:
                reals = [
                    p.repeat for p in items if (p.arm, p.seed, p.condition) == ("A1", s, "real")
                ]
                assert reals in ([None, 2], [None, None, None, None])
    d055 = {
        "arm": "A1",
        "seed": 1000,
        "train_run": "main-train-A1-s1000-lr2e-4-mlr1e-4-x",
        "checkpoint": "checkpoint-6",
        "final_checkpoint": "checkpoint-8",
        "best_epoch": 1.5,
        "is_d055": True,
    }
    equal_models = [{**m, "checkpoint": "checkpoint-4"} for m in _models()]
    t_full = MG.plan_passes(equal_models, "T", medoid=True, donor_map="dm-1", d055_model=d055)
    t_lanes = MG.lanes(t_full, ["0", "1"])
    assert {p.seed for p in t_lanes["0"]} == {1000, 3000, 5000}
    assert not any(p.is_d055 for p in t_lanes["0"])
    assert sum(p.is_d055 for p in t_lanes["1"]) == 4  # lighter 2-seed card gets D-055 (D-281)
    v = MG.lanes(MG.plan_passes(_models(), "V"), ["0", "1"])
    assert {p.seed for p in v["0"]} == {1000, 3000, 5000} and len(v["0"]) == 12
    assert {p.seed for p in v["1"]} == {2000, 4000} and len(v["1"]) == 8
    ps = MG.plan_passes(_models(), "V")
    assert MG.lanes(ps, ["1"]) == {"1": ps}


def test_commands() -> None:
    root = Path("/srv")
    p = MG.Pass("A1", 1000, "main-train-A1-s1000-x", "checkpoint-4", "V", "real", 2, "pick")
    cmd = MG.gen_cmd(p, root)
    assert cmd[1:3] == ["-m", "vlsft.generate"]
    assert cmd[cmd.index("--train-run") + 1] == str(root / "runs" / "main-train-A1-s1000-x")
    assert cmd[-2:] == ["--repeat", "2"]
    q = MG.Pass("A1", 1000, "t", "checkpoint-4", "T20", "no_image", None, "e5")
    assert "--repeat" not in MG.gen_cmd(q, root)
    d = MG.Pass(
        "A1",
        1000,
        "t",
        "checkpoint-4",
        "T20",
        "opposite_label",
        None,
        "pick",
        donor_map="main-prep-A1-s7001-dm",
    )
    d_cmd = MG.gen_cmd(d, root)
    assert d_cmd[d_cmd.index("--donor-map") + 1] == str(root / "runs" / "main-prep-A1-s7001-dm")
    s = MG.score_cmd("g1", ["s0", "s1"], Path("o.txt"), "1")
    assert "--pilot" not in s and s[s.index("--stage") + 1] == "main"
    assert s.index("--out-file") < s.index("gen")  # score.py's top-level option
    assert s[s.index("--device") + 1] == "cuda:1"
    assert s[-3:] == ["--cache-from", "s0", "s1"]
    assert "--cache-from" not in MG.score_cmd("g1", [], Path("o.txt"), "0")


def test_d023_reads_only_the_ten_a1_v_primary_passes() -> None:
    gens, scores = [], []
    for i, p in enumerate(MG.plan_passes(_models(), "V")):
        g = {**MG.asdict(p), "gen_run": f"g{i}"}
        gens.append(g)
        scores.append({"gen_run": f"g{i}", "score_run": f"s{i}"})
    ids = MG.d023_ids(gens, scores)
    assert len(ids) == 10
    reruns = {f"s{i}" for i, g in enumerate(gens) if g["repeat"]}
    assert not reruns & set(ids)
    scores[0]["score_run"] = None
    with pytest.raises(MG.MainGenError, match="not every A1 V primary"):
        MG.d023_ids(gens, scores)


def test_cap_read_gates_only_each_arms_trained_condition_on_v() -> None:
    def g(run, arm, cond, hits, slice_="V"):
        return {
            "gen_run": run,
            "arm": arm,
            "condition": cond,
            "slice": slice_,
            "n": 320,
            "cap_hits": hits,
            "empty": 0,
        }

    gens = [
        g("a", "A1", "real", 4),  # 4/320 > 1%: gated
        g("b", "A1", "real", 3),  # 3/320 < 1%
        g("c", "A1", "no_image", 30),  # D-113: the other condition is reported, not gated
        g("d", "Bt", "no_image", 4),  # Bt's own condition: gated
        g("e", "A1", "real", 40, "T20"),  # a test pass never triggers (F6)
        {"gen_run": None, "result": "failed", "arm": "A1", "condition": "real", "slice": "V"},
    ]
    out = {c["gen_run"]: c for c in MG.cap_read(gens, 0.01)}
    assert sorted(out) == ["a", "b", "c", "d", "e"]
    assert [k for k, c in out.items() if c["inspect"]] == ["a", "d"]
    assert out["c"]["above_rate"] and not out["c"]["gated"]
    assert out["e"]["above_rate"] and not out["e"]["inspect"]


# ----- watched steps -----


def _job(tmp_path: Path, name: str, status: str = runs.RUNNING) -> Path:
    f = tmp_path / "runs" / name
    f.mkdir(parents=True)
    runs.set_status(f, status)
    return f


def _fake(rc: int, *, folder: Path | None, write_out: bool, exc: BaseException | None = None):
    def watched(cmd, *, env, **_kw):
        if folder is not None:
            with Path(env[runs.ANNOUNCE_ENV]).open("a", encoding="utf-8") as fh:
                fh.write(f"{folder}\n")
        if write_out and folder is not None:
            Path(cmd[cmd.index("--out-file") + 1]).write_text(str(folder) + "\n", "utf-8")
        if exc is not None:
            raise exc
        return rc, 1.5

    return watched


def test_step_success_returns_its_folder(tmp_path: Path) -> None:
    f = _job(tmp_path, "g1", runs.DONE)
    out, secs = MG.run_step(
        ["x"],
        env={},
        log_file=tmp_path / "l.log",
        label="t",
        watched=_fake(0, folder=f, write_out=True),
    )
    assert out == f and secs == 1.5 and runs.read_status(f) == runs.DONE


@pytest.mark.parametrize(
    ("rc", "exc", "raises"),
    [
        (3, None, None),
        (0, None, None),  # exit 0 but no --out-file: treated as failed
        (0, watchdog.StallError("stalled"), watchdog.StallError),
        (0, KeyboardInterrupt(), KeyboardInterrupt),
        (0, MG.Aborted("stop"), MG.Aborted),
    ],
)
def test_a_failed_stalled_or_stopped_step_never_leaves_running(tmp_path, rc, exc, raises) -> None:
    MG.STOPPED.clear()
    f = _job(tmp_path, "g1")
    done = _job(tmp_path, "g0", runs.DONE)
    w = _fake(rc, folder=f, write_out=False, exc=exc)

    def both(cmd, *, env, **kw):  # the step made two folders: one finished, one not
        with Path(env[runs.ANNOUNCE_ENV]).open("a", encoding="utf-8") as fh:
            fh.write(f"{done}\n")
        return w(cmd, env=env, **kw)

    if raises is None:
        out, _ = MG.run_step(["x"], env={}, log_file=tmp_path / "l.log", label="t", watched=both)
        assert out is None
    else:
        with pytest.raises(raises):
            MG.run_step(["x"], env={}, log_file=tmp_path / "l.log", label="t", watched=both)
    assert runs.read_status(f).startswith("failed: ")
    assert runs.read_status(done) == runs.DONE
    assert MG.STOPPED == ["g1"]


def test_announce_file_collects_every_folder_a_job_makes(tmp_path, monkeypatch) -> None:
    ann = tmp_path / "ann.txt"
    monkeypatch.setenv(runs.ANNOUNCE_ENV, str(ann))
    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    (tmp_path / "runs").mkdir()
    a = runs.create_job_folder(tmp_path / "runs", "main-gen-A1-s1-a")
    b = runs.create_job_folder(tmp_path / "runs", "main-gen-A1-s1-b")
    assert ann.read_text("utf-8").splitlines() == [str(a), str(b)]
    monkeypatch.delenv(runs.ANNOUNCE_ENV)
    runs.create_job_folder(tmp_path / "runs", "main-gen-A1-s1-c")
    assert len(ann.read_text("utf-8").splitlines()) == 2


def test_abort_stops_a_real_watched_step_and_marks_its_folder(tmp_path: Path) -> None:
    """A stop in the driver reaches a running step through the watchdog's poll (real
    ``run_watched``, a real child process); its announced folder is marked failed."""
    if not Path("/proc").is_dir():
        pytest.skip("the watchdog's process probes need /proc (Linux)")
    MG.STOPPED.clear()
    f = _job(tmp_path, "g9")
    code = (
        "import os,sys,time; open(os.environ['VLSFT_JOB_ANNOUNCE'],'a').write(sys.argv[1]+'\\n');"
        "time.sleep(60)"
    )
    MG.ABORT.set()
    try:
        with pytest.raises(MG.Aborted):
            MG.run_step(
                [sys.executable, "-c", code, str(f)],
                env=dict(os.environ),
                log_file=tmp_path / "l.log",
                label="sleep",
                poll_s=0.2,
            )
    finally:
        MG.ABORT.clear()
    assert runs.read_status(f).startswith("failed: stopped: Aborted")


def test_lanes_run_in_parallel_and_a_lane_error_stops_the_other() -> None:
    import threading

    seen: list[tuple[str, int]] = []
    gate = threading.Event()

    def one(gpu: str, item: int) -> dict[str, Any]:
        seen.append((gpu, item))
        if gpu == "1":
            gate.set()
            raise watchdog.StallError("lane 1 stalled")
        gate.wait(5)
        return {"gpu": gpu, "item": item}

    try:
        with pytest.raises(watchdog.StallError):
            MG.run_lanes({"0": [1, 2, 3], "1": [9]}, one)
        assert MG.ABORT.is_set()
        assert ("1", 9) in seen
    finally:
        MG.ABORT.clear()
    res = MG.run_lanes({"0": [1, 2], "1": [3]}, lambda g, i: {"g": g, "i": i})
    assert sorted(r["i"] for r in res) == [1, 2, 3]


# ----- the job -----


def test_job_writes_report_sources_and_pushes_only_its_own_folders(
    tree: Path, cfgs, monkeypatch
) -> None:
    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    gens_seen: list[Any] = []

    def fake_generate(passes, root, *_a):
        gens_seen.extend(passes)
        out = []
        for i, p in enumerate(passes):
            g = _job(root, f"main-gen-{p.arm}-s{p.seed}-{i}", runs.DONE)
            _json(g / "gen_summary.json", {"n": 12, "cap_hits": 0, "empty": 0})
            out.append(
                {
                    **MG.asdict(p),
                    "gen_run": g.name,
                    "result": "done",
                    "n": 320,  # 1 hit in 320: under the 1% rate
                    "cap_hits": 1 if i == 0 else 0,
                    "empty": 0,
                }
            )
        return out

    def fake_score(gen_ids, *_a):
        return [{"gen_run": g, "score_run": f"sc-{g}", "result": "done"} for g in gen_ids]

    def fake_step(cmd, **_kw):
        assert cmd[2] == "vlsft.d023_read" and cmd[cmd.index("--mode") + 1] == "final"
        assert len(cmd[cmd.index("--score") + 1 :]) == 10
        return tree / "analysis" / "main-d023read-x", 1.0

    pushed: list[str] = []
    monkeypatch.setattr(MG, "generate_all", _gen_sink(fake_generate))
    monkeypatch.setattr(MG, "score_all", _score_sink(fake_score))
    monkeypatch.setattr(MG, "run_step", fake_step)
    monkeypatch.setattr(MG, "push_all", lambda _root, ids: pushed.extend(ids))
    a = MG.argparse.Namespace(
        stage="V",
        gpus=["0", "1"],
        f6_tag=None,
        no_score=False,
        score_from=None,
        no_push=False,
        v_from=None,
        cap_inspected=False,
    )
    assert MG.main_gen_job(cfgs, tree, a) == 0
    aid = pushed[-1]
    folder = tree / "analysis" / aid
    assert aid.startswith("main-mgenv-") and runs.read_status(folder) == runs.DONE
    rec = json.loads((folder / "main_gen_result.json").read_text("utf-8"))
    assert len(rec["gens"]) == 20 and len(rec["scores"]) == 15  # Bt's V passes: not scored
    unscored = {g["gen_run"] for g in rec["gens"]} - {s["gen_run"] for s in rec["scores"]}
    assert {g["arm"] for g in rec["gens"] if g["gen_run"] in unscored} == {"Bt"}
    assert rec["cap_read"][0]["cap_hits"] == 1
    assert not any(p.startswith("main-train") or p.startswith("main-nll") for p in pushed)
    assert "main-d023read-x" in pushed and len(pushed) == 20 + 15 + 1 + 1
    src = (folder / "SOURCES").read_text("utf-8").split()
    assert any(s.startswith("main-train-A1-s1000") for s in src)
    assert "D-093 cap-hit read" in (folder / "main_gen_summary.txt").read_text("utf-8")


def test_no_score_then_score_from(tree: Path, cfgs, monkeypatch) -> None:
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    monkeypatch.setattr(MG, "push_all", lambda *_a: None)

    def fake_generate(passes, *_a):
        return [
            {
                **MG.asdict(p),
                "gen_run": f"g{i}",
                "result": "done",
                "n": 12,
                "cap_hits": 0,
                "empty": 0,
            }
            for i, p in enumerate(passes)
        ]

    scored: list[str] = []

    def fake_score(gen_ids, *_a):
        scored.extend(gen_ids)
        return [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in gen_ids]

    monkeypatch.setattr(MG, "generate_all", _gen_sink(fake_generate))
    monkeypatch.setattr(MG, "score_all", _score_sink(fake_score))
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: (tree / "analysis" / "main-d023-y", 1))
    ns = {
        "stage": "V",
        "gpus": ["0"],
        "f6_tag": None,
        "no_push": True,
        "v_from": None,
        "cap_inspected": False,
    }
    assert (
        MG.main_gen_job(cfgs, tree, MG.argparse.Namespace(**ns, no_score=True, score_from=None))
        == 0
    )
    first = sorted((tree / "analysis").glob("main-mgenv-*"))[-1].name
    assert not scored
    import time as _t

    _t.sleep(1.1)  # a new analysis ID (second resolution)
    assert (
        MG.main_gen_job(cfgs, tree, MG.argparse.Namespace(**ns, no_score=False, score_from=first))
        == 0
    )
    assert len(scored) == 15
    second = sorted((tree / "analysis").glob("main-mgenv-*"))[-1]
    rec = json.loads((second / "main_gen_result.json").read_text("utf-8"))
    assert rec["score_from"] == first and rec["d023"] == "`main-d023-y`"
    # a finished, scored job has nothing left to score: refused
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs, tree, MG.argparse.Namespace(**ns, no_score=False, score_from=second.name)
        )
        == 1
    )
    third = sorted((tree / "analysis").glob("main-mgenv-*"))[-1]
    assert "nothing left" in runs.read_status(third)


def test_a_failed_pass_fails_the_job_but_keeps_and_pushes_the_rest(tree, cfgs, monkeypatch) -> None:
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    pushed: list[str] = []
    monkeypatch.setattr(MG, "push_all", lambda _root, ids: pushed.extend(ids))

    def fake_generate(passes, *_a):
        out = [
            {
                **MG.asdict(p),
                "gen_run": f"g{i}",
                "result": "done",
                "n": 12,
                "cap_hits": 0,
                "empty": 0,
            }
            for i, p in enumerate(passes)
        ]
        out[1] = {**out[1], "gen_run": None, "result": "failed (see the lane log)"}  # A1 no image
        return out

    monkeypatch.setattr(MG, "generate_all", _gen_sink(fake_generate))
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: pytest.fail("no D-231 read expected"))
    monkeypatch.setattr(
        MG,
        "score_all",
        _score_sink(
            lambda ids, *_a: [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]
        ),
    )
    a = MG.argparse.Namespace(
        stage="V",
        gpus=["0"],
        f6_tag=None,
        no_score=False,
        score_from=None,
        no_push=False,
        v_from=None,
        cap_inspected=False,
    )
    assert MG.main_gen_job(cfgs, tree, a) == 1
    folder = tree / "analysis" / pushed[-1]
    assert runs.read_status(folder).startswith("failed: MainGenError")
    assert len([p for p in pushed if p.startswith("g")]) == 19  # 20 passes, one failed
    rec = json.loads((folder / "main_gen_result.json").read_text("utf-8"))
    assert "not every A1 V primary" in rec["d023"]


def _gen_rows(passes, hits=None):
    hits = hits or {}
    return [
        {
            **MG.asdict(p),
            "gen_run": f"g{i}",
            "result": "done",
            "n": 320,
            "cap_hits": hits.get((p.arm, p.seed, p.condition, p.repeat), 0),
            "empty": 0,
        }
        for i, p in enumerate(passes)
    ]


def _ns(**kw):
    base = {
        "stage": "V",
        "gpus": ["0"],
        "f6_tag": None,
        "no_push": True,
        "v_from": None,
        "no_score": False,
        "score_from": None,
        "cap_inspected": False,
    }
    return MG.argparse.Namespace(**{**base, **kw})


def test_a_gated_cap_hit_holds_scoring_until_inspected(tree: Path, cfgs, monkeypatch) -> None:
    """D-093 before any V score (plan P-4); an A1 no-image cap hit alone holds nothing (D-113)."""
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    monkeypatch.setattr(MG, "push_all", lambda *_a: None)
    scored: list[str] = []

    def fake_score(ids, *_a):
        scored.extend(ids)
        return [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]

    monkeypatch.setattr(MG, "score_all", _score_sink(fake_score))
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: (tree / "analysis" / "main-d023-z", 1))
    # only A1 no-image above the rate: reported, scoring goes on
    hit_a1 = {("A1", 3000, "no_image", None): 50}
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps, hit_a1)))
    assert MG.main_gen_job(cfgs, tree, _ns()) == 0
    assert len(scored) == 15
    scored.clear()
    _t.sleep(1.1)
    # Bt's own condition above the rate: held, nothing scored, STATUS failed with the reason
    hit_bt = {("Bt", 2000, "no_image", None): 5}
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps, hit_bt)))
    assert MG.main_gen_job(cfgs, tree, _ns()) == 1
    held = sorted((tree / "analysis").glob("main-mgenv-*"))[-1]
    assert not scored and "D-093" in runs.read_status(held)
    rec = json.loads((held / "main_gen_result.json").read_text("utf-8"))
    assert rec["score_note"].startswith("HELD by D-093") and held.name in rec["score_note"]
    _t.sleep(1.1)
    # without the inspection flag, scoring the held job is held again
    assert MG.main_gen_job(cfgs, tree, _ns(score_from=held.name)) == 1
    assert not scored
    _t.sleep(1.1)
    # after the inspection: score the held job's passes
    assert MG.main_gen_job(cfgs, tree, _ns(score_from=held.name, cap_inspected=True)) == 0
    assert len(scored) == 15


def _v_record(**over):
    models = _models()
    gens = _gen_rows(MG.plan_passes(models, "V"))
    scores = [
        {"gen_run": g["gen_run"], "score_run": f"s-{g['gen_run']}", "result": "done"}
        for g in gens
        if g["arm"] == "A1"
    ]
    rec = {
        "stage": "V",
        "models": models,
        "gens": gens,
        "scores": scores,
        "d023_run": "d",
        "cap_read": [{"gen_run": "g0", "inspect": False}],
    }
    return {**rec, **over}


def test_stage_t_needs_a_finished_clean_v_stage(tree: Path) -> None:
    v = tree / "analysis" / "main-mgenv-1"
    v.mkdir()

    def put(rec, status=runs.DONE):
        _json(v / "main_gen_result.json", rec)
        runs.set_status(v, status)

    put(_v_record(), "failed: x")
    with pytest.raises(MG.MainGenError, match="not a finished stage-V job"):
        MG.check_v_stage(tree, v.name, cap_inspected=False)
    put(_v_record())
    MG.check_v_stage(tree, v.name, cap_inspected=False)  # complete and clean
    # re-check M-1 / re-check 2 m-1: --no-score, partial A1 scores, missing D-231, missing pass,
    # missing cap_read or unrecorded cap hit in gens are all refused
    rec_partial_scores = _v_record(scores=_v_record()["scores"][:10])
    rec_no_cap_read = _v_record()
    rec_no_cap_read.pop("cap_read")
    rec_hidden_hit = _v_record(
        gens=_gen_rows(MG.plan_passes(_models(), "V"), {("A1", 2000, "real", None): 50}),
        cap_read=[],
    )
    for bad, why in (
        (_v_record(scores=[]), "not \\(all\\) scored"),
        (rec_partial_scores, "not \\(all\\) scored"),
        (_v_record(d023_run=None), "no D-231 read"),
        (_v_record(gens=[g for g in _v_record()["gens"] if g["arm"] == "A1"]), "planned V passes"),
        (rec_no_cap_read, "no D-093 cap read"),
        (rec_hidden_hit, "inspect each hit"),
    ):
        put(bad)
        with pytest.raises(MG.MainGenError, match=why):
            MG.check_v_stage(tree, v.name, cap_inspected=False)
    put(_v_record(cap_read=[{"gen_run": "g0", "inspect": True}]))
    with pytest.raises(MG.MainGenError, match="inspect each hit"):
        MG.check_v_stage(tree, v.name, cap_inspected=False)
    MG.check_v_stage(tree, v.name, cap_inspected=True)


def test_score_from_refuses_incomplete_stage_t_and_empty_stage_v(tree, cfgs, monkeypatch) -> None:
    """Re-check 2 M-1 + m-2 + m-4: --score-from refuses partial T gens and empty V models/gens,
    pushes carried score_from analysis folder, and flags incomplete cap reads in report()."""
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    pushed: list[str] = []
    monkeypatch.setattr(MG, "push_all", lambda _root, ids: pushed.extend(ids))
    scored: list[str] = []
    monkeypatch.setattr(
        MG,
        "score_all",
        _score_sink(
            lambda ids, *_a: (
                scored.extend(ids)
                or [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]
            )
        ),
    )

    # Probe M-1b: Stage T --score-from with 12/60 done passes must fail and hold scoring
    v = tree / "analysis" / "main-mgenv-done"
    v.mkdir()
    models = MG.pick_models(cfgs, tree)
    _json(v / "main_gen_result.json", _v_record(models=models))
    runs.set_status(v, runs.DONE)

    t_partial = tree / "analysis" / "main-mgent-20990101-000000"
    t_partial.mkdir()
    t_passes = MG.plan_passes(models, "T")
    _json(
        t_partial / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": "a" * 40,
            "v_from": v.name,
            "models": models,
            "d055_waived": True,
            "gens": _gen_rows(t_passes[:12]),
        },
    )
    runs.set_status(t_partial, "failed: StallError: stalled after 12 passes")
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v.name,
                score_from=t_partial.name,
                no_push=False,
            ),
        )
        == 1
    )
    assert not scored
    assert t_partial.name in pushed  # re-check 2 m-2: carried stopped analysis folder is pushed
    newest_t = [p for p in sorted((tree / "analysis").glob("main-mgent-*")) if p != t_partial][-1]
    assert runs.read_status(newest_t).startswith("failed: MainGenError")
    rec_t = json.loads((newest_t / "main_gen_result.json").read_text("utf-8"))
    assert len(rec_t["missing_gens"]) == len(t_passes) - 12
    assert "HELD:" in rec_t["score_note"]

    _t.sleep(1.1)
    # Probe M-1c: Stage V --score-from on empty models/gens (stopped in pick_models) must fail
    v_empty = tree / "analysis" / "main-mgenv-20990101-000001"
    v_empty.mkdir()
    _json(v_empty / "main_gen_result.json", {"stage": "V"})
    runs.set_status(v_empty, "failed: SystemExit: signal 15")
    assert MG.main_gen_job(cfgs, tree, _ns(stage="V", score_from=v_empty.name)) == 1
    assert not scored
    newest_v = [
        p for p in sorted((tree / "analysis").glob("main-mgenv-*")) if p not in (v, v_empty)
    ][-1]
    assert runs.read_status(newest_v).startswith("failed: MainGenError")

    # m-4: report() marks cap_read summary as INCOMPLETE when cap_unread is non-empty
    txt = MG.report(
        {
            "stage": "V",
            "cap_rate": 0.01,
            "cap_read": [
                {"gen_run": "g0", "cap_hits": 0, "n": 320, "above_rate": False, "inspect": False}
            ],
            "cap_unread": ["Bt s4000 V no_image pick checkpoint-8"],
        }
    )
    assert "INCOMPLETE: 1 gated pass(es) missing" in txt


def test_a_missing_gated_pass_or_an_uncopied_read_never_lets_v_be_scored(tree, cfgs, monkeypatch):
    """Re-check C-1: (a) --score-from a job that has no cap read; (c) a failed gated pass."""
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    monkeypatch.setattr(MG, "push_all", lambda *_a: None)
    scored: list[str] = []

    def fake_score(ids, *_a):
        scored.extend(ids)
        return [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]

    monkeypatch.setattr(MG, "score_all", _score_sink(fake_score))
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: (tree / "analysis" / "main-d023-c", 1))

    # (c) Bt s4000's own-condition pass failed: no read on it, scoring held
    def gen_c(ps, *_a):
        rows = _gen_rows(ps)
        k = next(i for i, r in enumerate(rows) if (r["arm"], r["seed"]) == ("Bt", 4000))
        rows[k] = {**rows[k], "gen_run": None, "result": "failed (see the lane log)", "n": None}
        return rows

    monkeypatch.setattr(MG, "generate_all", _gen_sink(gen_c))
    assert MG.main_gen_job(cfgs, tree, _ns()) == 1
    held = sorted((tree / "analysis").glob("main-mgenv-*"))[-1]
    rec = json.loads((held / "main_gen_result.json").read_text("utf-8"))
    assert not scored and rec["cap_unread"] == ["Bt s4000 V no_image pick checkpoint-8"]
    assert "lacks 1 gated V pass" in rec["score_note"]
    _t.sleep(1.1)
    # --cap-inspected does not override a missing pass
    assert MG.main_gen_job(cfgs, tree, _ns(score_from=held.name, cap_inspected=True)) == 1
    assert not scored
    _t.sleep(1.1)
    # (a) an earlier job stopped before its cap read: the read is recomputed, the hit holds
    stopped = tree / "analysis" / "main-mgenv-20990101-000000"
    stopped.mkdir()
    rows = _gen_rows(MG.plan_passes(rec["models"], "V"), {("A1", 2000, "real", None): 50})
    _json(stopped / "main_gen_result.json", {"stage": "V", "models": rec["models"], "gens": rows})
    runs.set_status(stopped, "failed: SystemExit: signal 15")
    assert MG.main_gen_job(cfgs, tree, _ns(score_from=stopped.name)) == 1
    assert not scored
    newest = [p for p in sorted((tree / "analysis").glob("main-mgenv-*")) if p != stopped][-1]
    assert (
        "HELD by D-093"
        in json.loads((newest / "main_gen_result.json").read_text("utf-8"))["score_note"]
    )


def test_heartbeat_warns_when_the_process_makes_no_cpu_progress() -> None:
    import time as _t

    said: list[str] = []
    with MG.heartbeat("pick", status_s=0.05, warn_s=0.2, poll_s=0.02, say_=said.append):
        _t.sleep(0.5)  # no CPU used
    assert any(s.startswith("[pick] still running") for s in said)
    assert any(s.startswith("STALL WARNING [pick]") for s in said)


def test_push_skips_folders_already_in_the_results_clone(tmp_path) -> None:
    (tmp_path / "results" / "runs" / "g1").mkdir(parents=True)
    (tmp_path / "results" / "analysis" / "a1").mkdir(parents=True)
    assert MG.unpushed(tmp_path, ["g1", "g2", "a1", "a2"]) == ["g2", "a2"]


def test_gen_preflight_refuses_before_any_job(cfgs, monkeypatch, tmp_path) -> None:
    from vlsft.config import Leaf

    cfg = cfgs["A1"]
    leaf = cfg.leaf("generation.max_new_tokens")
    assert (leaf.status, leaf.decision) == ("decided", "D-271")
    cfg.entries[leaf.key] = Leaf(
        **{**leaf.as_dict(), "key": leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(SystemExit, match=r"generation\.max_new_tokens \(candidate\)"):
        MG.check_gen_ready(cfg, "V")
    cfg.entries[leaf.key] = leaf  # D-271
    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "vlsft").mkdir(parents=True)
    (fake_repo / "src" / "vlsft" / "generate.py").write_text("p.add_argument('--slice')\n")
    monkeypatch.setattr(MG, "REPO", fake_repo)
    with pytest.raises(SystemExit, match="no --repeat option"):
        MG.check_gen_ready(cfg, "V")
    # Opus m-4 / D-285: analysis.final.ir_candidates is decided (D-285), and candidate refuses
    ir_leaf = cfg.leaf("analysis.final.ir_candidates")
    assert ir_leaf is not None and ir_leaf.is_final and ir_leaf.decision == "D-285"
    cfg.entries[ir_leaf.key] = Leaf(
        **{**ir_leaf.as_dict(), "key": ir_leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(SystemExit, match=r"analysis\.final\.ir_candidates \(candidate\)"):
        MG.check_gen_ready(cfg, "T")
    MG.check_gen_ready(cfg, "T", no_probe=True)  # stage T has no rerun and skips probe
    cfg.entries[ir_leaf.key] = ir_leaf  # restore decided D-285 leaf
    with pytest.raises(SystemExit, match="probe module is missing"):
        MG.check_gen_ready(cfg, "T")
    (fake_repo / "src" / "vlsft" / "probe.py").write_text("", encoding="utf-8")
    MG.check_gen_ready(cfg, "T")
    (fake_repo / "src" / "vlsft" / "generate.py").write_text('p.add_argument("--repeat")\n')
    MG.check_gen_ready(cfg, "V")


def test_d055_run_is_excluded_by_its_merger_lr_even_without_run_kind(tree: Path, cfgs) -> None:
    make_run(tree, "A1", 1000, {0: 2.0} | dict.fromkeys(CKPTS, 0.1), stamp="000888", merger_lr=1e-4)
    a1 = next(m for m in MG.pick_models(cfgs, tree) if (m["arm"], m["seed"]) == ("A1", 1000))
    assert a1["excluded_sensitivity_runs"] == ["main-train-A1-s1000-lr2e-4-20261201-000888-abcdef"]
    assert a1["train_run"] != "main-train-A1-s1000-lr2e-4-20261201-000888-abcdef"


def test_pick_d055_and_full_stage_t_job_end_to_end(tree: Path, cfgs, monkeypatch) -> None:
    """D-281 / PR 3: picks D-055 separately, runs medoid + donor + D-055 + probe on Stage T,
    excludes D-055 from cap_read/pick_models, pushes made_by, and preserves --score-from."""
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    d055_tr = make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        stamp="000999",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
    )
    # A companion D-056 no-image F5 job on D-055 must not break pick_d055_model!
    d056 = tree / "runs" / "main-nll-A1-s1000-V-noimg-mlr1e-4-20261201-199999-abcdef"
    d056.mkdir()
    _json(
        d056 / "run_meta.json",
        {"run_id": d056.name, "parent_run": d055_tr.name, "arm_own_condition": False},
    )
    _json(d056 / "nll_summary.json", {"slice": "V"})
    runs.set_status(d056, runs.DONE)

    d055 = MG.pick_d055_model(cfgs, tree)
    assert d055 is not None and d055["train_run"] == d055_tr.name
    assert d055["checkpoint"] == "checkpoint-6" and d055["is_d055"] is True

    real_models = MG.pick_models(cfgs, tree)
    for m in real_models:
        if m["arm"] == "A1":
            (
                tree
                / "runs"
                / m["train_run"]
                / "checkpoints"
                / m["checkpoint"]
                / "adapter_model.safetensors"
            ).write_bytes(b"")
    v_gens = _gen_rows(MG.plan_passes(real_models, "V"))
    v_scores = [
        {"gen_run": g["gen_run"], "score_run": f"s-{g['gen_run']}", "result": "done"}
        for g in v_gens
        if g["arm"] == "A1"
    ]
    v_dir = tree / "analysis" / "main-mgenv-done"
    v_dir.mkdir()
    _json(
        v_dir / "main_gen_result.json", _v_record(models=real_models, gens=v_gens, scores=v_scores)
    )
    runs.set_status(v_dir, runs.DONE)

    dm_id = "main-prep-A1-s7001-donormap-20261201-000001-abcdef"
    dm_dir = tree / "runs" / dm_id
    dm_dir.mkdir()
    (dm_dir / "donor_map_opposite_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    (dm_dir / "donor_map_same_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    runs.set_status(dm_dir, runs.DONE)

    pushed: list[str] = []
    probe_cmds: list[list[str]] = []
    monkeypatch.setattr(MG, "push_all", lambda _root, ids: pushed.extend(ids))
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps)))
    monkeypatch.setattr(
        MG,
        "score_all",
        _score_sink(
            lambda ids, *_a: [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]
        ),
    )

    def fake_step(cmd, **_kw):
        probe_cmds.append(list(cmd))
        return tree / "analysis" / "main-probe-20261201-120000", 1.0

    monkeypatch.setattr(MG, "run_step", fake_step)
    a = _ns(stage="T", f6_tag="a" * 40, v_from=v_dir.name, donor_map=dm_id, no_push=False)
    assert MG.main_gen_job(cfgs, tree, a) == 0
    assert len(probe_cmds) == 1 and probe_cmds[0][2] == "vlsft.probe"
    aid = pushed[-1]
    folder = tree / "analysis" / aid
    rec = json.loads((folder / "main_gen_result.json").read_text("utf-8"))
    # In tree fixture: A1 s4000 pick=ckpt-8 (36 real/no_img + 10 medoid + 20 donor = 66)
    # + 4 D-055 + 10 Bt (all Bt picks are ckpt-8 -> no Bt e5 passes) = 80 total passes
    assert len(rec["models"]) == 10 and len(rec["gens"]) == 80 and len(rec["scores"]) == 80
    assert rec["d055_model"]["train_run"] == d055_tr.name
    assert rec["probe_run"] == "main-probe-20261201-120000"
    assert rec["probe_run"] in pushed and dm_id not in pushed
    assert not any(
        c["arm"] == "A1"
        and c.get("gen_run") in {g["gen_run"] for g in rec["gens"] if g.get("is_d055")}
        for c in rec["cap_read"]
    )
    src = set((folder / "SOURCES").read_text("utf-8").split())
    assert {dm_id, d055_tr.name, "main-probe-20261201-120000"} <= src
    txt = (folder / "main_gen_summary.txt").read_text("utf-8")
    assert "D-055 sensitivity: A1 s1000" in txt and "D-255 probe" in txt
    assert "medoid (D-149" not in txt and "N5 flip" in txt

    # --no-score followed by --score-from preserves donor_map, d055_model, probe without re-running
    import time as _t

    _t.sleep(1.1)
    probe_cmds.clear()
    a_no = _ns(
        stage="T", f6_tag="a" * 40, v_from=v_dir.name, donor_map=dm_id, no_score=True, no_push=True
    )
    assert MG.main_gen_job(cfgs, tree, a_no) == 0
    assert len(probe_cmds) == 1
    first_t = sorted((tree / "analysis").glob("main-mgent-*"))[-1].name
    _t.sleep(1.1)
    probe_cmds.clear()
    a_sc = _ns(stage="T", f6_tag="a" * 40, v_from=v_dir.name, score_from=first_t, no_push=True)
    assert MG.main_gen_job(cfgs, tree, a_sc) == 0
    assert probe_cmds == []
    second_t = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    rec_t2 = json.loads((second_t / "main_gen_result.json").read_text("utf-8"))
    assert rec_t2["probe_run"] == "main-probe-20261201-120000"
    assert rec_t2["donor_map"] == dm_id and len(rec_t2["scores"]) == 80


def test_pick_d055_model_ignores_failed_or_non_matching_and_refuses_running(
    tree: Path, cfgs
) -> None:
    """PR 3 review M-1: pick_d055_model skips failed/wrong-LR/seed=null runs, picks a single done
    retry cleanly, and refuses running or >1 done D-055 runs."""
    # Non-train folder + null seed must not crash sensitivity_runs or pick_d055_model.
    junk = tree / "runs" / "main-eval-A1-s1000-junk-20261201-000010-abcdef"
    junk.mkdir()
    _json(
        junk / "train_meta.json", {"run_id": junk.name, "arm": "A1", "seed": None, "phase": "main"}
    )
    # Failed D-055 attempt and wrong-LR sensitivity run are ignored -> None.
    make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        stamp="000901",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
        status="failed: OOM",
    )
    make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        lr=1e-4,
        stamp="000902",
        run_kind="wrong-lr sensitivity",
        merger_lr=1e-4,
    )
    # Sonnet M-1: failed D-055 attempt without a finished retry refuses unless allow_missing=True
    with pytest.raises(MG.MainGenError, match=r"no finished D-055.*--no-d055"):
        MG.pick_d055_model(cfgs, tree)
    assert MG.pick_d055_model(cfgs, tree, allow_missing=True) is None

    # A clean finished retry at A1's decided LR/sched wins even with the failed attempt present.
    done_d055 = make_run(
        tree,
        "A1",
        1000,
        curve_best_at(4),
        stamp="000903",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
    )
    picked = MG.pick_d055_model(cfgs, tree)
    assert picked is not None and picked["train_run"] == done_d055.name

    second = make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        stamp="000904",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
        status=runs.RUNNING,
    )
    with pytest.raises(MG.MainGenError, match="still running"):
        MG.pick_d055_model(cfgs, tree)
    runs.set_status(second, runs.DONE)
    with pytest.raises(MG.MainGenError, match="at most 1 finished"):
        MG.pick_d055_model(cfgs, tree)


def test_stage_t_preflight_probe_failure_recovery_and_score_from_checks(
    tree: Path, cfgs, monkeypatch
) -> None:
    """PR 3 review M-2 & m-6: Stage T fails pre-flight on bad V checkpoints before generate_all,
    retries a failed probe on --score-from without ending done, and rejects tag mismatches."""
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    real_models = MG.pick_models(cfgs, tree)
    a1_ckpt_files = []
    for m in real_models:
        if m["arm"] == "A1":
            p = (
                tree
                / "runs"
                / m["train_run"]
                / "checkpoints"
                / m["checkpoint"]
                / "adapter_model.safetensors"
            )
            p.write_bytes(b"")
            a1_ckpt_files.append(p)
    v_gens = _gen_rows(MG.plan_passes(real_models, "V"))
    v_rec = _v_record(
        models=real_models,
        gens=v_gens,
        scores=[
            {"gen_run": g["gen_run"], "score_run": f"s-{g['gen_run']}", "result": "done"}
            for g in v_gens
            if g["arm"] == "A1"
        ],
    )
    v_dir = tree / "analysis" / "main-mgenv-done"
    v_dir.mkdir()
    _json(v_dir / "main_gen_result.json", v_rec)
    runs.set_status(v_dir, runs.DONE)
    v_dir2 = tree / "analysis" / "main-mgenv-other"
    v_dir2.mkdir()
    _json(v_dir2 / "main_gen_result.json", v_rec)
    runs.set_status(v_dir2, runs.DONE)

    dm_id = "main-prep-A1-s7001-donormap-20261201-000001-abcdef"
    dm_dir = tree / "runs" / dm_id
    dm_dir.mkdir()
    (dm_dir / "donor_map_opposite_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    (dm_dir / "donor_map_same_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    runs.set_status(dm_dir, runs.DONE)

    # m-6: missing adapter_model.safetensors fails before any generate_all call
    a1_ckpt_files[0].unlink()
    gen_called: list[int] = []
    monkeypatch.setattr(
        MG, "generate_all", lambda ps, *_a, **_kw: gen_called.append(len(ps)) or _gen_rows(ps)
    )
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(stage="T", f6_tag="a" * 40, v_from=v_dir.name, donor_map=dm_id, no_push=True),
        )
        == 1
    )
    assert gen_called == []
    pre_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "pre-flight failed" in runs.read_status(pre_dir)
    a1_ckpt_files[0].write_bytes(b"")

    # Sonnet M-1: missing D-055 run refuses Stage T before generate_all unless --no-d055 is given
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(stage="T", f6_tag="a" * 40, v_from=v_dir.name, donor_map=dm_id, no_push=True),
        )
        == 1
    )
    assert gen_called == []
    no_d055_err = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "--no-d055" in runs.read_status(no_d055_err)

    # Sonnet m-2: Stage T refuses if V job's models differ from freshly picked models
    bad_v_models = [
        {**m, "checkpoint": "checkpoint-2"} if (m["arm"], m["seed"]) == ("Bt", 1000) else m
        for m in real_models
    ]
    bad_v_dir = tree / "analysis" / "main-mgenv-mismatch"
    bad_v_dir.mkdir()
    _json(bad_v_dir / "main_gen_result.json", {**v_rec, "models": bad_v_models})
    runs.set_status(bad_v_dir, runs.DONE)
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=bad_v_dir.name,
                donor_map=dm_id,
                no_d055=True,
                no_push=True,
            ),
        )
        == 1
    )
    assert gen_called == []
    mism_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "differ from --v-from" in runs.read_status(mism_dir)

    # M-2: --no-score run (with explicit --no-d055 waiver) where probe fails ends failed
    _t.sleep(1.1)
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps)))
    monkeypatch.setattr(
        MG,
        "score_all",
        _score_sink(
            lambda ids, *_a: [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]
        ),
    )
    probe_results = [None, None, tree / "analysis" / "main-probe-20261201-130000"]

    def fake_probe_step(_cmd, **_kw):
        return probe_results.pop(0), 1.0

    monkeypatch.setattr(MG, "run_step", fake_probe_step)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                donor_map=dm_id,
                no_d055=True,
                no_score=True,
                no_push=True,
            ),
        )
        == 1
    )
    no_score_t = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert runs.read_status(no_score_t).startswith("failed:")
    rec_ns = json.loads((no_score_t / "main_gen_result.json").read_text("utf-8"))
    assert rec_ns["probe_run"] is None and rec_ns["d055_waived"] is True
    assert "WARNING — waived via --no-d055" in (no_score_t / "main_gen_summary.txt").read_text(
        "utf-8"
    )

    # --score-from rejects mismatched --f6-tag, --v-from, and --donor-map (Sonnet n-5)
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                donor_map="main-prep-A1-s7001-other-20261201-000002-abcdef",
                score_from=no_score_t.name,
                no_push=True,
            ),
        )
        == 1
    )
    bad_dm = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "--donor-map" in runs.read_status(bad_dm)
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="b" * 40,
                v_from=v_dir.name,
                score_from=no_score_t.name,
                no_push=True,
            ),
        )
        == 1
    )
    bad_f6 = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "--f6-tag" in runs.read_status(bad_f6)
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir2.name,
                score_from=no_score_t.name,
                no_push=True,
            ),
        )
        == 1
    )
    bad_v = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "--v-from" in runs.read_status(bad_v)

    # First --score-from retry where probe fails again MUST stay failed (never done)
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                score_from=no_score_t.name,
                no_push=True,
            ),
        )
        == 1
    )
    retry_failed = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert runs.read_status(retry_failed).startswith("failed:")

    # Second retry succeeds in probe + scoring and exits 0
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                score_from=retry_failed.name,
                no_push=True,
            ),
        )
        == 0
    )
    ok_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert runs.read_status(ok_dir) == runs.DONE
    assert (
        json.loads((ok_dir / "main_gen_result.json").read_text("utf-8"))["probe_run"]
        == "main-probe-20261201-130000"
    )


def test_check_gen_ready_checks_ir_analysis_for_stage_t_probe(cfgs) -> None:
    from vlsft.config import Leaf

    cfg = cfgs["A1"]
    ir_leaf = cfg.leaf("analysis.final.ir_candidates")
    assert ir_leaf is not None and ir_leaf.is_final and ir_leaf.decision == "D-285"
    MG.check_gen_ready(cfg, "T", donor_map="dm")
    cfg.entries[ir_leaf.key] = Leaf(
        **{**ir_leaf.as_dict(), "key": ir_leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(SystemExit, match=r"analysis\.final\.ir_candidates \(candidate\)"):
        MG.check_gen_ready(cfg, "T", donor_map="dm")
    MG.check_gen_ready(cfg, "T", donor_map="dm", no_probe=True)
    cfg.entries[ir_leaf.key] = ir_leaf
    MG.check_gen_ready(cfg, "T", donor_map="dm")
    leaf = cfg.leaf("seeds.ir_analysis")
    cfg.entries[leaf.key] = Leaf(
        **{**leaf.as_dict(), "key": leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(SystemExit, match=r"seeds\.ir_analysis \(candidate\)"):
        MG.check_gen_ready(cfg, "T", donor_map="dm")
    MG.check_gen_ready(cfg, "T", donor_map="dm", no_probe=True)


def test_stage_t_fill_from_runs_only_missing_passes_and_select_score_runs(
    tree: Path, cfgs, monkeypatch
) -> None:
    """Sonnet m-1, m-4, n-2, n-4: --fill-from generates only missing passes without re-running
    finished ones, chains exclusively, push_all forwards DLPROJECT_ROOT, and select_score_runs
    returns headline pick score IDs excluding D-055."""
    import itertools

    stamps = itertools.count()
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: f"20261202-0200{next(stamps):02d}")
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)

    d055_tr = make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        stamp="000999",
        run_kind="pre-registered sensitivity (D-055)",
        merger_lr=1e-4,
    )
    real_models = MG.pick_models(cfgs, tree)
    for m in real_models:
        if m["arm"] == "A1":
            (
                tree
                / "runs"
                / m["train_run"]
                / "checkpoints"
                / m["checkpoint"]
                / "adapter_model.safetensors"
            ).write_bytes(b"")
    v_gens = _gen_rows(MG.plan_passes(real_models, "V"))
    v_dir = tree / "analysis" / "main-mgenv-done"
    v_dir.mkdir()
    _json(
        v_dir / "main_gen_result.json",
        _v_record(
            models=real_models,
            gens=v_gens,
            scores=[
                {"gen_run": g["gen_run"], "score_run": f"s-{g['gen_run']}", "result": "done"}
                for g in v_gens
                if g["arm"] == "A1"
            ],
        ),
    )
    runs.set_status(v_dir, runs.DONE)

    dm_id = "main-prep-A1-s7001-donormap-20261201-000001-abcdef"
    dm_dir = tree / "runs" / dm_id
    dm_dir.mkdir()
    (dm_dir / "donor_map_opposite_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    (dm_dir / "donor_map_same_label.csv").write_text("recipient_uid,donor_uid\n", "utf-8")
    runs.set_status(dm_dir, runs.DONE)

    # Simulate an interrupted Stage-T job with 77/80 done passes + 1 failed pass + 2 unrun passes
    d055 = MG.pick_d055_model(cfgs, tree)
    assert d055 is not None and d055["train_run"] == d055_tr.name
    all_passes = MG.plan_passes(real_models, "T", donor_map=dm_id, d055_model=d055)
    assert len(all_passes) == 80
    done_rows = _gen_rows(all_passes[:77])
    failed_row = {**_gen_rows([all_passes[77]])[0], "gen_run": None, "result": "failed (OOM)"}
    prev_dir = tree / "analysis" / "main-mgent-20261202-010000"
    prev_dir.mkdir()
    _json(
        prev_dir / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": "a" * 40,
            "v_from": v_dir.name,
            "donor_map": dm_id,
            "models": real_models,
            "d055_model": d055,
            "gens": [*done_rows, failed_row],
            "probe_run": None,
            "probe": "FAILED (see probe.log)",
        },
    )
    runs.set_status(prev_dir, "failed: OOM")

    gen_batches: list[int] = []
    probe_calls: list[list[str]] = []

    def fake_gen(passes, _root, _gpus, _logs, sink=None):
        gen_batches.append(len(passes))
        rows = [
            {**r, "gen_run": f"fill-{i}-{r['gen_run']}"} for i, r in enumerate(_gen_rows(passes))
        ]
        if sink is not None:
            sink.extend(rows)
        return rows

    monkeypatch.setattr(MG, "generate_all", fake_gen)
    monkeypatch.setattr(
        MG,
        "score_all",
        _score_sink(
            lambda ids, *_a: [{"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids]
        ),
    )
    monkeypatch.setattr(
        MG,
        "run_step",
        lambda cmd, **_kw: (
            probe_calls.append(list(cmd)) or (tree / "analysis" / "main-probe-20261202-020000", 1.0)
        ),
    )

    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev_dir.name,
                no_push=True,
            ),
        )
        == 0
    )
    assert gen_batches == [3]  # ONLY the 1 failed + 2 unrun passes generated!
    assert len(probe_calls) == 1
    filled_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert runs.read_status(filled_dir) == runs.DONE
    rec = json.loads((filled_dir / "main_gen_result.json").read_text("utf-8"))
    assert len(rec["gens"]) == 80 and len(rec["scores"]) == 80
    assert prev_dir.name in rec["made"]
    assert prev_dir.name in (filled_dir / "SOURCES").read_text("utf-8").split()

    # Sonnet m-4: select_score_runs returns headline pick score runs excluding D-055 by default
    pick_no_d055 = MG.select_score_runs(rec, view="pick", exclude_d055=True)
    pick_with_d055 = MG.select_score_runs(rec, view="pick", exclude_d055=False)
    assert len(pick_with_d055) == len(pick_no_d055) + 4

    # Sonnet n-4: --fill-from --no-probe does not carry stale FAILED probe text
    prev2 = tree / "analysis" / "main-mgent-20261202-010001"
    prev2.mkdir()
    _json(
        prev2 / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": "a" * 40,
            "v_from": v_dir.name,
            "donor_map": dm_id,
            "models": real_models,
            "d055_model": d055,
            "gens": done_rows,
            "probe_run": None,
            "probe": "FAILED (see probe.log)",
        },
    )
    runs.set_status(prev2, "failed: probe")
    probe_calls.clear()
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev2.name,
                no_probe=True,
                no_score=True,
                no_push=True,
            ),
        )
        == 0
    )
    assert probe_calls == []
    noprobe_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    rec_np = json.loads((noprobe_dir / "main_gen_result.json").read_text("utf-8"))
    assert rec_np["probe"] == "skipped (--no-probe)" and rec_np["no_probe"] is True

    # Chaining a second --fill-from from prev_dir is refused (already owned by filled_dir)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev_dir.name,
                no_push=True,
            ),
        )
        == 1
    )
    dup_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "already fills from it" in runs.read_status(dup_dir)

    # Sonnet n-2: push_all forwards DLPROJECT_ROOT
    seen_envs: list[dict[str, str]] = []
    monkeypatch.setattr(
        MG.watchdog,
        "run_watched",
        lambda _cmd, *, env, **_kw: seen_envs.append(dict(env)) or (0, 0.1),
    )
    MG.push_all(tree, ["dummy-id"])
    assert seen_envs and seen_envs[0]["DLPROJECT_ROOT"] == str(tree)


def test_scoring_runs_on_one_card_in_order_with_every_earlier_cache(tmp_path, monkeypatch):
    import vlsft.p2 as P2

    monkeypatch.setattr(P2, "prepare_scorers", lambda *_a: tmp_path / "scorers")
    monkeypatch.setattr(P2, "score_env", lambda _root, gpu, _s: {"GPU": gpu})
    calls = []

    def fake_step(cmd, *, env, **_kw):
        calls.append(
            (env["GPU"], cmd[cmd.index("--runs") + 1], list(cmd[cmd.index("--runs") + 2 :]))
        )
        return tmp_path / f"sc-{len(calls)}", 1.0

    monkeypatch.setattr(MG, "run_step", fake_step)
    sink: list = []
    MG.score_all(["g1", "g2", "g3"], tmp_path, ["1", "0"], tmp_path, tmp_path, sink, ["old"])
    assert [c[0] for c in calls] == ["1", "1", "1"]  # one card: the first given (review C-1)
    assert [c[1] for c in calls] == ["g1", "g2", "g3"]
    assert calls[0][2] == ["--cache-from", "old"]
    assert calls[2][2] == ["--cache-from", "old", "sc-1", "sc-2"]
    assert [x["score_run"] for x in sink] == ["sc-1", "sc-2", "sc-3"]


def test_scoring_waves_run_parallel_cards_with_barrier_and_single_gpu_fallback(
    tmp_path, monkeypatch
) -> None:
    import threading
    import time

    import vlsft.p2 as P2

    monkeypatch.setattr(P2, "prepare_scorers", lambda *_a: tmp_path / "scorers")
    monkeypatch.setattr(P2, "score_env", lambda _root, gpu, _s: {"GPU": gpu})

    wave0_barrier = threading.Barrier(2, timeout=2.0)
    wave1_barrier = threading.Barrier(2, timeout=2.0)
    calls: dict[str, tuple[str, list[str]]] = {}
    lock = threading.Lock()

    def fake_step(cmd, *, env, **_kw):
        gid = cmd[cmd.index("--runs") + 1]
        caches = list(cmd[cmd.index("--runs") + 2 :])
        with lock:
            calls[gid] = (env["GPU"], caches)
        if gid in ("g1", "g2"):
            wave0_barrier.wait()
            if gid == "g1":
                time.sleep(0.02)  # g2 finishes first; done cache order must follow wave order
        elif gid in ("g3", "g4"):
            wave1_barrier.wait()
        return tmp_path / f"sc-{gid}", 1.0

    monkeypatch.setattr(MG, "run_step", fake_step)
    sink: list = []
    MG.score_all(
        ["g1", "g2", "g3", "g4", "g5"],
        tmp_path,
        ["1", "0"],
        tmp_path,
        tmp_path,
        sink,
        ["old"],
        parallel_cards=True,
    )
    assert calls["g1"] == ("1", ["--cache-from", "old"])
    assert calls["g2"] == ("0", ["--cache-from", "old"])
    assert calls["g3"] == ("1", ["--cache-from", "old", "sc-g1", "sc-g2"])
    assert calls["g4"] == ("0", ["--cache-from", "old", "sc-g1", "sc-g2"])
    assert calls["g5"] == ("1", ["--cache-from", "old", "sc-g1", "sc-g2", "sc-g3", "sc-g4"])
    assert {x["score_run"] for x in sink} == {f"sc-g{i}" for i in range(1, 6)}

    # Single-GPU fallback when parallel_cards=True runs sequentially
    calls.clear()
    sink.clear()
    MG.score_all(
        ["g5", "g6"],
        tmp_path,
        ["0"],
        tmp_path,
        tmp_path,
        sink,
        ["old"],
        parallel_cards=True,
    )
    assert calls["g5"] == ("0", ["--cache-from", "old"])
    assert calls["g6"] == ("0", ["--cache-from", "old", "sc-g5"])


def test_scoring_waves_fail_fast_ic2_conflict_and_duplicate_gpus(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    import vlsft.p2 as P2

    with pytest.raises(ValueError, match="duplicate gpus"):
        MG.score_all(["g1"], tmp_path, ["0", "0"], tmp_path, tmp_path, [], parallel_cards=True)

    monkeypatch.setattr(P2, "prepare_scorers", lambda *_a: tmp_path / "scorers")
    monkeypatch.setattr(P2, "score_env", lambda _root, gpu, _s: {"GPU": gpu})

    # Partial failure inside Wave 0 stops Wave 1 and excludes failed pass from done/sink score_run
    ran: list[str] = []

    def partial_step(cmd, **_kw):
        gid = cmd[cmd.index("--runs") + 1]
        ran.append(gid)
        return (None, 1.0) if gid == "g2" else (tmp_path / f"sc-{gid}", 1.0)

    monkeypatch.setattr(MG, "run_step", partial_step)
    sink: list = []
    MG.score_all(
        ["g1", "g2", "g3", "g4"],
        tmp_path,
        ["0", "1"],
        tmp_path,
        tmp_path,
        sink,
        parallel_cards=True,
    )
    assert ran == ["g1", "g2"]
    assert [(x["gen_run"], x["score_run"]) for x in sink] == [("g1", "sc-g1"), ("g2", None)]

    # Same-wave I-C2 conflict across sibling pair_cache.jsonl files fails at wave barrier
    runs = tmp_path / "runs"
    for gid, val in (("g1", 0.5), ("g2", 0.9)):
        d = runs / f"sc-{gid}"
        d.mkdir(parents=True)
        lines = [
            json.dumps({"header": {"fingerprint": "fp1", "key_rule": "scored_strings"}}),
            json.dumps({"key": "k" * 64, "value": {"rougeL_f1": val}}),
        ]
        (d / "pair_cache.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        MG,
        "run_step",
        lambda cmd, **_kw: (runs / f"sc-{cmd[cmd.index('--runs') + 1]}", 1.0),
    )
    with pytest.raises(MG.MainGenError, match="I-C2"):
        MG.score_all(
            ["g1", "g2", "g3"],
            tmp_path,
            ["0", "1"],
            tmp_path,
            tmp_path,
            [],
            parallel_cards=True,
        )


def test_main_gen_job_forwards_parallel_cards_when_enabled(tree: Path, cfgs, monkeypatch) -> None:
    import time as _t

    from vlsft.config import override

    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    monkeypatch.setattr(MG, "push_all", lambda *_a: None)
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: (tree / "analysis" / "main-d023-r", 1))
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps)))

    seen: list[bool] = []

    def fake_score(ids, root, gpus, logs, work, sink, cache_from=(), *, parallel_cards=False):
        _ = (root, gpus, logs, work, cache_from)
        seen.append(parallel_cards)
        sink.extend({"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids)

    monkeypatch.setattr(MG, "score_all", fake_score)
    assert MG.main_gen_job(cfgs, tree, _ns(no_push=False)) == 0
    _t.sleep(1.1)
    override(cfgs["A1"], "scoring.parallel_cards", False, "disable parallel cards test")
    assert MG.main_gen_job(cfgs, tree, _ns(no_push=False)) == 0
    assert seen == [True, False]


def test_a_stall_keeps_every_finished_pass_in_the_report(tree, cfgs, monkeypatch) -> None:
    """Review M-2: passes done before a stall are recorded, listed in SOURCES and pushed."""
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    pushed: list[str] = []
    monkeypatch.setattr(MG, "push_all", lambda _root, ids: pushed.extend(ids))

    def gen(passes, root, gpus, logs, sink):  # noqa: ARG001
        for i, p in enumerate(passes[:4]):
            sink.append(
                {
                    **MG.asdict(p),
                    "gen_run": f"g{i}",
                    "result": "done",
                    "n": 320,
                    "cap_hits": 0,
                    "empty": 0,
                }
            )
        raise watchdog.StallError("lane stalled")

    monkeypatch.setattr(MG, "generate_all", gen)
    assert MG.main_gen_job(cfgs, tree, _ns(no_push=False)) == 1
    folder = tree / "analysis" / pushed[-1]
    rec = json.loads((folder / "main_gen_result.json").read_text("utf-8"))
    assert [g["gen_run"] for g in rec["gens"]] == ["g0", "g1", "g2", "g3"]
    assert pushed[:4] == ["g0", "g1", "g2", "g3"]
    assert {"g0", "g3"} <= set((folder / "SOURCES").read_text("utf-8").split())
    assert runs.read_status(folder).startswith("failed: StallError")


def test_resume_scores_only_what_is_left_and_pushes_only_new_folders(tree, cfgs, monkeypatch):
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "f" * 40)
    pushed: list[str] = []

    def fake_push(root, ids):  # as push_results.sh: the folder appears in the results clone
        for rid in ids:
            (root / "results" / "runs" / rid).mkdir(parents=True, exist_ok=True)
        pushed.extend(ids)

    monkeypatch.setattr(MG, "push_all", fake_push)
    monkeypatch.setattr(MG, "generate_all", _gen_sink(lambda ps, *_a: _gen_rows(ps)))
    monkeypatch.setattr(MG, "run_step", lambda *_a, **_k: (tree / "analysis" / "main-d023-r", 1))
    seen: list = []

    def first(ids, root, gpus, logs, work, sink, cache_from=(), *, parallel_cards=False):
        _ = (root, gpus, logs, work, cache_from, parallel_cards)
        for g in ids[:6]:
            sink.append({"gen_run": g, "score_run": f"s-{g}", "result": "done"})
        raise watchdog.StallError("score stalled")

    monkeypatch.setattr(MG, "score_all", first)
    assert MG.main_gen_job(cfgs, tree, _ns(no_push=False)) == 1
    stopped = tree / "analysis" / pushed[-1]
    pushed.clear()
    _t.sleep(1.1)

    def rest(ids, root, gpus, logs, work, sink, cache_from=(), *, parallel_cards=False):
        _ = (root, gpus, logs, work, parallel_cards)
        seen.append((list(ids), list(cache_from)))
        sink.extend({"gen_run": g, "score_run": f"s-{g}", "result": "done"} for g in ids)

    monkeypatch.setattr(MG, "score_all", rest)
    assert MG.main_gen_job(cfgs, tree, _ns(score_from=stopped.name, no_push=False)) == 0
    ids, cache = seen[0]
    assert len(ids) == 9 and len(cache) == 6  # 15 A1 passes: 6 done before the stall
    assert not set(ids) & {c[2:] for c in cache}
    assert not [x for x in pushed if x.startswith("g")]  # passes were pushed by the first job
    assert len([x for x in pushed if x.startswith("s-")]) == 9


def test_cli_refuses_test_outputs_without_the_f6_tag() -> None:
    with pytest.raises(SystemExit, match="F6"):
        MG.main(["--stage", "T"])
    with pytest.raises(SystemExit, match="F6"):
        MG.main(["--stage", "T", "--f6-tag", "abc"])
    with pytest.raises(SystemExit, match="stage T only"):
        MG.main(["--stage", "V", "--f6-tag", "a" * 40])
    with pytest.raises(SystemExit, match="stage T only"):
        MG.main(["--stage", "V", "--v-from", "x"])
    with pytest.raises(SystemExit, match="stage T only"):
        MG.main(["--stage", "V", "--donor-map", "dm"])
    with pytest.raises(SystemExit, match="stage T only"):
        MG.main(["--stage", "V", "--no-probe"])
    with pytest.raises(SystemExit, match="stage T only"):
        MG.main(["--stage", "V", "--no-d055"])
    with pytest.raises(SystemExit, match="--v-from"):
        MG.main(["--stage", "T", "--f6-tag", "a" * 40])
    with pytest.raises(SystemExit, match="--donor-map"):
        MG.main(["--stage", "T", "--f6-tag", "a" * 40, "--v-from", "x"])
    with pytest.raises(SystemExit, match="exclude each other"):
        MG.main(["--stage", "V", "--no-score", "--score-from", "x"])
    with pytest.raises(SystemExit, match="exclude each other"):
        MG.main(["--stage", "V", "--fill-from", "x", "--score-from", "y"])
    with pytest.raises(SystemExit, match="for --fill-from only"):
        MG.main(["--stage", "V", "--allow-code-change"])
    with pytest.raises(SystemExit, match="repeats a card"):
        MG.main(["--stage", "V", "--gpus", "0", "0"])


def test_sonnet_recheck_fill_card_affinity_carried_scores_code_guard_and_selector(
    tree: Path, cfgs, monkeypatch
) -> None:
    """Sonnet N-M1, N-m1, N-m2, N-m3, N-n1, N-n2, N-n3:
    1) --fill-from pins refilled passes to their seed's / D-055's carried GPU card and refuses if
       that card is absent from --gpus;
    2) --fill-from --no-score preserves carried scores so a later --score-from scores only new gens;
    3) --fill-from refuses mixed code commits unless --allow-code-change is passed;
    4) select_score_runs enforces completeness, D-238 e5->pick fallback, and excludes repeats;
    5) Stage-T fill/score refuses legacy waiver-less records and V/T model-signature drift."""
    import time as _t

    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "a" * 40)
    monkeypatch.setattr(MG, "push_all", lambda *_a: None)
    d055_tr = make_run(
        tree,
        "A1",
        1000,
        curve_best_at(6),
        stamp="000999",
        merger_lr=1e-4,
        run_kind="d055_sensitivity",
    )
    dm_id = "main-donormap-20261202-000001-deadbe"
    dm_dir = tree / "runs" / dm_id
    dm_dir.mkdir(parents=True)
    for fn in ("opposite_label.csv", "same_label.csv", "summary.json"):
        (dm_dir / fn).write_text("case_id,donor_case_id\n", encoding="utf-8")
    runs.set_status(dm_dir, runs.DONE)

    real_models = MG.pick_models(cfgs, tree)
    v_dir = tree / "analysis" / "main-mgenv-20261202-000001"
    v_dir.mkdir(parents=True)
    _json(v_dir / "main_gen_result.json", _v_record(models=real_models))
    runs.set_status(v_dir, runs.DONE)
    d055 = MG.pick_d055_model(cfgs, tree)
    assert d055["train_run"] == d055_tr.name
    all_passes = MG.plan_passes(real_models, "T", donor_map=dm_id, d055_model=d055)
    orig_lanes = MG.lanes(all_passes, ["0", "1"])

    # Assign exact original GPU card to each pass; drop 1 pass from seed 2000 (card 1) and
    # 1 D-055 pass (forcing D-055 to card 1 for a clean non-default pin check) so fresh balancing
    # would wrongly put both on card 0.
    pass_to_gpu = {
        MG._pass_key(p): ("1" if p.is_d055 else g) for g, ps in orig_lanes.items() for p in ps
    }
    missing_s2000 = next(p for p in all_passes if not p.is_d055 and p.seed == 2000)
    missing_d055 = next(p for p in all_passes if p.is_d055)
    assert pass_to_gpu[MG._pass_key(missing_s2000)] == "1"
    assert pass_to_gpu[MG._pass_key(missing_d055)] == "1"

    kept_passes = [p for p in all_passes if p not in (missing_s2000, missing_d055)]
    done_rows = [
        {**r, "gpu": pass_to_gpu[MG._pass_key(p)]}
        for p, r in zip(kept_passes, _gen_rows(kept_passes), strict=True)
    ]
    done_scores = [
        {"gen_run": r["gen_run"], "score_run": f"s-{r['gen_run']}", "result": "done"}
        for r in done_rows
    ]

    # Direct lanes() check (N-M1): pinned seed 2000 & D-055 stay on card 1; missing card 1 refuses
    pinned_s, pinned_d = MG._pinned_cards(done_rows)
    assert pinned_s[2000] == "1" and pinned_d == "1"
    pinned_lanes = MG.lanes(
        [missing_s2000, missing_d055], ["0", "1"], pinned_seeds=pinned_s, pinned_d055=pinned_d
    )
    assert list(pinned_lanes) == ["1"] and len(pinned_lanes["1"]) == 2
    with pytest.raises(MG.MainGenError, match="D-073 card affinity"):
        MG.lanes([missing_s2000, missing_d055], ["0"], pinned_seeds=pinned_s, pinned_d055=pinned_d)

    prev_dir = tree / "analysis" / "main-mgent-20261202-010010"
    prev_dir.mkdir(parents=True)
    _json(
        prev_dir / "main_gen_result.json",
        {
            "stage": "T",
            "code": "a" * 40,
            "f6_tag": "a" * 40,
            "v_from": v_dir.name,
            "donor_map": dm_id,
            "models": real_models,
            "d055_model": d055,
            "gens": done_rows,
            "scores": done_scores,
            "probe_run": "main-probe-done",
        },
    )
    runs.set_status(prev_dir, "failed: OOM")

    # N-M1 end-to-end: --fill-from with --gpus 0 refuses before generate_all
    gen_seen_lanes: list[dict[str, list[MG.Pass]]] = []

    def fake_gen(passes, root, gpus, logs, sink, *, pinned_seeds=None, pinned_d055=None):  # noqa: ARG001
        plan = MG.lanes(passes, gpus, pinned_seeds=pinned_seeds, pinned_d055=pinned_d055)
        gen_seen_lanes.append(plan)
        for gpu, ps in plan.items():
            for i, p in enumerate(ps):
                sink.append(
                    {
                        **MG.asdict(p),
                        "gpu": gpu,
                        "gen_run": f"g-fill-{gpu}-{i}",
                        "result": "done",
                        "n": 320,
                        "cap_hits": 0,
                        "empty": 0,
                    }
                )
        return sink

    monkeypatch.setattr(MG, "generate_all", fake_gen)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                gpus=["0"],
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev_dir.name,
                no_score=True,
                no_push=True,
            ),
        )
        == 1
    )
    assert gen_seen_lanes == []
    _t.sleep(1.1)

    # N-m2: different commit refuses without --allow-code-change
    monkeypatch.setattr(runs, "pin_code", lambda _repo=None: "b" * 40)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev_dir.name,
                no_score=True,
                no_push=True,
            ),
        )
        == 1
    )
    bad_code_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "mixed-commit generation passes" in runs.read_status(bad_code_dir)
    _t.sleep(1.1)

    # N-M1 + N-m1 + N-m2: --fill-from --no-score --allow-code-change pins card 1 & keeps 78 scores
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                gpus=["0", "1"],
                f6_tag="a" * 40,
                v_from=v_dir.name,
                fill_from=prev_dir.name,
                no_score=True,
                allow_code_change=True,
                no_push=True,
            ),
        )
        == 0
    )
    assert len(gen_seen_lanes) == 1 and list(gen_seen_lanes[0]) == ["1"]
    fill_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    fill_rec = json.loads((fill_dir / "main_gen_result.json").read_text("utf-8"))
    assert fill_rec["no_score"] is True
    assert len(fill_rec["scores"]) == len(done_scores)
    assert fill_rec["carried_code"] == "a" * 40 and fill_rec["code_change_allowed"] is True
    assert "WARNING — --allow-code-change" in MG.report(fill_rec)
    _t.sleep(1.1)

    # N-m1 continuation: --score-from fill_dir scores ONLY the 2 newly filled passes
    scored_batches: list[tuple[list[str], int]] = []

    def fake_score(ids, root, gpus, logs, work, sink, cache_from=(), *, parallel_cards=False):
        _ = (root, gpus, logs, work, parallel_cards)
        scored_batches.append((list(ids), len(cache_from)))
        for g in ids:
            sink.append({"gen_run": g, "score_run": f"s-{g}", "result": "done"})
        return sink

    monkeypatch.setattr(MG, "score_all", fake_score)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                score_from=fill_dir.name,
                no_push=True,
            ),
        )
        == 0
    )
    assert len(scored_batches) == 1
    assert len(scored_batches[0][0]) == 2 and scored_batches[0][1] == len(done_scores)
    done_t_dir = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    done_t_rec = json.loads((done_t_dir / "main_gen_result.json").read_text("utf-8"))

    # N-m3: select_score_runs completeness, e5->pick fallback, repeat exclusion, view validation
    e5_runs = MG.select_score_runs(done_t_rec, view="e5")
    # 5 seeds x (A1 real/no_image + Bt no_image) x 2 slices = 30 runs (pick fallback where pick==e5)
    assert len(e5_runs) == 30
    with pytest.raises(MG.MainGenError, match="view must be"):
        MG.select_score_runs(done_t_rec, view=None)  # type: ignore[arg-type]
    with pytest.raises(MG.MainGenError, match="incomplete"):
        MG.select_score_runs({**done_t_rec, "missing_gens": ["one pass"]})
    # Repeat pass in V record is excluded from pick selection
    v_rec_with_rep = {
        "stage": "V",
        "gens": [
            {
                "arm": "A1",
                "seed": 1000,
                "slice": "V",
                "condition": "real",
                "repeat": None,
                "view": "pick",
                "gen_run": "g1",
                "result": "done",
            },
            {
                "arm": "A1",
                "seed": 1000,
                "slice": "V",
                "condition": "real",
                "repeat": 2,
                "view": "pick",
                "gen_run": "g1-r2",
                "result": "done",
            },
        ],
        "scores": [
            {"gen_run": "g1", "score_run": "s1", "result": "done"},
            {"gen_run": "g1-r2", "score_run": "s1-r2", "result": "done"},
        ],
    }
    assert MG.select_score_runs(v_rec_with_rep, view="pick") == ["s1"]

    # N-n1 & N-n3: legacy waiver-less Stage-T record and V/T model-signature drift both refused
    legacy_dir = tree / "analysis" / "main-mgent-20261202-010011"
    legacy_dir.mkdir(parents=True)
    _json(
        legacy_dir / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": "a" * 40,
            "v_from": v_dir.name,
            "donor_map": dm_id,
            "models": real_models,
            "gens": done_rows,
        },
    )
    runs.set_status(legacy_dir, "failed: legacy")
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                score_from=legacy_dir.name,
                no_push=True,
            ),
        )
        == 1
    )
    leg_out = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "no D-055 model and no d055_waived" in runs.read_status(leg_out)

    drift_dir = tree / "analysis" / "main-mgent-20261202-010012"
    drift_dir.mkdir(parents=True)
    drifted_models = [
        {**m, "checkpoint": "checkpoint-10"} if (m["arm"], m["seed"]) == ("A1", 1000) else m
        for m in real_models
    ]
    _json(
        drift_dir / "main_gen_result.json",
        {
            "stage": "T",
            "f6_tag": "a" * 40,
            "v_from": v_dir.name,
            "donor_map": dm_id,
            "models": drifted_models,
            "d055_model": d055,
            "gens": done_rows,
        },
    )
    runs.set_status(drift_dir, "failed: drift")
    _t.sleep(1.1)
    assert (
        MG.main_gen_job(
            cfgs,
            tree,
            _ns(
                stage="T",
                f6_tag="a" * 40,
                v_from=v_dir.name,
                score_from=drift_dir.name,
                no_push=True,
            ),
        )
        == 1
    )
    drift_out = sorted((tree / "analysis").glob("main-mgent-*"))[-1]
    assert "carried models differ from --v-from" in runs.read_status(drift_out)


def test_score_keys_cover_every_key_the_score_job_reads() -> None:
    import re

    repo = Path(MG.__file__).resolve().parents[2]
    found = set()
    for f in [repo / "score" / "score.py", *(repo / "score" / "vlsft_score").glob("*.py")]:
        found |= set(re.findall(r'get\(\s*"(scoring\.[a-z0-9_.]+)"', f.read_text("utf-8")))
    score_py = (repo / "score" / "score.py").read_text("utf-8")  # _check_implemented reads these
    start = score_py.index("IMPLEMENTED = {")
    table = score_py[start : score_py.index("\n}\n", start)]
    impl = set(re.findall(r'"(scoring\.[a-z0-9_.]+)"\s*:', table))
    assert "scoring.parallel_cards" in impl and "scoring.radgraph.entity_f1" in impl
    found |= impl
    assert found and found <= set(MG.SCORE_KEYS), sorted(found - set(MG.SCORE_KEYS))


def test_scoring_refuses_up_front_while_a_score_key_is_not_final(cfgs) -> None:
    from vlsft.config import Leaf

    cfg = cfgs["A1"]
    for k in MG.SCORE_KEYS:  # all final: passes
        leaf = cfg.leaf(k)
        if leaf is not None and not leaf.is_final:
            cfg.entries[k] = Leaf(
                **{**leaf.as_dict(), "key": k, "status": "decided", "decision": "D-999"}
            )
    MG.check_score_keys(cfg)
    leaf = cfg.leaf("scoring.green.none_pattern")
    cfg.entries[leaf.key] = Leaf(
        **{**leaf.as_dict(), "key": leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(SystemExit, match=r"none_pattern \(candidate\).*--no-score"):
        MG.check_score_keys(cfg)


def test_main_stage_config_reads_only_decided_keys_in_picking(tree: Path, cfgs) -> None:
    MG.pick_models(cfgs, tree)
    for cfg in cfgs.values():
        assert all(cfg.leaf(k) is None or cfg.leaf(k).is_final for k in cfg.keys_read)


# ----- train_env: a tiny generation at stage main (CI and server only) -----


@pytest.fixture
def tiny_cases(tmp_path: Path) -> list[Any]:
    pytest.importorskip("PIL")
    from fixtures import synth
    from vlsft.data import cohort, source

    rows = [
        synth.row(uid, f"Finding {uid}: heart size normal, lungs clear.", f"Impression {uid}.")
        for uid in range(1, 13)
    ]
    sums = synth.write_shards(rows, tmp_path / "shards")
    return cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases


@pytest.mark.train_env
def test_main_stage_generation_reads_only_decided_keys(tmp_path, hf_assets, tiny_cases):
    """D-262: a generation job at stage main refuses while ``generation.max_new_tokens`` is
    ``candidate``; with that one key decided it runs and every key it read is final (so
    ``prompt.image_only_user_text`` is not needed by main-run generation)."""
    torch = pytest.importorskip("torch")
    import conftest
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft.config import Leaf, NotFinalError, override
    from vlsft.train import job_config, train_job

    (tmp_path / "runs").mkdir(exist_ok=True)
    cfg = load_cfg("A1", "main", False)
    for key, value in (("train.per_device_batch", 2), ("train.num_workers", 0)):
        override(cfg, key, value, "tiny CPU test")
    model_dir = hf_assets(conftest.TINY)
    folder, _, _ = train_job(
        cfg,
        tmp_path,
        "A1",
        1000,
        phase="main",
        stage="train",
        variant="tiny",
        model_dir=model_dir,
        train_cases=tiny_cases[:8],
        eval_cases=tiny_cases[8:10],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": 4, "save_steps": 2, "max_steps": 4},
        report_to=[],
        device="cpu",
        dtype=torch.float32,
    )
    jcfg, root, arm, seed, meta = job_config(folder)
    assert (jcfg.pilot, jcfg.peek("run.stage")) == (False, "main")
    ckpt = folder / "checkpoints" / "checkpoint-4"
    model, info = M.load_trained(model_dir, ckpt, jcfg, torch.float32, "cpu")
    proc = M.load_processor(model_dir, jcfg)
    kw = {
        "arm": arm,
        "seed": seed,
        "phase": meta["phase"],
        "model": model,
        "proc": proc,
        "cases": tiny_cases[8:10],
        "slice_": "V",
        "condition": "real",
        "variant": "img-c4",
        "inputs": {"synthetic": "0" * 64},
        "parent_run": folder.name,
        "checkpoint": "checkpoint-4",
        "device": "cpu",
        "extra": info,
    }
    leaf = jcfg.leaf("generation.max_new_tokens")
    assert (leaf.status, leaf.decision, leaf.value) == ("decided", "D-271", 128)
    # the guard: were it still candidate, the job would refuse on reading it (D-262)
    jcfg.entries[leaf.key] = Leaf(
        **{**leaf.as_dict(), "key": leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(NotFinalError, match=r"generation\.max_new_tokens"):
        G.gen_job(jcfg, root, **kw)
    jcfg.entries[leaf.key] = leaf  # D-271
    override(jcfg, "generation.max_new_tokens", 8, "tiny CPU test")
    gen_folder, rows = G.gen_job(jcfg, root, **kw)
    assert gen_folder.name.startswith("main-gen-A1-s1000-img-c4-") and len(rows) == 2
    assert all(jcfg.leaf(k) is None or jcfg.leaf(k).is_final for k in jcfg.keys_read)
    assert "prompt.image_only_user_text" not in jcfg.keys_read


def test_stage_t_seeds_cache_from_stage_v_pair_caches(tree: Path) -> None:
    """BUG-FIR-18: Stage T seeds score_all(cache_from=...) with on-disk done Stage-V caches."""
    s_done = tree / "runs" / "main-score-A1-s1000-all-20261209-234318-23a1f6"
    s_done.mkdir(parents=True)
    (s_done / "STATUS").write_text("done\n", encoding="utf-8")
    (s_done / "pair_cache.jsonl").write_text('{"header": {}}\n', encoding="utf-8")

    s_nocache = tree / "runs" / "main-score-A1-s2000-all-20261209-234319-23a1f6"
    s_nocache.mkdir(parents=True)
    (s_nocache / "STATUS").write_text("done\n", encoding="utf-8")

    s_failed = tree / "runs" / "main-score-A1-s3000-all-20261209-234320-23a1f6"
    s_failed.mkdir(parents=True)
    (s_failed / "STATUS").write_text("failed: boom\n", encoding="utf-8")
    (s_failed / "pair_cache.jsonl").write_text('{"header": {}}\n', encoding="utf-8")

    v_rec = {
        "scores": [
            {"score_run": s_done.name, "result": "done"},
            {"score_run": s_done.name, "result": "done"},  # deduplicated
            {"score_run": s_nocache.name, "result": "done"},  # no pair_cache.jsonl
            {"score_run": s_failed.name, "result": "done"},  # STATUS != done
            {"score_run": "main-score-missing", "result": "failed"},
        ]
    }
    assert MG._seed_v_caches(tree, v_rec) == [s_done.name]
    assert MG._seed_v_caches(tree, None) == []
