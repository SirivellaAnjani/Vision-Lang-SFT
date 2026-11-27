"""D-111 ceiling read (report-only since D-218; track m6): held / not held on synthetic P7 runs,
D-112's missing seed-8000 run, the refusals. Light (no torch); fixtures from ``test_p7_glue``."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from test_p7_glue import make_nll, make_split, make_train
from vlsft import ceiling_read, runs
from vlsft.train import load_cfg

CHOSEN = 1.0e-4
FALLING = {0: 2.0, 2: 1.9, 4: 1.5, 6: 1.2, 8: 0.9}  # lowest at the final checkpoint (e2)
TURNING = {0: 2.0, 2: 1.9, 4: 1.2, 6: 1.0, 8: 1.1}  # lowest at e1.5


def p7_result(root: Path, *, outcome: str = "decided", final: bool = True) -> str:
    pid = "pilot-p7btcos-20261126-000000"
    folder = root / "analysis" / pid
    folder.mkdir(parents=True)
    res = {"arm": "Bt", "sched": "cosine", "phase": "pilot", "outcome": outcome, "final": final}
    res["chosen_lr"] = CHOSEN if outcome == "decided" else None
    (folder / "p7_result.json").write_text(json.dumps(res), encoding="utf-8")
    runs.set_status(folder, runs.DONE)
    return pid


def setup(root: Path, curves: dict[int, dict[int, float]], *, seed8000_lr: float = CHOSEN) -> None:
    rng = random.Random(0)
    n = 1
    for lr in (5.0e-5, CHOSEN):  # seed 9000: two LRs, only the chosen one is read
        t = make_train(root, lr, n=n, seed=9000)
        make_nll(root, t, curves[9000], rng=rng)
        n += 1
    t = make_train(root, seed8000_lr, n=n, seed=8000)
    make_nll(root, t, curves[8000], rng=rng)


def job(root: Path, pid: str) -> tuple[Path, dict[str, Any]]:
    split = make_split()
    return ceiling_read.ceiling_job(load_cfg("Bt"), root, p7_id=pid, split=split, split_sha="x")


def test_condition_held_when_both_seeds_still_fall_at_the_final_checkpoint(tmp_path: Path) -> None:
    pid = p7_result(tmp_path)
    setup(tmp_path, {9000: FALLING, 8000: FALLING})
    folder, res = job(tmp_path, pid)
    assert res["outcome"] == "condition_held" and res["report_only"] == "D-218"
    assert res["ceiling_epoch"] == 2.0 and res["comparator_epoch"] == 1.0
    assert all(c["a"] and c["b"] for c in res["per_seed"].values())
    assert set(res["per_seed"]) == {"9000", "8000"}
    assert "item6_inputs" not in res and "REPORT ONLY (D-218)" in ceiling_read.box(res)
    assert runs.read_status(folder) == runs.DONE
    assert pid in (folder / "SOURCES").read_text(encoding="utf-8")
    on_disk = json.loads((folder / "ceiling_result.json").read_text(encoding="utf-8"))
    assert on_disk["outcome"] == "condition_held"


def test_one_seed_turning_up_means_no_fire(tmp_path: Path) -> None:
    pid = p7_result(tmp_path)
    setup(tmp_path, {9000: FALLING, 8000: TURNING})
    _, res = job(tmp_path, pid)
    assert res["outcome"] == "condition_not_held"
    assert res["per_seed"]["8000"]["best_epoch"] == 1.5 and not res["per_seed"]["8000"]["a"]


def test_missing_seed8000_run_at_the_chosen_lr_prints_its_launch_line(tmp_path: Path) -> None:
    pid = p7_result(tmp_path)
    setup(tmp_path, {9000: FALLING, 8000: FALLING}, seed8000_lr=5.0e-5)
    _, res = job(tmp_path, pid)
    assert res["outcome"] == "needs_seed8000_run"
    line = res["launch_line"]
    assert "--seed 8000" in line and "--lrs 0.0001" in line
    assert "UV_PROJECT_ENVIRONMENT=/opt/dlproject/envs/train" in line and " python -m" not in line
    assert line.startswith("cd ") and "uv run --project" in line
    assert ceiling_read.EXIT[res["outcome"]] == 2


def test_refuses_an_undecided_p7(tmp_path: Path) -> None:
    pid = p7_result(tmp_path, outcome="needs_decision")
    setup(tmp_path, {9000: FALLING, 8000: FALLING})
    with pytest.raises(ceiling_read.CeilingReadError, match="chosen LR only"):
        job(tmp_path, pid)


def test_not_final_p7_is_stamped(tmp_path: Path) -> None:
    pid = p7_result(tmp_path, final=False)
    setup(tmp_path, {9000: FALLING, 8000: FALLING})
    _, res = job(tmp_path, pid)
    assert res["final"] is False
    assert "NOT FINAL" in ceiling_read.box(res)
