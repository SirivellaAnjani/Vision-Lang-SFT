"""The one-shot P5 determinism-speed launcher (D-190): plan order, chain stop rule, report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vlsft import p5speed, runs


def test_plan_order_and_gate():
    plan = p5speed.steps_plan("py")
    a1 = [s["name"] for s in plan["1"]]
    assert a1 == [
        "A1 P5 timing, lean (8 steps)",
        "A1 same-seed-twice, lean (gate)",
        "A1 P4",
        "A1 P5, lean",
        "A1 P6",
    ]  # the same-seed pair gates A1's P5 (choice file §8)
    assert [s["name"] for s in plan["0"]] == [
        "Bt P5 timing, lean (8 steps)",
        "Bt same-seed-twice, lean (gate)",
        "A1 P5 timing, hf (8 steps)",
    ]
    timing = plan["0"][2]["cmd"]
    assert timing[:3] == ["py", "-m", "vlsft.pchecks"]
    assert timing[3:] == ["p5", "--arm", "A1", "--det", "hf", "--steps", "8", "--phase", "xdet"]
    assert plan["1"][3]["cmd"][-2:] == ["--det", "lean"]


def _step(name: str, make: str, code: int = 0) -> dict:
    py = f"import os,sys; os.makedirs(os.path.join(sys.argv[1], {make!r})); sys.exit({code})"
    return {"name": name, "cmd": [sys.executable, "-c", py], "prefixes": [make[:6]]}


def test_chain_stops_at_first_failure(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    steps = [_step("one", "aaaaaa-1"), _step("two", "bbbbbb-2", 3), _step("three", "cccccc-3")]
    for s in steps:
        s["cmd"].append(str(runs_dir))
    results: list = []
    p5speed.run_chain("0", steps, runs_dir, tmp_path / "chain_gpu0.txt", results)
    assert [(r["name"], r["exit"], r["folders"]) for r in results] == [
        ("one", 0, ["aaaaaa-1"]),
        ("two", 3, ["bbbbbb-2"]),
    ]
    assert not (runs_dir / "cccccc-3").exists()


def _run(runs_dir: Path, name: str, losses, gnorms, speed=(1.5, 2.0), result=None) -> None:
    d = runs_dir / name
    d.mkdir(parents=True)
    runs.set_status(d, runs.DONE)
    lines = [
        json.dumps({"step": i + 1, "loss": lo, "grad_norm": g})
        for i, (lo, g) in enumerate(zip(losses, gnorms, strict=True))
    ]
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"sec_per_step_median_after_3": speed[0], "sec_per_step_wall": speed[1]}
    (d / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if result:
        (d / "ssdjudge_result.json").write_text(json.dumps(result), encoding="utf-8")


def test_report_has_speeds_verdicts_comparisons_and_tail(tmp_path):
    runs_dir = tmp_path / "runs"
    _run(
        runs_dir,
        "pilot-p5-Bt-s9000-check-20261125-080451-43bd43",
        [2.5, 2.3],
        [9.0, 8.0],
        (36.1, 37.0),
    )
    _run(runs_dir, "pilot-p6-Bt-s9000-check-20261125-115604-f3e231", [2.0], [1.0], (1.9, 2.4))
    _run(
        runs_dir,
        "xdet-p5-Bt-s9000-detlean-t8-20261125-190000-aaaaaa",
        [2.5, 2.3],
        [9.0, 7.5],
        (2.0, 2.2),
    )
    _run(runs_dir, "xdet-p5-A1-s9000-detlean-t8-20261125-190000-bbbbbb", [3.0], [5.0], (9.0, 9.5))
    _run(
        runs_dir,
        "pilot-ssdjudge-A1-s9000-judge-20261125-191000-cccccc",
        [1.0],
        [1.0],
        result={"overall": "FAIL", "criteria": {"identical per-step loss": {"verdict": "FAIL"}}},
    )
    folder = tmp_path / "analysis" / "xdet-p5speed-20261125-185959"
    folder.mkdir(parents=True)
    (folder / "chain_gpu1.txt").write_text("boom: same-seed runs differ\n", encoding="utf-8")
    results = [
        {
            "gpu": "1",
            "name": "A1 P5 timing, lean (8 steps)",
            "exit": 0,
            "minutes": 2.0,
            "folders": ["xdet-p5-A1-s9000-detlean-t8-20261125-190000-bbbbbb"],
        },
        {
            "gpu": "1",
            "name": "A1 same-seed-twice, lean (gate)",
            "exit": 1,
            "minutes": 20.0,
            "folders": ["pilot-ssdjudge-A1-s9000-judge-20261125-191000-cccccc"],
        },
    ]
    text = p5speed.build_report(tmp_path, folder, results, {"code": "15b223b"})
    assert "s/step median-after-3 36.1, wall 37.0" in text  # Bt P5, free number
    assert "s/step median-after-3 1.9, wall 2.4" in text  # Bt P6
    assert "ssdjudge_result.json: overall FAIL; FAIL: ['identical per-step loss']" in text
    assert "step 1: hf (2.5, 9.0)  lean (2.5, 9.0)  EQUAL" in text
    assert "step 2: hf (2.3, 8.0)  lean (2.3, 7.5)  differ" in text  # grad norm differs
    assert "A1: missing (hf)" in text  # A1 hf timing not run
    assert "GPU 1 stopped at 'A1 same-seed-twice, lean (gate)'" in text
    assert "boom: same-seed runs differ" in text


def test_main_refuses_without_bt_p5_pass(tmp_path, capsys):
    (tmp_path / "runs").mkdir()
    (tmp_path / "analysis").mkdir()
    assert p5speed.main(["--server-root", str(tmp_path), "--no-push"]) == 1
    assert "no Bt P5 PASS" in capsys.readouterr().out
    assert not any((tmp_path / "analysis").iterdir())
