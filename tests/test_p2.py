"""P2 driver (vlsft.p2; track p2-scoring): run choice, the scoring chain, the report. Light.

The real steps (shell tests, scoring) need envs/score and a GPU; here ``run_logged`` is faked
and each fake scoring job writes the files a real one writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from vlsft import p2

GEN = "pilot-gen-Bt-s9000-lr2e-4-m{}-20261126-0350{:02d}-cfe128"


def _gen(runs: Path, name: str, status: str = "done") -> None:
    d = runs / name
    d.mkdir(parents=True)
    (d / "STATUS").write_text(status + "\n", encoding="utf-8")
    (d / "generations.jsonl").write_text("{}\n", encoding="utf-8")


def test_select_orders_by_checkpoint_within_a_prefix_and_keeps_prefix_order(tmp_path) -> None:
    runs = tmp_path / "runs"
    for i, step in enumerate([600, 60, 120]):
        _gen(runs, GEN.format(step, i))
    _gen(runs, "pilot-gen-Bt-s9000-lr2e-4-const-m60-20261126-040000-cfe128")  # other schedule
    _gen(runs, GEN.format(180, 9), status="running")  # not done: left out
    _gen(runs, "pilot-gen-A1-s9000-base-p1-20261125-080515-cab9d3")
    got = p2.select_runs(runs, ["pilot-gen-A1-s9000-base-p1-", "pilot-gen-Bt-s9000-lr2e-4-m"])
    assert got == [
        "pilot-gen-A1-s9000-base-p1-20261125-080515-cab9d3",
        GEN.format(60, 1),
        GEN.format(120, 2),
        GEN.format(600, 0),
    ]


def test_select_refuses_empty_overlapping_and_non_generation_prefixes(tmp_path) -> None:
    runs = tmp_path / "runs"
    _gen(runs, GEN.format(60, 1))
    with pytest.raises(p2.P2Error, match="no done generation run"):
        p2.select_runs(runs, ["pilot-gen-A1-"])
    with pytest.raises(p2.P2Error, match="two prefixes"):
        p2.select_runs(runs, ["pilot-gen-Bt-s9000-", "pilot-gen-Bt-s9000-lr2e-4-m"])
    with pytest.raises(p2.P2Error, match="not a generation-run prefix"):
        p2.select_runs(runs, ["pilot-train-Bt-"])


def test_score_cmd_pins_the_card_and_reads_earlier_caches() -> None:
    first = p2.score_cmd("g1", [], Path("o.txt"), "1")
    assert first[first.index("--device") + 1] == "cuda:1"
    assert "--cache-from" not in first
    assert first.index("--out-file") < first.index("gen")  # a top-level option of score.py
    later = p2.score_cmd("g3", ["s1", "s2"], Path("o.txt"), "0")
    assert later[later.index("--cache-from") :] == ["--cache-from", "s1", "s2"]
    assert later[later.index("--runs") + 1] == "g3"


def test_score_env_is_offline_on_local_env_and_scorer_folders() -> None:
    env = p2.score_env(Path("/srv"), "1")
    assert env["UV_PROJECT_ENVIRONMENT"] == "/opt/dlproject/envs/score"
    assert env["HF_HUB_OFFLINE"] == "1" and env["VLSFT_REQUIRE_SCORERS"] == "1"
    assert env["HF_HUB_CACHE"].replace("\\", "/") == "/srv/models/scorers-v1/hf"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def _fake_score_job(runs: Path, n: int, gen_id: str, pairs: int, cases: int) -> Path:
    job = runs / f"pilot-score-Bt-s9000-all-20261128-00000{n}-abcdef"
    job.mkdir()
    (job / "STATUS").write_text("done\n", encoding="utf-8")
    timing = {
        "green_seconds": 4.0 * pairs,
        "green_pairs_judged": pairs,
        "green_seconds_per_pair": 4.0 if pairs else None,
        "gpu_peak_allocated_gib": 15.0 + n,
        "gpu_peak_reserved_gib": 16.0 + n,
    }
    (job / "results_header.json").write_text(json.dumps({"timing": timing}), encoding="utf-8")
    rows = [
        {"run_id": gen_id, "case_id": str(c), "form": f, "green_sig_status": "ok"}
        for c in range(cases)
        for f in ("stripped", "raw")
    ]
    rows[0]["green_sig_status"] = "parse_failure"
    (job / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    (job / "guards.json").write_text(json.dumps({"cache_stats": {"new": pairs}}), "utf-8")
    return job


def _job_args(**kw) -> argparse.Namespace:
    base = {"select": [], "gpu": "0", "skip_tests": False, "no_push": True}
    return argparse.Namespace(**{**base, **kw})


def test_chain_passes_every_earlier_score_job_and_reports_timing(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    runs = tmp_path / "runs"
    (tmp_path / "analysis").mkdir()
    gens = [GEN.format(step, i) for i, step in enumerate([60, 120, 180])]
    for g in gens:
        _gen(runs, g)
    calls: list[list[str]] = []

    def fake_run(cmd, _env, _log_file, _cwd):
        calls.append(list(cmd))
        if "score.py" in " ".join(cmd):
            n = sum("score.py" in " ".join(c) for c in calls)
            gen_id = cmd[cmd.index("--runs") + 1]
            job = _fake_score_job(runs, n, gen_id, pairs=10 if n == 1 else 2, cases=8)
            Path(cmd[cmd.index("--out-file") + 1]).write_text(str(job) + "\n", "utf-8")
        return 0, 50.0

    monkeypatch.setattr(p2, "run_logged", fake_run)
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    code = p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-s9000-lr2e-4-m"]))
    assert code == 0
    scoring = [c for c in calls if "score.py" in " ".join(c)]
    assert [c[c.index("--runs") + 1] for c in scoring] == gens
    assert "--cache-from" not in scoring[0]
    assert len(scoring[2][scoring[2].index("--cache-from") + 1 :]) == 2  # both earlier jobs
    assert any("pytest" in c and "radeval" in c for c in calls)  # shell tests ran first
    folder = next((tmp_path / "analysis").iterdir())
    assert (folder / "STATUS").read_text().strip() == "done"
    result = json.loads((folder / "p2_result.json").read_text())
    t = result["totals"]
    assert t["green_pairs_judged"] == 14 and t["green_seconds_per_pair"] == pytest.approx(4.0)
    assert t["gpu_peak_reserved_gib_max"] == 19.0 and t["cases"] == 24
    assert result["jobs"][0]["status_counts"]["green_sig_status"] == {
        "ok": 15,
        "parse_failure": 1,
    }
    text = (folder / "p2_summary.txt").read_text()
    assert "GREEN seconds per judged pair: **4.00**" in text and "19.00 GiB" in text
    sources = (folder / "SOURCES").read_text().split()
    assert set(gens) <= set(sources) and len(sources) == 6


def test_failed_shell_tests_stop_before_any_scoring(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    runs = tmp_path / "runs"
    (tmp_path / "analysis").mkdir()
    _gen(runs, GEN.format(60, 1))
    calls: list[list[str]] = []
    monkeypatch.setattr(
        p2, "run_logged", lambda cmd, _env, _lf, _cwd: (calls.append(cmd), (1, 5.0))[1]
    )
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    assert p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-"])) == 1
    assert not any("score.py" in " ".join(c) for c in calls)
    folder = next((tmp_path / "analysis").iterdir())
    assert (folder / "STATUS").read_text().startswith("failed: P2Error: shell tests failed")
    assert "STOPPED" in (folder / "p2_summary.txt").read_text()


def test_report_without_jobs_still_renders() -> None:
    text = p2.report({"shell_tests": "exit 0", "error": "P2Error: boom"})
    assert "STOPPED" in text and "GREEN timing" not in text
