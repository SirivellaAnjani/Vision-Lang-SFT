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
    env = p2.score_env(Path("/srv"), "1", Path("/opt/dlproject/models/scorers-v1"))
    assert env["UV_PROJECT_ENVIRONMENT"] == "/opt/dlproject/envs/score"
    assert env["HF_HUB_OFFLINE"] == "1" and env["VLSFT_REQUIRE_SCORERS"] == "1"
    assert env["HF_HUB_CACHE"].replace("\\", "/") == "/opt/dlproject/models/scorers-v1/hf"
    assert env["VLSFT_SCORERS_DIR"].replace("\\", "/") == "/opt/dlproject/models/scorers-v1"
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


REFCHECK = {
    "n": 1346,
    "radgraph_zero_entity_share": 0.0123,
    "ratescore_zero_share": 0.02,
    "no_relation_share": 0.3,
    "empty_after_strip": 2,
    "partial_units_k": {"counts": {"4": 10}, "min": 0, "median": 4, "max": 30},
    "ratescore_note": "text",
}


def _job_args(**kw) -> argparse.Namespace:
    base = {
        "select": [],
        "gpu": "0",
        "skip_tests": False,
        "skip_refcheck": False,
        "no_push": True,
    }
    return argparse.Namespace(**{**base, **kw})


def test_chain_passes_every_earlier_score_job_and_reports_timing(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    runs = tmp_path / "runs"
    (tmp_path / "analysis").mkdir()
    gens = [GEN.format(step, i) for i, step in enumerate([60, 120, 180])]
    for g in gens:
        _gen(runs, g)
    calls: list[list[str]] = []

    def fake_run(cmd, _env, _log_file, _cwd):
        calls.append(list(cmd))
        if cmd[-1] == "refcheck":
            ref = runs / "pilot-score-refs-s0-refcheck-20261128-000000-abcdef"
            ref.mkdir()
            (ref / "refcheck.json").write_text(json.dumps(REFCHECK), "utf-8")
            Path(cmd[cmd.index("--out-file") + 1]).write_text(str(ref) + "\n", "utf-8")
        elif "gen" in cmd:
            n = sum("gen" in c for c in calls)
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
    assert calls[2][-1] == "refcheck"  # after the shell tests and the offline check
    scoring = [c for c in calls if "gen" in c]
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
    assert "RadGraph-XL zero-entity share: 0.0123" in text and "median 4" in text
    assert result["refcheck_run"].endswith("refcheck-20261128-000000-abcdef")
    sources = (folder / "SOURCES").read_text().split()
    assert set(gens) <= set(sources) and len(sources) == 7  # 3 gen + refcheck + 3 score


def test_failed_shell_tests_stop_before_any_scoring(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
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
    assert not any("gen" in c or "refcheck" in c for c in calls)
    folder = next((tmp_path / "analysis").iterdir())
    assert (folder / "STATUS").read_text().startswith("failed: P2Error: shell tests failed")
    assert "STOPPED" in (folder / "p2_summary.txt").read_text()


def test_report_without_jobs_still_renders() -> None:
    text = p2.report({"shell_tests": "exit 0", "error": "P2Error: boom"})
    assert "STOPPED" in text and "GREEN timing" not in text


def test_failed_refcheck_is_reported_and_the_chain_still_runs(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    runs = tmp_path / "runs"
    (tmp_path / "analysis").mkdir()
    _gen(runs, GEN.format(60, 1))

    def fake_run(cmd, _env, _log_file, _cwd):
        if cmd[-1] == "refcheck":
            return 1, 3.0
        if "gen" in cmd:
            job = _fake_score_job(runs, 1, GEN.format(60, 1), pairs=4, cases=8)
            Path(cmd[cmd.index("--out-file") + 1]).write_text(str(job) + "\n", "utf-8")
        return 0, 5.0

    monkeypatch.setattr(p2, "run_logged", fake_run)
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    assert p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-"])) == 0
    folder = next((tmp_path / "analysis").iterdir())
    text = (folder / "p2_summary.txt").read_text()
    assert "reference check: FAILED (exit 1)" in text and "GREEN seconds per judged pair" in text


def test_prepare_scorers_reads_a_verified_local_copy(tmp_path, monkeypatch) -> None:
    """The first P2 hung on a file lock inside scorers-v1 on NFS: every step reads a local copy,
    made and verified in a watched subprocess (review M3)."""
    from vlsft import frozen

    canonical = tmp_path / "data" / "models" / "scorers-v1"
    (canonical / "radgraph" / "radgraph-xl" / "vocabulary").mkdir(parents=True)
    (canonical / "radgraph" / "radgraph-xl" / "vocabulary" / ".lock").write_text("")
    (canonical / "hf").mkdir()
    (canonical / "hf" / "w.bin").write_bytes(b"weights")
    frozen.write_model_sha256(canonical, canonical.parent / "scorers-v1.sha256")
    local_root = tmp_path / "opt" / "models"
    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, str(local_root))
    log = tmp_path / "copy.log"
    got = p2.prepare_scorers(tmp_path / "data", log, tmp_path)
    assert got == local_root / "scorers-v1" and (got / "hf" / "w.bin").read_bytes() == b"weights"
    assert "verified copy:" in log.read_text()
    assert not [p for p in local_root.iterdir() if p.name.startswith(".")]  # no partial left
    (got / "hf" / "w.bin").write_bytes(b"tampered")
    with pytest.raises(p2.P2Error, match="local scorer copy failed"):
        p2.prepare_scorers(tmp_path / "data", log, tmp_path)  # an existing copy is re-verified
    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, "off")
    assert p2.prepare_scorers(tmp_path / "data", log, tmp_path) == canonical


def test_a_failed_offline_check_stops_p2_before_scoring(tmp_path, monkeypatch) -> None:
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    runs = tmp_path / "runs"
    (tmp_path / "analysis").mkdir()
    _gen(runs, GEN.format(60, 1))
    calls: list[list[str]] = []

    def fake_run(cmd, _env, _log_file, _cwd):
        calls.append(list(cmd))
        return (1, 2.0) if "-c" in cmd else (0, 2.0)  # the offline check fails

    monkeypatch.setattr(p2, "run_logged", fake_run)
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    assert p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-"])) == 1
    assert not any("gen" in c or "refcheck" in c for c in calls)
    folder = next((tmp_path / "analysis").iterdir())
    assert "offline check failed" in (folder / "STATUS").read_text()


def test_a_stalled_scoring_job_folder_is_marked_failed_not_left_running(tmp_path, monkeypatch):
    """Rule 36 / re-check N1: a SIGKILLed score job can't mark itself; a `running` folder would
    block the guarded pull (runbook F1) and the push for good."""
    from vlsft import runs, watchdog

    job = tmp_path / "runs" / "pilot-score-Bt-s9000-all-20261130-230000-abcdef"
    done = tmp_path / "runs" / "pilot-score-Bt-s9000-all-20261130-220000-abcdef"

    def stalled_step(*_args, env, **_kw):
        job.mkdir(parents=True)
        (job / "STATUS").write_text("running\n")
        Path(env[p2.ANNOUNCE_ENV]).write_text(str(job) + "\n")
        raise watchdog.StallError("no CPU progress")

    monkeypatch.setattr(watchdog, "run_watched", stalled_step)
    with pytest.raises(watchdog.StallError):
        p2.run_logged(["score.py"], {}, tmp_path / "scoring.log", tmp_path)
    assert runs.read_status(job).startswith("failed: stalled")
    done.mkdir(parents=True)
    (done / "STATUS").write_text("done\n")
    note = tmp_path / "a.txt"
    note.write_text(str(done) + "\n")
    assert (
        p2.mark_stopped(note, "x") is None and runs.read_status(done) == "done"
    )  # never rewritten
    assert p2.mark_stopped(tmp_path / "missing.txt", "x") is None


def test_a_ctrl_c_during_scoring_also_marks_the_folder_failed(tmp_path, monkeypatch) -> None:
    """Re-check F12: run_watched stops the step on any exception; its folder must not stay
    `running` either."""
    from vlsft import runs, watchdog

    job = tmp_path / "runs" / "pilot-score-Bt-s9000-all-20261130-231000-abcdef"

    def interrupted(*_args, env, **_kw):
        job.mkdir(parents=True)
        (job / "STATUS").write_text("running\n")
        Path(env[p2.ANNOUNCE_ENV]).write_text(str(job) + "\n")
        raise KeyboardInterrupt

    monkeypatch.setattr(watchdog, "run_watched", interrupted)
    with pytest.raises(KeyboardInterrupt):
        p2.run_logged(["score.py"], {}, tmp_path / "scoring.log", tmp_path)
    assert runs.read_status(job) == "failed: stopped: KeyboardInterrupt in the P2 driver"
    assert job.name in p2.STOPPED_FOLDERS


def test_announce_variable_is_the_same_in_driver_and_score_job() -> None:
    """Re-check F7: two copies of the name, tied together by this test."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "score_job_mod", p2.REPO / "score" / "vlsft_score" / "job.py"
    )
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(p2.REPO / "src"))
    spec.loader.exec_module(mod)
    assert mod.ANNOUNCE_ENV == p2.ANNOUNCE_ENV


def test_failed_status_is_always_one_valid_line() -> None:
    """Re-check C1: a multi-line stall message or an empty interrupt must not leave `running`."""
    import re

    for err in (
        "StallError: [x] no CPU progress; stopped.\npid 1 [D] waits",
        None,
        "",
        "KeyboardInterrupt: ",
    ):
        status = p2.failed_status(err)
        assert re.match(r"^failed: \S.*$", status) and "\n" not in status


def test_p2_folder_is_marked_failed_on_a_real_stall_and_on_ctrl_c(tmp_path, monkeypatch) -> None:
    """Re-check C1: P2's own analysis folder ends failed (report written) on both paths."""
    from vlsft import runs, watchdog
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    for i, exc in enumerate([watchdog.StallError("[t] stopped.\npid 1 [D]"), KeyboardInterrupt()]):
        root = tmp_path / f"r{i}"
        (root / "analysis").mkdir(parents=True)
        _gen(root / "runs", GEN.format(60, 1))

        def boom(*_a, _exc=exc, **_k):
            raise _exc

        monkeypatch.setattr(p2, "run_logged", boom)
        if isinstance(exc, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                p2.p2_job(cfg, root, _job_args(select=["pilot-gen-Bt-"]))
        else:
            assert p2.p2_job(cfg, root, _job_args(select=["pilot-gen-Bt-"])) == 1
        folder = next((root / "analysis").iterdir())
        assert runs.read_status(folder).startswith("failed: ")
        assert (folder / "p2_summary.txt").is_file()


def test_a_step_killed_from_outside_marks_its_folder(tmp_path, monkeypatch) -> None:
    """Re-check J2: a non-zero exit with the folder still `running` (OOM, kill -9) is marked."""
    from vlsft import runs, watchdog

    job = tmp_path / "runs" / "pilot-score-Bt-s9000-all-20261130-232000-abcdef"

    def killed(*_args, env, **_kw):
        job.mkdir(parents=True)
        (job / "STATUS").write_text("running\n")
        Path(env[p2.ANNOUNCE_ENV]).write_text(str(job) + "\n")
        return -9, 1.0

    monkeypatch.setattr(watchdog, "run_watched", killed)
    assert p2.run_logged(["score.py"], {}, tmp_path / "s.log", tmp_path)[0] == -9
    assert runs.read_status(job).startswith("failed: exit -9")


def test_a_second_interrupt_during_cleanup_still_marks_the_folder(tmp_path, monkeypatch) -> None:
    """Re-check R1 (probe B): a KeyboardInterrupt while the report is written still ends with
    STATUS failed, never running."""
    from vlsft import runs
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    (tmp_path / "analysis").mkdir()
    _gen(tmp_path / "runs", GEN.format(60, 1))

    def first(*_a, **_k):
        raise KeyboardInterrupt

    def second(*_a, **_k):
        raise KeyboardInterrupt  # a second Ctrl-C lands while the report is written

    monkeypatch.setattr(p2, "run_logged", first)
    monkeypatch.setattr(p2, "report", second)
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    with pytest.raises(KeyboardInterrupt):
        p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-"]))
    folder = next((tmp_path / "analysis").iterdir())
    assert runs.read_status(folder).startswith("failed: ")


def test_signals_become_system_exit() -> None:
    with pytest.raises(SystemExit, match="signal 15"):
        p2._exit_on_signal(15, None)


def test_a_failed_report_write_on_success_is_never_done_and_signals_come_back(
    tmp_path, monkeypatch
) -> None:
    """Re-check N1: a report-write error after a clean run ends `failed`, not `done`.
    N2: the cleanup's signal ignore is undone afterwards."""
    import signal

    from vlsft import runs
    from vlsft.config import load_config

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    monkeypatch.setattr(p2, "prepare_scorers", lambda root, *_a: root / "local-scorers")
    (tmp_path / "analysis").mkdir()
    _gen(tmp_path / "runs", GEN.format(60, 1))

    def fake_run(cmd, _env, _log_file, _cwd):
        if "gen" in cmd:
            job = _fake_score_job(tmp_path / "runs", 1, GEN.format(60, 1), pairs=4, cases=8)
            Path(cmd[cmd.index("--out-file") + 1]).write_text(str(job) + "\n", "utf-8")
        return 0, 1.0

    def broken_report(_rec):
        raise OSError("disk full")

    monkeypatch.setattr(p2, "run_logged", fake_run)
    monkeypatch.setattr(p2, "report", broken_report)
    cfg = load_config(
        p2.REPO / "configs" / "base.yaml",
        p2.REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(OSError, match="disk full"):
        p2.p2_job(cfg, tmp_path, _job_args(select=["pilot-gen-Bt-"]))
    folder = next((tmp_path / "analysis").iterdir())
    assert runs.read_status(folder).startswith("failed: P2 finished; then the report write failed")
    assert signal.getsignal(signal.SIGINT) == before
