"""Stall watchdog (vlsft.watchdog; CLAUDE.md rule 36): the logic, and a real stalled child."""

from __future__ import annotations

import sys

import pytest

from vlsft import watchdog


def test_stall_logic_warns_once_then_kills_and_resets_on_progress() -> None:
    s = watchdog.Stall(warn_s=10, kill_s=30)
    assert s.update(5.0, 0) == "ok"  # first reading
    assert s.update(5.2, 9) == "ok"  # under 1 CPU-s: no progress, but not yet 10 s
    assert s.update(5.2, 10) == "warn"
    assert s.update(5.2, 20) == "ok"  # warned once only
    assert s.update(5.3, 30) == "kill"
    s = watchdog.Stall(warn_s=10, kill_s=30)
    s.update(5.0, 0)
    assert s.update(9.0, 25) == "ok"  # CPU moved: the clock restarts
    assert s.update(9.0, 34) == "ok" and s.update(9.0, 35) == "warn"
    assert watchdog.Stall().update(None, 1e9) == "ok"  # no probe: never judged


def test_a_finished_step_returns_its_exit_and_logs_output(tmp_path) -> None:
    log = tmp_path / "step.log"
    rc, _ = watchdog.run_watched(
        [sys.executable, "-c", "print('hello'); raise SystemExit(3)"],
        env={"PATH": ""} | dict(__import__("os").environ),
        log_file=log,
        cwd=tmp_path,
        label="t",
        say=lambda _m: None,
        poll_s=0.1,
        cpu_probe=lambda _pid: 1.0,
    )
    assert rc == 3 and "hello" in log.read_text()


def test_a_stalled_step_is_warned_about_then_stopped(tmp_path) -> None:
    said: list[str] = []
    log = tmp_path / "step.log"
    with pytest.raises(watchdog.StallError, match="no CPU progress"):
        watchdog.run_watched(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env=dict(__import__("os").environ),
            log_file=log,
            cwd=tmp_path,
            label="hang",
            say=said.append,
            warn_s=0.3,
            kill_s=0.8,
            poll_s=0.1,
            status_s=0.2,
            cpu_probe=lambda _pid: 2.0,  # a blocked process: CPU never moves
            diag=lambda _pid: "pid 1 [D (disk sleep)] waits ['rpc_wait_bit_killable']",
        )
    assert any(m.startswith("STALL WARNING [hang]") for m in said)
    assert any("still running" in m for m in said)
    assert "STALLED" in log.read_text() and "rpc_wait_bit_killable" in log.read_text()


def test_probes_without_proc_judge_nothing(tmp_path) -> None:
    assert watchdog.tree_cpu_seconds(1, tmp_path / "no-proc") is None
    assert watchdog.diagnose(1, tmp_path / "no-proc") == "no /proc: no diagnosis"


def test_tree_cpu_seconds_sums_the_process_tree(tmp_path) -> None:
    def stat(pid, ppid, ut, st):
        d = tmp_path / str(pid)
        d.mkdir()
        rest = ["S", str(ppid)] + ["0"] * 9 + [str(ut), str(st)] + ["0"] * 5
        (d / "stat").write_text(f"{pid} (python x) " + " ".join(rest))

    stat(10, 1, 300, 100)
    stat(11, 10, 50, 50)
    stat(12, 99, 999, 999)  # not in the tree
    tick = __import__("os").sysconf("SC_CLK_TCK") if hasattr(__import__("os"), "sysconf") else 100
    assert watchdog.tree_cpu_seconds(10, tmp_path) == pytest.approx(500 / tick)


def test_a_falling_cpu_total_rebaselines_instead_of_counting_as_a_stall() -> None:
    """Review M2: a child exiting lowers the live total; that is activity, not a stall."""
    s = watchdog.Stall(warn_s=10, kill_s=30)
    s.update(100.0, 0)
    assert s.update(40.0, 25) == "ok"  # a child exited: re-baselined at 25
    assert s.update(40.0, 34) == "ok" and s.update(40.0, 35) == "warn"


def test_an_interrupt_stops_the_child_instead_of_orphaning_it(tmp_path) -> None:
    """Review M1: Ctrl-C (any exception) in the watcher stops the step's process."""
    import os
    import time

    marker = tmp_path / "alive.txt"
    code = f"import time; time.sleep(2); open({str(marker)!r}, 'w').write('alive')"
    calls = {"n": 0}

    def probe(_pid):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return 1.0

    with pytest.raises(KeyboardInterrupt):
        watchdog.run_watched(
            [sys.executable, "-c", code],
            env=dict(os.environ),
            log_file=tmp_path / "s.log",
            cwd=tmp_path,
            label="ctrl-c",
            say=lambda _m: None,
            poll_s=0.1,
            cpu_probe=probe,
        )
    time.sleep(3)
    assert not marker.exists()  # the child was stopped before it could write


def test_an_interrupt_keeps_its_type_when_the_child_ignores_the_stop(tmp_path, monkeypatch):
    """Re-check R2: if the stopped child is still alive after the kill wait, the original
    exception (here Ctrl-C) still propagates, not TimeoutExpired."""
    import os

    monkeypatch.setattr(watchdog, "_stop", lambda _proc: None)  # the child survives the stop
    monkeypatch.setattr(watchdog, "KILL_WAIT_S", 0.2)
    calls = {"n": 0}

    def probe(_pid):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return 1.0

    with pytest.raises(KeyboardInterrupt):
        watchdog.run_watched(
            [sys.executable, "-c", "import time; time.sleep(3)"],
            env=dict(os.environ),
            log_file=tmp_path / "s.log",
            cwd=tmp_path,
            label="r2",
            say=lambda _m: None,
            poll_s=0.1,
            cpu_probe=probe,
        )
