"""Stall watchdog for long server steps (CLAUDE.md rule 36; track p2-scoring, 2026-11-30).

The first P2 hung for 55 min on an NFS file lock and nobody knew until the user asked. Every long
step therefore runs under a watchdog that, at a fixed interval:
- prints a status line (step, elapsed time, CPU seconds used by the step's process tree);
- treats "no CPU progress" as the stall signal: a process blocked on a lock or a dead network call
  uses no CPU, while real work (hashing, model loads, GPU kernel launches) does [inferred];
- warns after ``warn_s`` with a diagnosis (process states, kernel wait channels, open ``.lock``
  files), and after ``kill_s`` stops the step's whole process group and raises ``StallError``.

Linux only for the probes (``/proc``); elsewhere the probe returns None and nothing is judged.

    rc, secs = run_watched(cmd, env=env, log_file=log, cwd=cwd, label="shell tests")
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

WARN_S = 600.0  # 10 min with no CPU progress: warn, with a diagnosis
KILL_S = 1800.0  # 30 min: stop the step (a lock on NFS never returns, D-173)
POLL_S = 30.0
STATUS_S = 300.0  # a status line every 5 min, so the screen shows the step is alive
MIN_PROGRESS_S = 1.0  # CPU seconds that count as progress since the last progress point
KILL_WAIT_S = 60.0  # how long to wait for a stopped process to exit


class StallError(RuntimeError):
    """A watched step made no CPU progress for ``kill_s`` and was stopped."""


class Stall:
    """Pure stall logic: feed it (cpu_seconds, now); it says "ok", "warn" or "kill"."""

    def __init__(self, warn_s: float = WARN_S, kill_s: float = KILL_S) -> None:
        self.warn_s, self.kill_s = warn_s, kill_s
        self.last_cpu: float | None = None
        self.last_change = 0.0
        self.warned = False

    def update(self, cpu: float | None, now: float) -> str:
        if cpu is None:  # no probe on this system: never judged
            return "ok"
        # A fall means a child exited (review M2): that is activity, so re-baseline there.
        if self.last_cpu is None or cpu >= self.last_cpu + MIN_PROGRESS_S or cpu < self.last_cpu:
            self.last_cpu, self.last_change, self.warned = cpu, now, False
            return "ok"
        idle = now - self.last_change
        if idle >= self.kill_s:
            return "kill"
        if idle >= self.warn_s and not self.warned:
            self.warned = True
            return "warn"
        return "ok"

    def idle_s(self, now: float) -> float:
        return 0.0 if self.last_cpu is None else now - self.last_change


def _tree(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """``pid`` and all its descendants, from ``/proc/*/stat`` (field 4 is the parent PID)."""
    parents: dict[int, int] = {}
    for d in proc.glob("[0-9]*"):
        try:
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
            parents[int(d.name)] = int(fields[1])
        except (OSError, IndexError, ValueError):
            continue
    out, seen, todo = [], set(), [pid]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
        todo += [c for c, pp in parents.items() if pp == p and c not in seen]
    return out


def tree_cpu_seconds(pid: int, proc: Path = Path("/proc")) -> float | None:
    """CPU seconds of ``pid``'s process tree, reaped children included; None without ``/proc``.

    Per process: utime + stime (fields 14, 15) + cutime + cstime (16, 17, its waited-for
    children). A live process counts in its own entry, a reaped one in its parent's.
    """
    if not proc.is_dir():
        return None
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    total = 0
    for p in _tree(pid, proc):
        try:
            fields = (proc / str(p) / "stat").read_text().rsplit(")", 1)[1].split()
            total += sum(int(x) for x in fields[11:15])  # utime, stime, cutime, cstime
        except (OSError, IndexError, ValueError):
            continue
    return total / tick


def diagnose(pid: int, proc: Path = Path("/proc")) -> str:
    """Process states, kernel wait channels and open lock files of ``pid``'s tree."""
    if not proc.is_dir():
        return "no /proc: no diagnosis"
    lines = []
    for p in _tree(pid, proc):
        base = proc / str(p)
        try:
            cmd = (
                (base / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode("utf-8", errors="replace")[:100]
            )
            state = next(
                (x.split(":", 1)[1].strip() for x in (base / "status").read_text().splitlines()
                 if x.startswith("State:")),
                "?",
            )  # fmt: skip
            waits_set: set[str] = set()
            for t in (base / "task").iterdir():
                try:
                    waits_set.add((t / "wchan").read_text().strip() or "-")
                except OSError:
                    continue
            locks_set: set[str] = set()
            for f in (base / "fd").iterdir():
                try:
                    target = str(f.readlink())
                except OSError:
                    continue
                if target.endswith(".lock"):
                    locks_set.add(target)
        except OSError:
            continue
        lines.append(
            f"pid {p} [{state}] waits {sorted(waits_set)} locks {sorted(locks_set)}: {cmd}"
        )
    return "\n".join(lines) or "process gone"


def _stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # the whole group: uv, pytest, python children
    except (AttributeError, OSError):
        proc.kill()


def run_watched(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    cwd: Path,
    label: str,
    say: Callable[[str], None],
    warn_s: float = WARN_S,
    kill_s: float = KILL_S,
    poll_s: float = POLL_S,
    status_s: float = STATUS_S,
    cpu_probe: Callable[[int], float | None] = tree_cpu_seconds,
    diag: Callable[[int], str] = diagnose,
) -> tuple[int, float]:
    """Run one step with its output on screen and in ``log_file``, under the stall watchdog.

    Returns (exit code, seconds); raises ``StallError`` after stopping a stalled step. On any
    other exception (Ctrl-C, a closed window) the step is stopped too, never left running in its
    own session holding the GPU (review M1). SIGHUP/SIGTERM reach this only if the caller turns
    them into an exception (``vlsft.p2.main`` does).
    """
    say(f"run [{label}]: {' '.join(cmd[:12])}{' ...' if len(cmd) > 12 else ''}")
    start = time.perf_counter()
    stall = Stall(warn_s, kill_s)
    fh_lock = threading.Lock()
    with log_file.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            list(cmd),
            cwd=cwd,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group, so a stop reaches every child
        )

        def pump() -> None:
            assert proc.stdout is not None
            stdout_ok = True
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace")
                if stdout_ok:
                    try:
                        sys.stdout.write(line)
                    except OSError:
                        stdout_ok = False
                with fh_lock:
                    if not fh.closed:
                        fh.write(line)
                        fh.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        last_status = start
        try:
            while True:
                try:
                    rc = proc.wait(timeout=poll_s)  # sleeps; never spins once output ends
                    if rc:
                        _stop(proc)  # R4: no child of a failed step may live on
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.perf_counter()
                cpu = cpu_probe(proc.pid)
                verdict = stall.update(cpu, now)
                if now - last_status >= status_s:
                    last_status = now
                    shown = "n/a" if cpu is None else f"{cpu:.0f}"
                    say(
                        f"[{label}] still running: {(now - start) / 60:.0f} min, CPU {shown} s, "
                        f"no CPU progress for {stall.idle_s(now) / 60:.0f} min"
                    )
                if verdict == "warn":
                    say(
                        f"STALL WARNING [{label}]: no CPU progress for {warn_s / 60:.0f} min; "
                        f"stopped at {kill_s / 60:.0f} min if it stays so.\n{diag(proc.pid)}"
                    )
                elif verdict == "kill":
                    info = diag(proc.pid)
                    _stop(proc)
                    try:
                        proc.wait(timeout=KILL_WAIT_S)
                    except subprocess.TimeoutExpired:
                        info += "\n(the stopped process had not exited after the kill wait)"
                    reader.join(timeout=5)
                    msg = f"[{label}] no CPU progress for {kill_s / 60:.0f} min; stopped.\n{info}"
                    with fh_lock:
                        fh.write(f"\n=== STALLED: {msg}\n")
                        fh.flush()
                    say(f"STALLED {msg}")
                    raise StallError(msg)
        except BaseException:
            if proc.poll() is None:
                _stop(proc)
                try:
                    proc.wait(timeout=KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass  # keep the original exception (StallError, Ctrl-C), re-check R2
            reader.join(timeout=5)
            raise
        reader.join(timeout=30)
        if reader.is_alive():
            # Leader exited 0, but a surviving grandchild still holds stdout open: reap the group.
            _stop(proc)
            reader.join(timeout=5)
    return rc, time.perf_counter() - start
