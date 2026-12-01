"""P8 as one job (CLAUDE.md rule 12): generate on V -> D-113 gates -> score -> report.

Each stage is still its own job and folder (rule 27); this driver only chains them, stops at the
first failure, and writes one report ``analysis/<ID>/p8_report.md`` (pushed with
``scripts/push_results.sh``, as are the stage folders). A stage that already ran can be re-run
alone with its own command (printed in the report).

1. **Models and checkpoints** (D-141 item 4, D-112): the image arm's chosen-LR runs for seeds 9000
   and 8000 (from the P7 result), each at its own lowest-val-loss half-epoch checkpoint (from its F5
   job), asserted to exist as ``checkpoint-<step>``.
2. **Four V passes** (``vlsft.generate``): each seed with its image (``real``) and without
   (``no_image``), D-145 type (i); plus Bt's seed-9000 pass with ``--bt-p7`` (D-113). With two
   GPUs, one seed per GPU in parallel.
3. **Gates** (``vlsft.p9gates``), read before scoring (D-113, D-114 item 2). An empty-output
   failure stops P8 (hard gate, D-093); an S4 fire is reported and pauses go/no-go for a bug hunt
   at P9 (D-068), but scoring still runs.
4. **Scoring** (``score/score.py gen``) in ``envs/score``: the V spread for D-023's pilot read.

**Extras apart (track p8-guards, 2026-12-01):** the medoid pass (D-149, D-185) and D-086's 1.05
comparison are not P8 stages: ``python -m vlsft.p8extras --p8 <this P8's ID>`` runs them as their
own job on P8's models, so an extra pass that fails never costs P8's primary results (rule 27).

**Stall check (rule 36):** every stage job and push is watched (``run_cmd``): a status line about
every 5 min and a diagnosis after 10 min with no CPU progress; warn only (a stopped generation
job couldn't mark its own folder, so this driver never stops one). SIGHUP/SIGTERM end the driver
like Ctrl-C, so its folder is marked failed.

**D-196 (2026-11-26):** P8 no longer chooses the split (60/10/30 is fixed), so rule S-1 is not a
stage here. ``vlsft.s1`` stays for ablation A20 (report-only) and runs alone on P8's folders.

    python -m vlsft.p8 --p7 <A1 P7 ID> --gpus 0 1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs
from vlsft.config import Config

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p8")
SCORE_ENV = "/opt/dlproject/envs/score"  # D-173 (code/CLAUDE.md)


class P8Error(RuntimeError):
    """A P8 stage failed or its inputs are not clean."""


def failed_status(error: str | None) -> str:
    """A STATUS line ``runs.set_status`` accepts: one line, never an empty reason."""
    text = " ".join(str(error or "").split()) or "interrupted"
    return f"failed: {text[:300]}"


def say(msg: str) -> None:
    print(f"=== {time.strftime('%H:%M:%S')} {msg}", flush=True)
    log.info(msg)


def checkpoint_name(best_epoch: float, steps_per_epoch: int, saved: Sequence[str]) -> str:
    """D-141 item 4: the lowest-val-loss half-epoch checkpoint, which must have been saved."""
    step = best_epoch * steps_per_epoch
    if abs(step - round(step)) > 1e-9:
        raise P8Error(f"best epoch {best_epoch} x {steps_per_epoch} steps is not a whole step")
    name = f"checkpoint-{round(step)}"
    if name not in saved:
        raise P8Error(f"{name} (best epoch {best_epoch}) is not among the saved {sorted(saved)}")
    return name


TRAINED_CONDITIONS = {"A1": ("real", "no_image"), "Bt": ("no_image",)}
RP_COMPARE = 1.05  # D-086: the pre-registered repetition-penalty comparison on V (1.0 primary)


def pick_models(
    cfg: Config,
    root: Path,
    p7_id: str,
    exclude: Sequence[str] = (),
    *,
    arm: str = "A1",
    seeds: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """The arm's chosen-LR runs per seed at their own lowest-val-loss checkpoint (D-141 item 4).
    A1: seeds 9000 and 8000, with and without the image (D-145 type (i)). Bt: seed 9000 in its
    trained condition, for its D-113 gate only (D-145: P8 needs no Bt scores)."""
    from vlsft import model as M
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of

    res = json.loads((root / "analysis" / p7_id / "p7_result.json").read_text("utf-8"))
    if res.get("arm") != arm or res.get("outcome") != "decided":
        raise P8Error(
            f"{p7_id}: P8 needs the {arm} arm's decided P7 (got {res.get('arm')}, "
            f"{res.get('outcome')})"
        )
    lr = float(res["chosen_lr"])
    split = groups_of(M.frozen_split(cfg, root))
    v_uids = [u for u, (s, _) in split.items() if s == "V"]
    out = []
    for seed in seeds or sorted(cfg.get("seeds.pilot"), reverse=True):  # 9000, 8000
        pairs, _ = find_runs(
            root / "runs",
            arm=arm,
            sched=res["sched"],
            seed=seed,
            phase=res["phase"],
            exclude=tuple(exclude),
        )
        hit = [p for p in pairs if float(p.lr) == lr]
        if len(hit) != 1:
            raise P8Error(f"seed {seed}: {len(hit)} finished runs at the chosen LR {lr:g} (D-112)")
        p = hit[0]
        _, _, table, _ = build_runs([p], v_uids, flag_settings(cfg))
        saved = json.loads((p.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
        ckpt = checkpoint_name(table[0]["best_epoch"], int(p.meta["steps_per_epoch"]), saved)
        out.append(
            {
                "arm": arm,
                "conditions": TRAINED_CONDITIONS[arm],
                "seed": seed,
                "train_run": p.train.name,
                "best_epoch": table[0]["best_epoch"],
                "checkpoint": ckpt,
            }
        )
    return out


def run_cmd(
    cmd: list[str], what: str, *, env: Mapping[str, str] | None, log_dir: Path | None = None
) -> int:
    """One stage job, watched for stalls (rule 36, warn only): a status line about every 5 min,
    and after 10 min with no CPU progress in its process tree a warning with ``watchdog``'s
    diagnosis (process states, kernel wait channels, open lock files), on screen and in this
    driver's log. The job stays in the driver's process group and its output on the terminal, so
    Ctrl-C or a closed window reaches it and its own handler marks its run folder (review N1); the
    driver never stops a job, because it could not mark the job's folder. ``log_dir`` is unused
    (kept for callers)."""
    from vlsft import watchdog

    del log_dir
    with _LIVE_LOCK:
        if STOP.is_set():
            raise P8Error(f"{what}: not started, the driver is stopping")
        proc = subprocess.Popen(cmd, cwd=REPO, env=None if env is None else dict(env))
        _LIVE.add(proc)
    stall = watchdog.Stall(watchdog.WARN_S, float("inf"))
    start = last_status = time.monotonic()
    try:
        while True:
            try:
                return proc.wait(timeout=watchdog.POLL_S)
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            cpu = watchdog.tree_cpu_seconds(proc.pid)
            verdict = stall.update(cpu, now)
            if now - last_status >= watchdog.STATUS_S:
                last_status = now
                shown = "n/a" if cpu is None else f"{cpu:.0f}"
                say(
                    f"[{what}] still running: {(now - start) / 60:.0f} min, CPU {shown} s, "
                    f"no CPU progress for {stall.idle_s(now) / 60:.0f} min"
                )
            if verdict == "warn":
                say(
                    f"STALL WARNING [{what}]: no CPU progress for {watchdog.WARN_S / 60:.0f} min "
                    f"(warn only; the step is not stopped).\n{watchdog.diagnose(proc.pid)}"
                )
    except BaseException:
        # Ctrl-C / a signal: the job got the same signal (same process group); give it time
        # to mark its own folder, then make sure it is not left holding a GPU.
        try:
            proc.wait(timeout=watchdog.KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
        raise
    finally:
        with _LIVE_LOCK:
            _LIVE.discard(proc)


def stop_all(wait_s: float = 60.0, grace_s: float | None = None) -> None:
    """Stop every live stage job cleanly: no new job starts; wait up to ``grace_s`` (default
    ``watchdog.KILL_WAIT_S``) for jobs that already received a foreground process-group signal
    to mark their own folder and exit; then send SIGTERM only to survivors (e.g. ``kill <driver>``),
    wait up to ``wait_s``, and kill any still alive (p8-guards recheck3 M1)."""
    from vlsft import watchdog

    STOP.set()
    with _LIVE_LOCK:
        live = list(_LIVE)
    if not live:
        return
    grace = watchdog.KILL_WAIT_S if grace_s is None else grace_s
    deadline = time.monotonic() + max(0.0, grace)
    for proc in live:
        if proc.poll() is not None:
            continue
        rem = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            pass
    survivors = [proc for proc in live if proc.poll() is None]
    for proc in survivors:
        proc.terminate()
    kill_deadline = time.monotonic() + max(0.0, wait_s)
    for proc in survivors:
        if proc.poll() is not None:
            continue
        rem = max(0.0, kill_deadline - time.monotonic())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            proc.kill()


class heartbeat:
    """In-process steps (NFS reads, hashing, bootstrap) watched like a job (rule 36, warn only):
    a thread prints a status line about every 5 min and warns after 10 min with no CPU progress
    in this process."""

    def __init__(self, what: str) -> None:
        import threading

        self.what = what
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        from vlsft import watchdog

        stall = watchdog.Stall(watchdog.WARN_S, float("inf"))
        start = last_status = time.monotonic()
        while not self.stop.wait(watchdog.POLL_S):
            now = time.monotonic()
            cpu = time.process_time()
            verdict = stall.update(cpu, now)
            if now - last_status >= watchdog.STATUS_S:
                last_status = now
                say(
                    f"[{self.what}] still running: {(now - start) / 60:.0f} min, CPU {cpu:.0f} s, "
                    f"no CPU progress for {stall.idle_s(now) / 60:.0f} min"
                )
            if verdict == "warn":
                say(
                    f"STALL WARNING [{self.what}]: no CPU progress for "
                    f"{watchdog.WARN_S / 60:.0f} min (warn only).\n{watchdog.diagnose(os.getpid())}"
                )

    def __enter__(self) -> heartbeat:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join(timeout=5)


def signals_raise() -> None:
    """SIGHUP (a closed tmux window) and SIGTERM end the driver like Ctrl-C, so its own folder is
    marked failed in its ``finally`` instead of being left at ``running``."""
    import signal

    def handler(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handler)


_LIVE: set[subprocess.Popen] = set()
_LIVE_LOCK = threading.Lock()
STOP = threading.Event()


def run_step(
    cmd: list[str],
    what: str,
    *,
    env: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
) -> Path:
    """Run one stage job; it writes its folder path to a private temp file (container /tmp)."""
    fd, tmp = tempfile.mkstemp(prefix="p8-", suffix=".txt")
    os.close(fd)
    out = Path(tmp)
    try:
        say(f"{what}: {' '.join(cmd)}")
        code = run_cmd([*cmd, "--out-file", str(out)], what, env=env, log_dir=log_dir)
        if code:
            raise P8Error(f"{what} failed (exit {code})")
        return Path(out.read_text("utf-8").strip())
    finally:
        out.unlink(missing_ok=True)


def gen_cmds(
    models: Sequence[Mapping[str, Any]],
    root: Path,
    *,
    medoid: bool = False,
    rp_compare: float | None = None,
) -> list[tuple[int, list[str], str]]:
    """Each model's primary passes (its conditions at penalty 1.0); then, when asked, the extra
    passes scored apart from them: the medoid pass for A1 (D-149, D-185) and every primary pass
    again at ``rp_compare`` (D-086's 1.05 comparison)."""
    py = sys.executable
    cmds = []
    for m in models:
        arm = m.get("arm", "A1")
        base = [
            py,
            "-m",
            "vlsft.generate",
            "--train-run",
            str(root / "runs" / m["train_run"]),
            "--checkpoint",
            m["checkpoint"],
            "--slice",
            "V",
        ]
        conds = m.get("conditions", ("real", "no_image"))
        for cond in conds:
            cmds.append((m["seed"], [*base, "--condition", cond], f"gen {arm} s{m['seed']} {cond}"))
        if medoid and arm == "A1":
            cmds.append(
                (m["seed"], [*base, "--condition", "medoid"], f"gen {arm} s{m['seed']} medoid")
            )
        if rp_compare is not None:
            for cond in conds:
                cmds.append(
                    (
                        m["seed"],
                        [*base, "--condition", cond, "--repetition-penalty", f"{rp_compare:g}"],
                        f"gen {arm} s{m['seed']} {cond} rp{rp_compare:g}",
                    )
                )
    return cmds


def gen_head(root: Path, gen_id: str) -> dict[str, Any]:
    """The first generation row's identity fields plus row count (every row of a pass shares
    the identity fields)."""
    path = root / "runs" / gen_id / "generations.jsonl"
    with path.open(encoding="utf-8") as fh:
        first = fh.readline()
        row = json.loads(first)
        n = 1 + sum(1 for line in fh if line.strip())
    return {
        "gen": gen_id,
        "arm": row["arm"],
        "seed": row["seed"],
        "parent_run": row["parent_run"],
        "checkpoint": row.get("checkpoint"),
        "split": row.get("split"),
        "n": n,
        "condition": row["input_condition"],
        "repetition_penalty": float(row["decoding"]["repetition_penalty"]),
    }


def is_primary(head: Mapping[str, Any], primary_rp: float) -> bool:
    """A pass the D-113 gates and the primary scoring job read: real or no-image at the config's
    penalty. Medoid and 1.05 passes never reach them (D-023's read refuses other conditions, and
    a 1.05 pass at seed 9000 in the trained condition would look gated)."""
    return head["condition"] in ("real", "no_image") and head["repetition_penalty"] == primary_rp


def run_gens(
    cmds: Sequence[tuple[int, list[str], str]],
    gpus: Sequence[str],
    log_dir: Path | None = None,
    done: list[str] | None = None,
) -> list[str]:
    """One seed per GPU in parallel when two GPUs are given; sequential otherwise. Each finished
    pass's run ID is appended to ``done`` as it ends, so a caller can record them after a
    failure (resume, rule 27)."""
    seeds = sorted({s for s, _, _ in cmds}, reverse=True)
    lanes = {s: gpus[i % len(gpus)] for i, s in enumerate(seeds)}

    def one(c: list[str], w: str, env: Mapping[str, str]) -> str:
        name = run_step(c, w, env=env, log_dir=log_dir).name
        if done is not None:
            done.append(name)
        return name

    if len(set(lanes.values())) == 1:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[0]}
        return [one(c, w, env) for _, c, w in cmds]
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

    def lane(seed: int) -> list[str]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": lanes[seed]}
        return [one(c, w, env) for s, c, w in cmds if s == seed]

    ex = ThreadPoolExecutor(len(seeds))
    try:
        futures = [ex.submit(lane, s) for s in seeds]
        done_f, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for f in done_f:
            if f.exception() is not None:
                f.result()
        results = [f.result() for f in futures]
    except Exception:  # normal lane failure: let the healthy sibling lane finish cleanly (m-1)
        raise
    except BaseException:  # interrupt (Ctrl-C/SIGTERM): stop sibling jobs after grace (M1)
        stop_all()
        raise
    finally:
        ex.shutdown(wait=True)
    return [g for r in results for g in r]


def score_runs(gen_ids: Sequence[str], what: str, *, gpu: str, log_dir: Path | None) -> str:
    """One M5 scoring job (``score/score.py gen``, pilot stage) in envs/score; its run ID."""
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": SCORE_ENV, "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [
        "uv",
        "run",
        "--project",
        "score",
        "python",
        "score/score.py",
        "--stage",
        "pilot",
        "--pilot",
        "--device",
        f"cuda:{gpu}",
    ]
    # --out-file goes before the mode (score.py's top-level option), so build it here
    fd, tmp = tempfile.mkstemp(prefix="p8-score-", suffix=".txt")
    os.close(fd)
    fd, announce = tempfile.mkstemp(prefix="p8-score-job-", suffix=".txt")
    os.close(fd)
    env[ANNOUNCE_ENV] = announce  # score/vlsft_score/job.py writes its run folder here at once
    try:
        say(f"{what}: {' '.join(cmd)} gen --runs {' '.join(gen_ids)}")
        rc = run_cmd(
            [*cmd, "--out-file", tmp, "gen", "--runs", *gen_ids], what, env=env, log_dir=log_dir
        )
        if rc:
            mark_announced(Path(announce), f"{what}: exit {rc} (marked by the P8 driver)")
            raise P8Error(f"{what} failed (exit {rc})")
        return Path(Path(tmp).read_text("utf-8").strip()).name
    except BaseException as e:
        mark_announced(Path(announce), f"{what} stopped: {type(e).__name__} in the driver")
        raise
    finally:
        Path(tmp).unlink(missing_ok=True)
        Path(announce).unlink(missing_ok=True)


ANNOUNCE_ENV = "VLSFT_JOB_ANNOUNCE"  # as score/vlsft_score/job.py (and vlsft.p2)


def mark_announced(announce: Path, reason: str) -> str | None:
    """Mark the run folder a stopped job announced as failed, if it still says ``running`` (so
    no folder blocks the guarded pull or the push; rule 36)."""
    text = announce.read_text(encoding="utf-8").strip() if announce.is_file() else ""
    if not text:
        return None
    folder = Path(text)
    if (folder / "STATUS").is_file() and runs.read_status(folder) == runs.RUNNING:
        runs.set_status(folder, failed_status(reason))
        say(f"marked {folder.name} failed ({reason})")
        return folder.name
    return None


def report(rec: Mapping[str, Any]) -> str:
    lines = ["# P8 report", "", f"- P7 result: `{rec['p7']}`"]
    for m in rec.get("models", []):
        lines.append(
            f"- seed {m['seed']}: `{m['train_run']}` at `{m['checkpoint']}` "
            f"(best epoch {m['best_epoch']:g})"
        )
    for m in rec.get("bt_models", []):
        lines.append(
            f"- Bt (gate only) seed {m['seed']}: `{m['train_run']}` at `{m['checkpoint']}` "
            f"(best epoch {m['best_epoch']:g})"
        )
    for k in ("gens", "bt_gens", "gates", "score"):
        if k in rec:
            v = rec[k]
            lines.append(
                f"- {k}: " + ", ".join(f"`{x}`" for x in (v if isinstance(v, list) else [v]))
            )
    if "gates_result" in rec:
        g = rec["gates_result"]
        lines += [
            "",
            f"**D-113 gates:** empty {'0 (pass)' if g['empty_pass'] else 'FAILED (hard)'}; S4 "
            f"{'FIRES: pause go/no-go for a bug hunt (D-068)' if g['s4_fires'] else 'quiet'}; "
            f"cap-hit {'above 1%: inspect each hit' if g['cap_inspect'] else 'within 1%'}",
            "",
            f"Gated arms: {', '.join(g.get('gated_arms', [])) or 'none'}"
            + (
                ""
                if "Bt" in g.get("gated_arms", [])
                else "; Bt's gate NOT read (no --bt-p7): it reads 'not evaluated' in the P9 table"
            ),
            "",
            "Split: 60/10/30, fixed by D-196 (no S-1 at P8).",
            "",
            "Medoid triad and D-086's 1.05 comparison: `python -m vlsft.p8extras --p8 <this ID>`.",
        ]
    if "error" in rec:
        lines += ["", f"**STOPPED:** {rec['error']}"]
        done = [k for k in ("gens", "gates", "score") if k in rec]
        lines.append(
            f"Stages finished before the stop: {done or 'none'}. Re-run only the failed stage "
            "with its own command (e.g. `score/score.py ... gen --runs <gen IDs>` in envs/score); "
            "a finished stage is never re-run (rule 27)."
        )
    return "\n".join(lines) + "\n"


def p8_job(cfg: Config, root: Path, a: argparse.Namespace) -> int:
    runs.pin_code(REPO)  # every stage runs the same commit
    aid = runs.build_analysis_id(phase="pilot", what="p8")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    rec: dict[str, Any] = {"p7": a.p7, "bt_p7": a.bt_p7}
    code = 1
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={},
            determinism="driver only",
        )
        py = sys.executable
        with heartbeat("pick models"):
            rec["models"] = pick_models(cfg, root, a.p7, a.exclude)
            if a.bt_p7:  # D-113 under A1+Bt: Bt's gate at seed 9000 in its trained condition
                rec["bt_models"] = pick_models(
                    cfg, root, a.bt_p7, a.exclude, arm="Bt", seeds=[9000]
                )
        n_a1 = sum(len(m["conditions"]) for m in rec["models"])
        cmds = gen_cmds(rec["models"] + rec.get("bt_models", []), root)
        gens = run_gens(cmds, a.gpus, log_dir=folder)
        if len(gens) != len(cmds):
            raise P8Error(f"expected {len(cmds)} passes, got {len(gens)}")
        heads = [gen_head(root, g) for g in gens]
        primary_rp = float(cfg.get("generation.repetition_penalty"))
        bad = [h["gen"] for h in heads if not is_primary(h, primary_rp)]
        if bad:  # medoid and 1.05 passes belong to vlsft.p8extras, never to the gates or D-023
            raise P8Error(f"non-primary passes in P8: {bad}")
        a1_names = {m["train_run"] for m in rec["models"]}
        rec["gens"] = [h["gen"] for h in heads if h["parent_run"] in a1_names]
        rec["bt_gens"] = [h["gen"] for h in heads if h["parent_run"] not in a1_names]
        if len(rec["gens"]) != n_a1:
            raise P8Error(f"expected {n_a1} A1 passes, got {len(rec['gens'])}")
        gates = run_step(
            [py, "-m", "vlsft.p9gates", "--gen", *rec["gens"], *rec["bt_gens"]],
            "D-113 gates",
            log_dir=folder,
        )
        rec["gates"] = gates.name
        rec["gates_result"] = json.loads((gates / "gates.json").read_text("utf-8"))
        rec["score"] = score_runs(rec["gens"], "score", gpu=a.gpus[0], log_dir=folder)
        runs.write_sources(
            folder,
            [
                *rec["gens"],
                *rec["bt_gens"],
                rec["gates"],
                rec["score"],
                a.p7,
                *([a.bt_p7] if a.bt_p7 else []),
            ],
        )
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"P8 STOPPED: {rec['error']}")
    except BaseException as e:  # Ctrl-C, SIGHUP, SIGTERM (signals_raise): recorded, re-raised
        rec["error"] = f"stopped: {type(e).__name__}: {e}"
        say(f"P8 STOPPED: {rec['error']}")
        raise
    finally:
        (folder / "p8_report.md").write_text(report(rec), encoding="utf-8")
        (folder / "p8_record.json").write_text(
            json.dumps(rec, indent=2, default=str) + "\n", "utf-8"
        )
        runs.set_status(folder, runs.DONE if code == 0 else failed_status(rec.get("error")))
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    if code == 0 and not a.no_push:
        push = REPO / "scripts" / "push_results.sh"
        for rid in [*rec["gens"], *rec["bt_gens"], rec["gates"], rec["score"], aid]:
            if run_cmd(["bash", str(push), rid], f"push {rid}", env=None):
                say(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")
    print(report(rec), flush=True)
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.p8", description=__doc__.splitlines()[0])
    p.add_argument("--p7", required=True, help="the image arm's P7 analysis ID (chosen LR)")
    p.add_argument(
        "--bt-p7", default=None, help="Bt's P7 analysis ID: adds Bt's D-113 gate pass (A1+Bt)"
    )
    p.add_argument("--gpus", nargs="+", default=["0"], help="GPU indices; two = one seed each")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[], help="training run IDs to leave out")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft.train import load_cfg

    signals_raise()
    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    return p8_job(cfg, root, a)


if __name__ == "__main__":
    sys.exit(main())
