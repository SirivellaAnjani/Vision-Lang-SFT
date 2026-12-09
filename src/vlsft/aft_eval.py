"""A26 adaptive fine-tuning: test-set generation and scoring driver (D-229, D-230, D-232).

Runs as one job (CLAUDE.md rule 12) while keeping every generation and scoring pass in its own
job folder (rule 27), watched for stalls (rule 36):
- ``python -m vlsft.generate`` per (arm, seed, slice, view, condition) across both GPUs;
- ``score/score.py --stage ablation --phase ablA26 gen`` sequentially on one card with growing
  ``--cache-from`` (seeded from main-run stage-T score caches when ``--main-t-from`` is given).

Readouts (``planning/ablations.md`` A26; user confirmed primary + secondary on 2026-12-01):
1. **Primary (``final``):** each A26 run's final checkpoint
   (``aft_summary.json["final_checkpoint"]``).
2. **Secondary (``pick``):** each A26 run's lowest F5 token-averaged V-loss checkpoint over all
   half-epoch checkpoints (``vlsft.p7.build_runs``, ties -> earlier). Deduplicated when
   ``pick_checkpoint == final_checkpoint``.
3. **Report-only F5 trigger replay** (``research/code_reviews/A26.md`` finding 7): replays
   ``vlsft.aft.Controller`` on each run's F5 ``nll.csv`` whole-epoch values and records whether
   trigger/resume/stop epochs match the in-run ``aft_summary.json``.

Scoring order: all ``final`` (primary) generation runs are scored FIRST, then ``pick`` (secondary)
passes, so primary AFT results land first even if scoring is paused and resumed via
``--score-from``.

    python -m vlsft.aft_eval --gpus 0 1 --main-t-from <main-mgent-...> --check-only
    python -m vlsft.aft_eval --gpus 0 1 --main-t-from <main-mgent-...>
    python -m vlsft.aft_eval --gpus 0 1 --main-t-from <main-mgent-...> --no-score
    python -m vlsft.aft_eval --gpus 0 1 --score-from <ablA26-eval-...>
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlsft import aft, manifest, runs, watchdog
from vlsft.main_gen import (
    ARMS,
    F6_RE,
    GEN_KEYS,
    SCORE_KEYS,
    gen_env,
    heartbeat,
    unpushed,
)
from vlsft.p2 import _ignore_stop_signals, _restore_signals

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("aft_eval")
PHASE = aft.PHASE  # "ablA26"
VIEWS = ("final", "pick")
TEST_SLICES = ("T20", "T10")
PASS_CONDS: Mapping[str, tuple[str, ...]] = {
    "A1": ("real", "no_image"),
    "Bt": ("no_image",),
}


class AFTEvalError(RuntimeError):
    """An A26 training run, checkpoint, pass or scoring step is missing, ambiguous or failed."""


def say(msg: str) -> None:
    text = f"=== {time.strftime('%H:%M:%S')} {msg}"
    print(text, flush=True)
    log.info(msg)


def check_ablation_keys(cfg: Any, keys: Sequence[str], what: str) -> None:
    """Refuse before any job if a required key is not final at stage ablation."""
    bad = [
        f"{k} ({leaf.status})"
        for k in keys
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad:
        raise SystemExit(
            f"STOP: A26 {what} at stage ablation would refuse on non-final keys (D-262): "
            + ", ".join(bad)
            + ". Nothing was run."
        )


def running_main_activity(root: Path, proc_root: Path = Path("/proc")) -> list[str]:
    """D-052 guard: running ``runs/main-*``, ``analysis/main-*``, or live main-run processes."""
    busy: list[str] = [f"runs/{n}" for n in aft.running_main_jobs(root / "runs")]
    ana_dir = root / "analysis"
    if ana_dir.is_dir():
        for d in sorted(ana_dir.glob("main-*")):
            status = d / runs.STATUS_FILE
            if status.is_file() and runs.read_status(d) == runs.RUNNING:
                busy.append(f"analysis/{d.name}")
    if proc_root.is_dir():
        me = str(os.getpid())
        for entry in proc_root.iterdir():
            if not entry.name.isdigit() or entry.name == me:
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            args = [a for a in raw.decode("utf-8", errors="ignore").split("\0") if a]
            joined = " ".join(args)
            is_main = (
                "vlsft.main_gen" in args
                or "vlsft.main_queue" in args
                or ("vlsft.train" in args and ("--phase main" in joined or "--phase=main" in args))
            )
            if is_main:
                busy.append(f"pid {entry.name}: {joined[:80]}")
    return busy


def push_aft_all(
    root: Path,
    ids: Sequence[str],
    *,
    prefix: str = "aft-eval-push",
    say_: Callable[[str], None] = say,
) -> None:
    """Push each folder watched with DLPROJECT_ROOT set; warns only (STATUS already final)."""
    push = REPO / "scripts" / "push_results.sh"
    push_log = root / "scratch" / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    push_log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DLPROJECT_ROOT": str(root)}
    for rid in ids:
        try:
            prc, _ = watchdog.run_watched(
                ["bash", str(push), rid],
                env=env,
                log_file=push_log,
                cwd=REPO,
                label=f"push {rid}",
                say=say_,
                kill_s=float("inf"),
            )
        except Exception as e:
            say_(f"push of {rid}: {type(e).__name__}: {e}")
            prc = -1
        if prc:
            say_(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")


def load_main_t_context(root: Path, main_t_id: str) -> dict[str, Any]:
    """Read f6_tag and finished score caches from a completed main-run stage-T job."""
    folder = root / "analysis" / main_t_id
    path = folder / "main_gen_result.json"
    if not path.is_file():
        raise AFTEvalError(f"--main-t-from {main_t_id}: missing {path}")
    if not (folder / runs.STATUS_FILE).is_file():
        raise AFTEvalError(f"--main-t-from {main_t_id}: missing {runs.STATUS_FILE}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("stage") != "T" or runs.read_status(folder) != runs.DONE:
        raise AFTEvalError(
            f"--main-t-from {main_t_id}: not a finished stage-T main_gen job "
            f"(stage={rec.get('stage')!r}, status={runs.read_status(folder)!r})"
        )
    f6_tag = rec.get("f6_tag")
    if not (isinstance(f6_tag, str) and F6_RE.match(f6_tag)):
        raise AFTEvalError(f"--main-t-from {main_t_id}: missing or invalid f6_tag {f6_tag!r}")
    caches: list[str] = []
    for s in rec.get("scores", []):
        sid = s.get("score_run")
        if s.get("result") == "done" and sid:
            sdir = root / "runs" / sid
            if (
                (sdir / runs.STATUS_FILE).is_file()
                and runs.read_status(sdir) == runs.DONE
                and (sdir / "pair_cache.jsonl").is_file()
            ):
                caches.append(sid)
    return {"main_t_id": main_t_id, "f6_tag": f6_tag, "cache_runs": list(dict.fromkeys(caches))}


def validate_cache_runs(root: Path, cache_ids: Sequence[str]) -> list[str]:
    """Verify every explicit --cache-from score run is finished and carries pair_cache.jsonl."""
    out: list[str] = []
    for sid in dict.fromkeys(cache_ids):
        sdir = root / "runs" / sid
        if not (sdir / runs.STATUS_FILE).is_file() or runs.read_status(sdir) != runs.DONE:
            raise AFTEvalError(f"--cache-from {sid}: score run not found or STATUS != done")
        if not (sdir / "pair_cache.jsonl").is_file():
            raise AFTEvalError(f"--cache-from {sid}: missing pair_cache.jsonl")
        out.append(sid)
    return out


# ----- 1. A26 model discovery, checkpoint validation & F5 trigger replay -----


def expected_aft_checkpoints(meta: Mapping[str, Any], final_step: int) -> list[str]:
    save = int(meta["save_steps"])
    cap_steps = int(meta["max_steps"])
    if save <= 0 or final_step <= 0 or final_step % save or final_step > cap_steps:
        raise AFTEvalError(
            f"{meta.get('run_id')}: final_step {final_step} incompatible with "
            f"save_steps {save} and max_steps {cap_steps}"
        )
    return [f"checkpoint-{s}" for s in range(save, final_step + 1, save)]


def replay_aft_on_f5(
    f5_by_step: Mapping[int, float], aft_summ: Mapping[str, Any]
) -> dict[str, Any]:
    """Report-only replay of aft.Controller on F5 V losses (code review finding 7)."""
    params = aft_summ["params"]
    ctl = aft.Controller(
        steps_per_epoch=int(params["steps_per_epoch"]),
        warmup_steps=int(params["warmup_steps"]),
        patience_epochs=int(params["patience_epochs"]),
        cap_epochs=int(params["cap_epochs"]),
        min_delta=float(params["min_delta"]),
    )
    final_step = int(aft_summ["final_step"])
    f5_final_step: int | None = None
    for step in sorted(f5_by_step):
        if step > final_step:
            break
        try:
            ctl.observe(step, float(f5_by_step[step]))
        except aft.AFTError as e:
            raise AFTEvalError(f"F5 trigger replay failed at step {step}: {e}") from e
        if ctl.stopped:
            f5_final_step = step
            break
    stop_reason = ctl.stopped or "not_stopped_by_final_step"
    matches = (
        ctl.trigger_epochs == list(aft_summ.get("trigger_epochs", []))
        and ctl.resume_epochs == list(aft_summ.get("resume_epochs", []))
        and stop_reason == aft_summ.get("stop_reason")
        and f5_final_step == final_step
    )
    return {
        "f5_trigger_epochs": list(ctl.trigger_epochs),
        "f5_resume_epochs": list(ctl.resume_epochs),
        "f5_stop_reason": stop_reason,
        "f5_final_step": f5_final_step,
        "in_run_matches_f5": matches,
    }


def _f5_loss_by_step(nll_folder: Path, v_uids: Sequence[int]) -> dict[int, float]:
    """Token-averaged F5 V loss (sum NLL / sum target tokens) at every step in nll.csv."""
    from vlsft.p7 import read_nll

    want = set(v_uids)
    rows = read_nll(nll_folder / "nll.csv")
    out: dict[int, float] = {}
    for step, per_case in sorted(rows.items()):
        if set(per_case) != want:
            raise AFTEvalError(
                f"{nll_folder.name}: step {step} has {len(per_case)} cases, want {len(want)} V uids"
            )
        nll = sum(v[0] for v in per_case.values())
        tok = sum(v[1] for v in per_case.values())
        if tok <= 0:
            raise AFTEvalError(f"{nll_folder.name}: step {step} has {tok} target tokens")
        val = nll / tok
        if not math.isfinite(val):
            raise AFTEvalError(f"{nll_folder.name}: step {step} has non-finite F5 V loss {val!r}")
        out[int(step)] = val
    return out


def pick_aft_models(
    cfgs: Mapping[str, Any],
    root: Path,
    *,
    lr_override: Mapping[str, float | None] | None = None,
    exclude: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Find the 10 finished A26 (train, F5) pairs, verify checkpoints, and compute F5 replays."""
    from vlsft import model as M
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of
    from vlsft.p8 import checkpoint_name

    runs_dir = root / "runs"
    overrides = lr_override or {}
    out: list[dict[str, Any]] = []
    for arm in ARMS:
        cfg = cfgs[arm]
        has_override = overrides.get(arm) is not None
        want_lr = float(overrides[arm]) if has_override else float(cfg.get("optim.lr"))
        v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
        for seed in cfg.get("seeds.main"):
            seed = int(seed)
            pairs, skipped = find_runs(
                runs_dir, arm=arm, sched="constant", seed=seed, phase=PHASE, exclude=exclude
            )
            hit = [p for p in pairs if float(p.lr) == want_lr]
            if len(hit) != 1 or (not has_override and len(pairs) != 1):
                raise AFTEvalError(
                    f"{arm} s{seed}: {len(hit)} finished {PHASE} run(s) at LR {want_lr:g} constant "
                    f"(all LRs: {[p.lr for p in pairs]}; skipped: {skipped}); need exactly one"
                )
            p = hit[0]
            aft_path = p.train / aft.TRACE_JSON
            if not aft_path.is_file():
                raise AFTEvalError(f"{p.train.name}: missing {aft.TRACE_JSON}")
            aft_summ = json.loads(aft_path.read_text(encoding="utf-8"))
            if aft_summ.get("stop_reason") not in ("cooldown_end", "cap"):
                raise AFTEvalError(
                    f"{p.train.name}: invalid aft_summary stop_reason "
                    f"{aft_summ.get('stop_reason')!r}"
                )
            final_step = int(aft_summ["final_step"])
            final_ckpt = str(aft_summ["final_checkpoint"])
            if final_ckpt != f"checkpoint-{final_step}":
                raise AFTEvalError(
                    f"{p.train.name}: final_checkpoint {final_ckpt!r} != checkpoint-{final_step}"
                )
            want_ckpts = expected_aft_checkpoints(p.meta, final_step)
            saved = json.loads((p.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
            if sorted(saved) != sorted(want_ckpts):
                raise AFTEvalError(f"{p.train.name}: checkpoints {sorted(saved)} != {want_ckpts}")
            missing = [c for c in want_ckpts if not (p.train / "checkpoints" / c).is_dir()]
            if missing:
                raise AFTEvalError(f"{p.train.name}: checkpoint folders missing: {missing}")

            _, _, table, _ = build_runs([p], v_uids, flag_settings(cfg))
            row = table[0]
            if row["best_epoch"] is None:
                raise AFTEvalError(f"{p.train.name}: no finite F5 V loss at any checkpoint")
            pick_ckpt = checkpoint_name(row["best_epoch"], int(p.meta["steps_per_epoch"]), saved)
            f5_steps = _f5_loss_by_step(p.nll, v_uids)
            if final_step not in f5_steps:
                raise AFTEvalError(f"{p.nll.name}: F5 nll.csv lacks final_step {final_step}")
            replay = replay_aft_on_f5(f5_steps, aft_summ)
            out.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "lr": want_lr,
                    "train_run": p.train.name,
                    "nll_run": p.nll.name,
                    "stop_reason": aft_summ["stop_reason"],
                    "final_step": final_step,
                    "final_epoch": float(aft_summ["final_epoch"]),
                    "final_checkpoint": final_ckpt,
                    "final_f5_loss": float(f5_steps[final_step]),
                    "trigger_epochs": list(aft_summ.get("trigger_epochs", [])),
                    "resume_epochs": list(aft_summ.get("resume_epochs", [])),
                    "n_resumptions": int(aft_summ.get("n_resumptions", 0)),
                    "pick_epoch": float(row["best_epoch"]),
                    "pick_f5_loss": float(row["best_loss"]),
                    "pick_checkpoint": pick_ckpt,
                    "pick_equals_final": pick_ckpt == final_ckpt,
                    "lowest_val_checkpoint_in_run": aft_summ.get("lowest_val_checkpoint_in_run"),
                    "f5_replay": replay,
                }
            )
    return out


# ----- 2. Pass planning & multi-GPU execution -----


@dataclass(frozen=True)
class AFTPass:
    arm: str
    seed: int
    train_run: str
    checkpoint: str
    slice: str
    condition: str
    view: str  # "final" (primary) or "pick" (secondary)

    @property
    def label(self) -> str:
        where = f"{self.slice} {self.condition} {self.view} {self.checkpoint}"
        return f"{self.arm} s{self.seed} {where}"


def _pass_key(x: Any) -> tuple[str, int, str, str, str]:
    if isinstance(x, Mapping):
        return (
            str(x["arm"]),
            int(x["seed"]),
            str(x["slice"]),
            str(x["condition"]),
            str(x["view"]),
        )
    return (x.arm, x.seed, x.slice, x.condition, x.view)


def plan_aft_passes(
    models: Sequence[Mapping[str, Any]], views: Sequence[str] = VIEWS
) -> list[AFTPass]:
    """Every test generation pass in deterministic order (seed, arm, slice, view, condition).

    If both ``final`` and ``pick`` are requested and a model's F5 pick equals its final checkpoint,
    only ``final`` is generated (no duplicate pass); ``aft_analysis`` maps ``pick`` -> ``final``.
    """
    ordered_views = tuple(dict.fromkeys(views))
    out: list[AFTPass] = []
    for m in sorted(models, key=lambda r: (r["seed"], ARMS.index(r["arm"]))):
        model_views: list[tuple[str, str]] = []
        for v in ordered_views:
            if v == "final":
                model_views.append(("final", m["final_checkpoint"]))
            elif v == "pick":
                if "final" in ordered_views and m["pick_checkpoint"] == m["final_checkpoint"]:
                    continue
                model_views.append(("pick", m["pick_checkpoint"]))
            else:
                raise AFTEvalError(f"unknown view {v!r}; allowed {VIEWS}")
        for slice_ in TEST_SLICES:
            for view, ckpt in model_views:
                for cond in PASS_CONDS[m["arm"]]:
                    out.append(
                        AFTPass(m["arm"], m["seed"], m["train_run"], ckpt, slice_, cond, view)
                    )
    return out


def missing_aft_passes(
    models: Sequence[Mapping[str, Any]],
    gens: Sequence[Mapping[str, Any]],
    views: Sequence[str] = VIEWS,
) -> list[str]:
    done = {_pass_key(g) for g in gens if g.get("result") == "done" and g.get("gen_run")}
    return [p.label for p in plan_aft_passes(models, views) if _pass_key(p) not in done]


def lanes(passes: Sequence[AFTPass], gpus: Sequence[str]) -> dict[str, list[AFTPass]]:
    """Keep all passes of a seed on the same GPU (no card difference inside a seed's pair)."""
    groups: dict[int, list[AFTPass]] = {}
    for p in passes:
        groups.setdefault(p.seed, []).append(p)
    load = dict.fromkeys(gpus, 0)
    out: dict[str, list[AFTPass]] = {g: [] for g in gpus}
    for seed in sorted(groups):
        g = min(gpus, key=lambda x: (load[x], gpus.index(x)))
        out[g].extend(groups[seed])
        load[g] += len(groups[seed])
    return {g: ps for g, ps in out.items() if ps}


def gen_cmd(p: AFTPass, root: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vlsft.generate",
        "--train-run",
        str(root / "runs" / p.train_run),
        "--checkpoint",
        p.checkpoint,
        "--slice",
        p.slice,
        "--condition",
        p.condition,
    ]


def score_cmd(
    gen_id: str, cache_from: Sequence[str], out_file: Path, gpu: str, root: Path
) -> list[str]:
    """One scoring job at stage ablation, phase ablA26."""
    from vlsft.p2 import score_python_prefix

    cmd = [
        *score_python_prefix(),
        str(REPO / "score" / "score.py"),
        "--stage",
        "ablation",
        "--phase",
        PHASE,
        "--root",
        str(root),
        "--device",
        f"cuda:{gpu}",
        "--out-file",
        str(out_file),
        "gen",
        "--runs",
        gen_id,
    ]
    return cmd + (["--cache-from", *cache_from] if cache_from else [])


def ordered_to_score(
    gens: Sequence[Mapping[str, Any]], already_scored_gen_ids: set[str]
) -> list[str]:
    """Order unscored finished passes: ALL ``final`` (primary) passes first, then ``pick``."""
    view_rank = {"final": 0, "pick": 1}
    slice_rank = {s: i for i, s in enumerate(TEST_SLICES)}
    items = [
        g
        for g in gens
        if g.get("result") == "done"
        and g.get("gen_run")
        and g["gen_run"] not in already_scored_gen_ids
    ]
    items.sort(
        key=lambda g: (
            view_rank.get(str(g["view"]), 9),
            int(g["seed"]),
            ARMS.index(str(g["arm"])),
            slice_rank.get(str(g["slice"]), 9),
            str(g["condition"]),
        )
    )
    return [str(g["gen_run"]) for g in items]


# ----- 3. Watched step & lane runner (own globals, never shared with main_gen) -----

STOPPED: list[str] = []
_STOP_LOCK = threading.Lock()
ABORT = threading.Event()


class Aborted(RuntimeError):
    """The driver was stopped (signal or another lane's stall) while this step ran."""


def _probe(pid: int) -> float | None:
    if ABORT.is_set():
        raise Aborted("the aft_eval driver is stopping")
    return watchdog.tree_cpu_seconds(pid)


def mark_announced(announce: Path, reason: str) -> list[str]:
    text = announce.read_text(encoding="utf-8") if announce.is_file() else ""
    marked = []
    for line in dict.fromkeys(x.strip() for x in text.splitlines() if x.strip()):
        folder = Path(line)
        if (folder / runs.STATUS_FILE).is_file() and runs.read_status(folder) == runs.RUNNING:
            status = f"failed: {reason}".splitlines()[0][:300]
            runs.set_status(folder, status)
            marked.append(folder.name)
    with _STOP_LOCK:
        STOPPED.extend(marked)
    for name in marked:
        try:
            say(f"marked {name} failed ({reason})")
        except OSError:
            pass
    return marked


def run_step(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    label: str,
    watched: Callable[..., tuple[int, float]] = watchdog.run_watched,
    poll_s: float = watchdog.POLL_S,
) -> tuple[Path | None, float]:
    fd, out = tempfile.mkstemp(prefix="afteval-out-", suffix=".txt")
    os.close(fd)
    fd, ann = tempfile.mkstemp(prefix="afteval-ann-", suffix=".txt")
    os.close(fd)
    cmd = list(cmd)
    if "--out-file" not in cmd:
        cmd += ["--out-file", out]
    else:
        cmd[cmd.index("--out-file") + 1] = out
    try:
        rc, secs = watched(
            cmd,
            env={**env, runs.ANNOUNCE_ENV: ann},
            log_file=log_file,
            cwd=REPO,
            label=label,
            say=say,
            cpu_probe=_probe,
            poll_s=poll_s,
        )
        text = Path(out).read_text("utf-8").strip()
        if rc or not text:
            mark_announced(Path(ann), f"exit {rc}; the step ended without marking its folder")
            return None, secs
        return Path(text), secs
    except watchdog.StallError:
        mark_announced(Path(ann), "stalled; stopped by the aft_eval watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:
        mark_announced(Path(ann), f"stopped: {type(exc).__name__} in the aft_eval driver")
        raise
    finally:
        Path(out).unlink(missing_ok=True)
        Path(ann).unlink(missing_ok=True)


def run_lanes(
    work: Mapping[str, Sequence[Any]],
    one: Callable[[str, Any], dict[str, Any]],
    sink: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    sink = [] if sink is None else sink
    errors: list[BaseException] = []
    lock = threading.Lock()

    def lane(gpu: str) -> None:
        for item in work[gpu]:
            if errors or ABORT.is_set():
                return
            try:
                r = one(gpu, item)
            except BaseException as e:
                errors.append(e)
                return
            with lock:
                sink.append(r)

    threads = [threading.Thread(target=lane, args=(g,), daemon=True) for g in work]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=1.0)
                if errors:
                    ABORT.set()
    except BaseException:
        ABORT.set()
        old = _ignore_stop_signals()
        try:
            for t in threads:
                t.join(timeout=watchdog.POLL_S + watchdog.KILL_WAIT_S + 30)
        finally:
            _restore_signals(old)
        raise
    if errors:
        ABORT.set()
        raise errors[0]
    return sink


def generate_all(
    passes: Sequence[AFTPass],
    root: Path,
    gpus: Sequence[str],
    logs: Path,
    sink: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    def one(gpu: str, p: AFTPass) -> dict[str, Any]:
        say(f"A26 gen {p.label} on cuda:{gpu}")
        folder, secs = run_step(
            gen_cmd(p, root), env=gen_env(gpu), log_file=logs / f"gen-cuda{gpu}.log", label=p.label
        )
        rec: dict[str, Any] = {**asdict(p), "gpu": gpu, "seconds": round(secs)}
        if folder is None:
            rec["gen_run"], rec["result"] = None, "failed (see the lane log)"
            say(f"A26 gen FAILED: {p.label}")
            return rec
        rec["gen_run"] = folder.name
        summ = json.loads((folder / "gen_summary.json").read_text("utf-8"))
        rec.update({k: summ.get(k) for k in ("n", "cap_hits", "empty")})
        rec["result"] = "done"
        say(f"A26 gen done: {p.label}: {folder.name}, n {rec['n']}, cap {rec['cap_hits']}")
        return rec

    return run_lanes(lanes(passes, gpus), one, sink)


def score_all(
    gen_ids: Sequence[str],
    root: Path,
    gpus: Sequence[str],
    logs: Path,
    work_dir: Path,
    sink: list[dict[str, Any]] | None = None,
    cache_from: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Score A26 generation runs sequentially on one card with growing --cache-from."""
    if not gen_ids:
        return [] if sink is None else sink
    from vlsft.p2 import prepare_scorers, score_env

    scorers = prepare_scorers(root, logs / "scorers_copy.log", work_dir)
    done: list[str] = list(dict.fromkeys(cache_from))
    lock = threading.Lock()
    per_gpu = {gpus[0]: list(gen_ids)}

    def one(gpu: str, gid: str) -> dict[str, Any]:
        with lock:
            cache = list(done)
        folder, secs = run_step(
            score_cmd(gid, cache, Path("PLACEHOLDER"), gpu, root),
            env=score_env(root, gpu, scorers),
            log_file=logs / f"score-cuda{gpu}.log",
            label=f"A26 score {gid}",
        )
        rec = {"gen_run": gid, "gpu": gpu, "seconds": round(secs), "cache_from": len(cache)}
        if folder is None:
            rec["score_run"], rec["result"] = None, "failed (see the lane log)"
            say(f"A26 score FAILED: {gid}")
            return rec
        with lock:
            done.append(folder.name)
        rec["score_run"], rec["result"] = folder.name, "done"
        say(f"A26 scored {gid}: {folder.name} ({secs:.0f} s)")
        return rec

    return run_lanes({g: ids for g, ids in per_gpu.items() if ids}, one, sink)


# ----- 4. Resume, provenance & report -----


def load_earlier(root: Path, prev_id: str, this_id: str) -> dict[str, Any]:
    """Load an earlier ablA26-eval job whose passes this job finishes scoring."""
    prev_dir = root / "analysis" / prev_id
    path = prev_dir / "aft_eval_result.json"
    if not path.is_file():
        raise AFTEvalError(f"--score-from {prev_id}: missing {path}")
    prev = json.loads(path.read_text("utf-8"))
    if (
        "scores" in prev
        and (prev_dir / runs.STATUS_FILE).is_file()
        and runs.read_status(prev_dir) == runs.DONE
    ):
        raise AFTEvalError(f"--score-from {prev_id}: that job finished its scoring; nothing left")
    prev_f6 = prev.get("f6_tag")
    if not (isinstance(prev_f6, str) and F6_RE.match(prev_f6)):
        raise AFTEvalError(f"--score-from {prev_id}: missing or invalid f6_tag {prev_f6!r}")
    for other in sorted((root / "analysis").glob(f"{PHASE}-eval-*/aft_eval_result.json")):
        if other.parent.name in (this_id, prev_id):
            continue
        try:
            o = json.loads(other.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if o.get("score_from") == prev_id and o.get("scores"):
            raise AFTEvalError(
                f"--score-from {prev_id}: {other.parent.name} already scores from it; "
                f"use --score-from {other.parent.name}"
            )
    return prev


def made_by(rec: Mapping[str, Any]) -> list[str]:
    out = [g["gen_run"] for g in rec.get("gens", []) if g.get("gen_run")]
    out += [x["score_run"] for x in rec.get("scores", []) if x.get("score_run")]
    if rec.get("score_from"):
        out.append(rec["score_from"])
    return list(dict.fromkeys(out))


def sources_of(rec: Mapping[str, Any]) -> list[str]:
    out = [x for m in rec.get("models", []) for x in (m["train_run"], m["nll_run"])]
    out += [x for x in (rec.get("main_t_from"), rec.get("score_from")) if x]
    out += list(rec.get("initial_cache_runs", []))
    out += [g["gen_run"] for g in rec.get("gens", []) if g.get("gen_run")]
    out += [x["score_run"] for x in rec.get("scores", []) if x.get("score_run")]
    return list(dict.fromkeys(out))


def report(rec: Mapping[str, Any]) -> str:
    lines = ["# Ablation A26 (Adaptive Fine-Tuning): Test Generation and Scoring", ""]
    lines.append(f"- F6 tag: `{rec.get('f6_tag', '?')}`")
    lines.append(f"- Views: `{', '.join(rec.get('views', []))}`")
    lines.append(f"- Code: `{rec.get('code', '?')}`")
    if rec.get("main_t_from"):
        lines.append(f"- Main-run stage T source (cache seed): `{rec['main_t_from']}`")
    if rec.get("initial_cache_runs"):
        lines.append(f"- Seeded score caches: {len(rec['initial_cache_runs'])}")
    if rec.get("models"):
        lines += [
            "",
            "## A26 Models (Primary = final; Secondary = F5 lowest-val pick)",
            "| arm | seed | lr | stop | trigger ep | resumes | final | pick (F5) | F5 replay |",
            "|---|---|---:|---|---|---:|---|---|---|",
        ]
        for m in rec["models"]:
            trig = ",".join(str(e) for e in m["trigger_epochs"]) or "none"
            rep = (
                "match"
                if m["f5_replay"]["in_run_matches_f5"]
                else (f"DIFF ({m['f5_replay']['f5_stop_reason']})")
            )
            eq = " (=final)" if m["pick_equals_final"] else ""
            lines.append(
                f"| {m['arm']} | {m['seed']} | {m['lr']:g} | {m['stop_reason']} | {trig} | "
                f"{m['n_resumptions']} | {m['final_checkpoint']} (e{m['final_epoch']:g}) | "
                f"{m['pick_checkpoint']} (e{m['pick_epoch']:g}){eq} | {rep} |"
            )
    if rec.get("gens"):
        lines += [
            "",
            "## Generation passes",
            "| pass | run | n | cap hits | empty | result |",
            "|---|---|---|---|---|---|",
        ]
        for g in rec["gens"]:
            lines.append(
                f"| {g['arm']} s{g['seed']} {g['slice']} {g['condition']} {g['view']} | "
                f"`{g['gen_run']}` | {g.get('n')} | {g.get('cap_hits')} | {g.get('empty')} | "
                f"{g['result']} |"
            )
    if rec.get("scores"):
        lines += [
            "",
            "## Score runs (final first, then pick)",
            "| gen run | score run | result |",
            "|---|---|---|",
        ]
        for s in rec["scores"]:
            lines.append(f"| `{s['gen_run']}` | `{s['score_run']}` | {s['result']} |")
    if rec.get("score_note"):
        lines += ["", f"**Scoring:** {rec['score_note']}"]
    if rec.get("stopped_folders"):
        lines += ["", f"Run folders marked failed: {', '.join(rec['stopped_folders'])}"]
    if rec.get("error"):
        lines += [
            "",
            f"**STOPPED:** {rec['error']}",
            "Finished passes are kept and pushed; resume scoring with "
            "`python -m vlsft.aft_eval --gpus 0 1 --score-from <this analysis ID>`.",
        ]
    return "\n".join(lines) + "\n"


def aft_eval_job(
    cfgs: Mapping[str, Any],
    root: Path,
    a: argparse.Namespace,
    *,
    f6_tag: str | None,
    initial_caches: Sequence[str],
    lr_override: Mapping[str, float | None],
    exclude: Sequence[str] = (),
) -> int:
    cfg = cfgs["A1"]
    code_pin = runs.pin_code(REPO)
    STOPPED.clear()
    ABORT.clear()
    aid = runs.build_analysis_id(phase=PHASE, what="eval")
    views = tuple(dict.fromkeys(a.views))
    rec: dict[str, Any] = {
        "phase": PHASE,
        "views": list(views),
        "gpus": list(a.gpus),
        "code": code_pin,
        "initial_cache_runs": list(dict.fromkeys(initial_caches)),
    }
    if f6_tag:
        rec["f6_tag"] = f6_tag
    if a.main_t_from:
        rec["main_t_from"] = a.main_t_from
    folder = runs.create_job_folder(root / "analysis", aid)
    handler: logging.Handler | None = None
    code = 1
    try:
        handler = manifest.setup_job_logging(folder)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={},
            determinism="driver only",
        )
        logs = folder
        earlier_scores: list[dict[str, Any]] = []
        if a.score_from:
            with heartbeat("load earlier A26 eval job (NFS reads)", say_=say):
                prev = load_earlier(root, a.score_from, aid)
            if f6_tag and prev.get("f6_tag") and f6_tag != prev["f6_tag"]:
                raise AFTEvalError(
                    f"--f6-tag {f6_tag} != --score-from {a.score_from}'s f6_tag {prev['f6_tag']}"
                )
            rec["score_from"] = a.score_from
            rec["models"] = prev.get("models", [])
            rec["gens"] = prev.get("gens", [])
            rec["views"] = prev.get("views", list(views))
            views = tuple(rec["views"])
            for k in ("f6_tag", "main_t_from"):
                if k in prev and k not in rec:
                    rec[k] = prev[k]
            earlier_scores = [x for x in prev.get("scores", []) if x.get("result") == "done"]
            rec["carried_scores"] = [x["score_run"] for x in earlier_scores]
            rec["initial_cache_runs"] = list(
                dict.fromkeys(
                    [
                        *prev.get("initial_cache_runs", []),
                        *rec["initial_cache_runs"],
                        *[x["score_run"] for x in earlier_scores],
                    ]
                )
            )
        else:
            with heartbeat("A26 model discovery & F5 replay (NFS reads)", say_=say):
                rec["models"] = pick_aft_models(
                    cfgs, root, lr_override=lr_override, exclude=exclude
                )
            passes = plan_aft_passes(rec["models"], views)
            say(f"A26: {len(passes)} test passes ({', '.join(views)}) on cards {list(a.gpus)}")
            rec["gens"] = []
            generate_all(passes, root, a.gpus, logs, rec["gens"])

        planned = plan_aft_passes(rec["models"], views)
        if not rec["models"] or not planned:
            raise AFTEvalError("no A26 models or planned passes in record (nothing to score)")
        missing = missing_aft_passes(rec["models"], rec["gens"], views)
        rec["missing_gens"] = missing
        failed = [g for g in rec["gens"] if g.get("result") != "done"]
        already = {x["gen_run"] for x in earlier_scores}
        to_score = ordered_to_score(rec["gens"], already)

        if a.no_score:
            rec["score_note"] = f"not run (--no-score); score with --score-from {aid}"
        elif a.score_from and missing:
            shown = "; ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            rec["score_note"] = (
                f"HELD: --score-from {a.score_from} lacks {len(missing)} of {len(planned)} "
                f"planned A26 pass(es): {shown}. Re-generate before scoring."
            )
            raise AFTEvalError(
                f"--score-from {a.score_from}: {len(missing)} of {len(planned)} planned "
                "A26 pass(es) missing; scoring held"
            )
        else:
            work = folder / "work"
            work.mkdir()
            rec["scores"] = list(earlier_scores)
            score_all(
                to_score,
                root,
                a.gpus,
                logs,
                work,
                rec["scores"],
                cache_from=rec["initial_cache_runs"],
            )
            failed += [x for x in rec["scores"] if x.get("result") != "done"]

        if failed or missing:
            raise AFTEvalError(
                f"{len(failed)} step(s) failed, {len(missing)} planned pass(es) missing; "
                "the report lists them"
            )
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"aft_eval STOPPED: {rec['error']}")
    except BaseException as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        log.error("aft_eval STOPPED: %s", rec["error"])
        raise
    finally:
        old = _ignore_stop_signals()
        try:
            if STOPPED:
                rec["stopped_folders"] = list(STOPPED)
            rec["made"] = made_by(rec)
            src = sources_of(rec)
            if src:
                runs.write_sources(folder, src)
            (folder / "aft_eval_summary.txt").write_text(report(rec), encoding="utf-8")
            (folder / "aft_eval_result.json").write_text(
                json.dumps(rec, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
            )
        except BaseException as e2:
            code = 1
            rec["error"] = f"{rec.get('error') or 'finished'}; then report write failed: {e2}"
            raise
        finally:
            runs.set_status(
                folder,
                runs.DONE
                if code == 0
                else f"failed: {rec.get('error') or 'unknown'}".splitlines()[0][:300],
            )
            manifest.finalize_manifest(folder, cfg)
            if handler is not None:
                logging.getLogger().removeHandler(handler)
                handler.close()
            _restore_signals(old)
    if not a.no_push:
        push_aft_all(root, unpushed(root, [*rec.get("made", []), aid]))
    print(report(rec), flush=True)
    print(f"aft_eval {'done' if code == 0 else 'STOPPED'}: analysis/{aid}", flush=True)
    return code


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.aft_eval", description=__doc__.splitlines()[0]
    )
    p.add_argument("--gpus", nargs="+", default=["0", "1"], help="cards; seeds alternate over them")
    p.add_argument(
        "--views",
        nargs="+",
        choices=VIEWS,
        default=list(VIEWS),
        help="checkpoints to evaluate: final (primary) and pick (secondary, F5 best)",
    )
    p.add_argument(
        "--main-t-from",
        default=None,
        help="finished main-run stage-T analysis ID (supplies f6_tag and GREEN pair caches)",
    )
    p.add_argument(
        "--f6-tag",
        default=None,
        help="40-hex analysis-plan F6 tag hash (required unless --main-t-from or --score-from)",
    )
    p.add_argument(
        "--cache-from",
        nargs="*",
        default=[],
        help="extra finished score run IDs to seed --cache-from",
    )
    p.add_argument(
        "--lr-A1", dest="lr_a1", type=float, default=None, help="A1 A26 LR if overridden"
    )
    p.add_argument(
        "--lr-Bt", dest="lr_bt", type=float, default=None, help="Bt A26 LR if overridden"
    )
    p.add_argument(
        "--exclude", nargs="*", default=[], help="training or NLL run IDs to exclude from discovery"
    )
    p.add_argument(
        "--no-score", action="store_true", help="generate only; score later via --score-from"
    )
    p.add_argument("--score-from", default=None, help="resume/score an earlier ablA26-eval job")
    p.add_argument("--no-push", action="store_true")
    p.add_argument(
        "--check-only", action="store_true", help="CPU-only pre-flight checks, then exit"
    )
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)

    if a.no_score and a.score_from:
        raise SystemExit("--no-score and --score-from exclude each other")
    if len(set(a.gpus)) != len(a.gpus):
        raise SystemExit(f"--gpus repeats a card: {a.gpus}")
    if a.f6_tag and not F6_RE.match(a.f6_tag):
        raise SystemExit(f"--f6-tag must be a 40-hex commit hash, got {a.f6_tag!r}")

    import signal

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)

    from vlsft import paths
    from vlsft.train import load_cfg

    cfgs = {arm: load_cfg(arm, "ablation", False) for arm in ARMS}
    if not a.score_from:
        check_ablation_keys(cfgs["A1"], GEN_KEYS, "generation")
    if not a.no_score:
        check_ablation_keys(cfgs["A1"], SCORE_KEYS, "scoring")
    root = paths.resolve_server_root(cfgs["A1"], a.server_root)

    busy = running_main_activity(root)
    if busy:
        raise SystemExit(f"STOP: main-run jobs still running (D-052): {', '.join(busy)}")

    f6_tag = a.f6_tag
    initial_caches: list[str] = []
    if a.main_t_from:
        ctx = load_main_t_context(root, a.main_t_from)
        if f6_tag and f6_tag != ctx["f6_tag"]:
            raise SystemExit(
                f"--f6-tag {f6_tag} != --main-t-from {a.main_t_from}'s f6_tag {ctx['f6_tag']}"
            )
        f6_tag = ctx["f6_tag"]
        initial_caches.extend(ctx["cache_runs"])
    if not a.score_from and not f6_tag:
        raise SystemExit(
            "A26 test evaluation needs --main-t-from <main-mgent-...> or --f6-tag <40-hex> "
            "(analysis plan §17 F6: no test outputs before F6)"
        )
    if a.cache_from:
        initial_caches.extend(validate_cache_runs(root, a.cache_from))

    lr_override = {"A1": a.lr_a1, "Bt": a.lr_bt}
    if a.check_only:
        if a.score_from:
            prev = load_earlier(root, a.score_from, "<check-only>")
            if f6_tag and prev.get("f6_tag") and f6_tag != prev["f6_tag"]:
                raise SystemExit(
                    f"--f6-tag {f6_tag} != --score-from {a.score_from}'s f6_tag {prev['f6_tag']}"
                )
            pviews = prev.get("views", list(VIEWS))
            missing = missing_aft_passes(prev.get("models", []), prev.get("gens", []), pviews)
            if missing:
                raise SystemExit(
                    f"STOP: --score-from {a.score_from} lacks {len(missing)} planned pass(es)"
                )
            earlier = {x["gen_run"] for x in prev.get("scores", []) if x.get("result") == "done"}
            todo = ordered_to_score(prev.get("gens", []), earlier)
            print(
                f"A26 eval --score-from check OK: {len(prev.get('models', []))} models, "
                f"{len(todo)} passes remaining to score (views {pviews})",
                flush=True,
            )
            return 0
        models = pick_aft_models(cfgs, root, lr_override=lr_override, exclude=a.exclude)
        passes = plan_aft_passes(models, a.views)
        n_caches = len(dict.fromkeys(initial_caches))
        print(
            f"A26 eval check OK: {len(models)} models, {len(passes)} passes "
            f"(views {list(dict.fromkeys(a.views))}), {n_caches} seeded caches",
            flush=True,
        )
        return 0

    return aft_eval_job(
        cfgs,
        root,
        a,
        f6_tag=f6_tag,
        initial_caches=initial_caches,
        lr_override=lr_override,
        exclude=a.exclude,
    )


if __name__ == "__main__":
    sys.exit(main())
