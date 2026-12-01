"""Main-run generation and scoring as one job (CLAUDE.md rule 12; track main-gen-score, 2026-11-30).

Each pass is still its own job and run folder (rule 27): ``python -m vlsft.generate`` per pass,
``score/score.py gen`` per generation run (in ``envs/score``, chained with ``--cache-from``), and
for the V stage the frozen D-231 read ``python -m vlsft.d023_read --mode final``. This driver
picks the checkpoints, runs the jobs on both GPUs, writes one report
``analysis/main-mgen<stage>-<time>/main_gen_summary.txt`` + ``main_gen_result.json``, and pushes.

1. **Models and checkpoints** (D-031, D-141 item 4): for each arm and each seed in ``seeds.main``,
   the one finished phase-``main`` training run at the arm's decided LR and schedule (D-262), with
   its F5 job; the checkpoint is the lowest teacher-forced V loss over the half-epoch checkpoints,
   by P7's own reader (``vlsft.p7.build_runs``; ties -> the earlier checkpoint). D-055's
   pre-registered merger-1e-4 run (``run_kind`` set) is never picked (D-055: "never used to choose
   a model"). Every run must have all its half-epoch checkpoints, including the final one (e5,
   D-238's pre-flight).
2. **Stage V** (plan §13.2; D-231 item 2: "the final models' five seeds on V, both conditions,
   before the test set opens"): A1 with its image and without (type (i)), plus D-073's
   identical-settings rerun of A1's real-image pass on the same card (``--repeat 2``), for ε.
   All passes of a seed run on one card, one card per lane (seeds alternate over the cards).
3. **Stage T** (T20 + T10, D-196): only with ``--f6-tag``, the hash of the user's F6 tag of the
   analysis plan (plan §17: "F6, final tag, before any main-run test output"). A1 real and no
   image, Bt in its own condition, at the pick and at the final checkpoint e5 (D-238, report-only;
   not repeated when the pick is e5). The medoid, donor and N5 flip passes are separate jobs
   whose code is not on ``main`` yet (listed in the report).
4. **Cap-hit / empty counts** (D-093, D-240): read from each pass's ``gen_summary.json``.
5. **Scoring** in ``envs/score`` at stage ``main`` (refuses until P2's scoring keys are decided,
   D-262), one job per generation run, two lanes (one per card), each with ``--cache-from`` of
   every score job this driver finished before it.
6. **D-231 read** (V stage only): ``vlsft.d023_read --mode final`` on the ten A1 primary passes'
   score runs (never the rerun).

Every step runs under the stall watchdog (rule 36, ``vlsft.watchdog``); a stopped or failed step's
run folders (announced through ``VLSFT_JOB_ANNOUNCE``) are marked ``failed``, never left
``running``. Pushing comes after STATUS and the report are final and warns only.

    python -m vlsft.main_gen --stage V --gpus 0 1
    python -m vlsft.main_gen --stage V --gpus 0 1 --no-score          # before P2 has passed
    python -m vlsft.main_gen --stage V --gpus 0 1 --score-from <that job's analysis ID>
    python -m vlsft.main_gen --stage T --gpus 0 1 --f6-tag <40-hex hash>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, watchdog

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("main_gen")
SCORE_ENV = "/opt/dlproject/envs/score"  # D-173 (code/CLAUDE.md)
ARMS = ("A1", "Bt")
OWN_CONDITION = {"A1": "real", "Bt": "no_image"}
STAGE_PASSES = {  # per arm: the (condition, repeat) passes of each stage
    "V": {"A1": (("real", None), ("no_image", None), ("real", 2))},
    "T": {"A1": (("real", None), ("no_image", None)), "Bt": (("no_image", None),)},
}
STAGE_SLICES = {"V": ("V",), "T": ("T20", "T10")}
NOT_BUILT_T = (
    "medoid (D-149, D-185; track p8-guards)",
    "donor opposite/same label + image_grid_thw (D-039, D-245, D-255; track final-analysis-code)",
    "teacher-forced dlogP and probe features (D-255 §7.10-7.11; track final-analysis-code)",
    "N5 flip (D-110, D-122; C-2)",
)
F6_RE = re.compile(r"^[0-9a-f]{40}$")


class MainGenError(RuntimeError):
    """A main-run model, pass or step is missing, ambiguous or failed."""


def say(msg: str) -> None:
    text = f"=== {time.strftime('%H:%M:%S')} {msg}"
    print(text, flush=True)
    log.info(msg)


# ----- 1. models and checkpoints -----


def sensitivity_runs(runs_dir: Path, *, arm: str, seed: int, phase: str) -> list[str]:
    """Training runs of this arm/seed/phase with a ``run_kind`` (D-055's run): never picked."""
    out = []
    for meta_path in sorted(runs_dir.glob("*/train_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("arm"), int(meta.get("seed", -1)), meta.get("phase")) != (arm, seed, phase):
            continue
        if meta.get("run_kind"):
            out.append(meta_path.parent.name)
    return out


def expected_checkpoints(meta: Mapping[str, Any]) -> list[str]:
    save, last = int(meta["save_steps"]), int(meta["max_steps"])
    if save <= 0 or last % save:
        raise MainGenError(f"{meta.get('run_id')}: max_steps {last} is not a multiple of {save}")
    return [f"checkpoint-{s}" for s in range(save, last + 1, save)]


def pick_models(
    cfgs: Mapping[str, Any], root: Path, *, phase: str = "main"
) -> list[dict[str, Any]]:
    """One model per arm and seed: its training run, F5 run, picked and final checkpoints."""
    from vlsft import model as M
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of
    from vlsft.p8 import checkpoint_name

    runs_dir = root / "runs"
    out = []
    for arm in ARMS:
        cfg = cfgs[arm]
        lr, sched = float(cfg.get("optim.lr")), cfg.get("sched.type")
        v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
        for seed in cfg.get("seeds.main"):
            seed = int(seed)
            skip = sensitivity_runs(runs_dir, arm=arm, seed=seed, phase=phase)
            pairs, skipped = find_runs(
                runs_dir, arm=arm, sched=sched, seed=seed, phase=phase, exclude=skip
            )
            hit = [p for p in pairs if float(p.lr) == lr]
            if len(hit) != 1 or len(pairs) != 1:
                raise MainGenError(
                    f"{arm} s{seed}: {len(hit)} finished {phase} run(s) at LR {lr:g} {sched} "
                    f"(all LRs: {[p.lr for p in pairs]}; skipped: {skipped}); need exactly one"
                )
            p = hit[0]
            saved = json.loads((p.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
            want = expected_checkpoints(p.meta)
            if sorted(saved) != sorted(want):
                raise MainGenError(f"{p.train.name}: checkpoints {sorted(saved)} != {want}")
            missing = [c for c in want if not (p.train / "checkpoints" / c).is_dir()]
            if missing:
                raise MainGenError(f"{p.train.name}: checkpoint folders missing: {missing}")
            _, _, table, _ = build_runs([p], v_uids, flag_settings(cfg))
            row = table[0]
            if row["best_epoch"] is None:
                raise MainGenError(f"{p.train.name}: no finite V loss at any checkpoint")
            pick = checkpoint_name(row["best_epoch"], int(p.meta["steps_per_epoch"]), saved)
            out.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "train_run": p.train.name,
                    "nll_run": p.nll.name,
                    "best_epoch": row["best_epoch"],
                    "best_loss": row["best_loss"],
                    "checkpoint": pick,
                    "final_checkpoint": want[-1],
                    "excluded_sensitivity_runs": skip,
                }
            )
    return out


# ----- 2-3. the passes -----


@dataclass(frozen=True)
class Pass:
    arm: str
    seed: int
    train_run: str
    checkpoint: str
    slice: str
    condition: str
    repeat: int | None
    view: str  # "pick" or "e5" (D-238)

    @property
    def label(self) -> str:
        r = f" r{self.repeat}" if self.repeat else ""
        where = f"{self.slice} {self.condition}{r} {self.view} {self.checkpoint}"
        return f"{self.arm} s{self.seed} {where}"


def plan_passes(models: Sequence[Mapping[str, Any]], stage: str) -> list[Pass]:
    """Every pass of the stage, in a fixed order (seed, slice, view, condition)."""
    out = []
    for m in sorted(models, key=lambda m: (m["seed"], ARMS.index(m["arm"]))):
        conds = STAGE_PASSES[stage].get(m["arm"], ())
        views = [("pick", m["checkpoint"])]
        if stage == "T" and m["final_checkpoint"] != m["checkpoint"]:
            views.append(("e5", m["final_checkpoint"]))  # D-238; not repeated when pick = e5
        for slice_ in STAGE_SLICES[stage]:
            for view, ckpt in views:
                for cond, rep in conds:
                    out.append(
                        Pass(m["arm"], m["seed"], m["train_run"], ckpt, slice_, cond, rep, view)
                    )
    return out


def lanes(passes: Sequence[Pass], gpus: Sequence[str]) -> dict[str, list[Pass]]:
    """All passes of a seed on one card (D-073: the rerun on the card of its original); seeds go
    round-robin over the cards in ascending order."""
    seeds = sorted({p.seed for p in passes})
    card = {s: gpus[i % len(gpus)] for i, s in enumerate(seeds)}
    out: dict[str, list[Pass]] = {g: [] for g in gpus}
    for p in passes:
        out[card[p.seed]].append(p)
    return {g: ps for g, ps in out.items() if ps}


def gen_cmd(p: Pass, root: Path) -> list[str]:
    cmd = [sys.executable, "-m", "vlsft.generate", "--train-run", str(root / "runs" / p.train_run)]
    cmd += ["--checkpoint", p.checkpoint, "--slice", p.slice, "--condition", p.condition]
    return cmd + (["--repeat", str(p.repeat)] if p.repeat else [])


def score_cmd(gen_id: str, cache_from: Sequence[str], out_file: Path, gpu: str) -> list[str]:
    """One scoring job at stage main (no ``--pilot``); score.py sets CUDA from ``--device``."""
    from vlsft.p2 import UV_SCORE

    cmd = [*UV_SCORE, "python", str(REPO / "score" / "score.py"), "--stage", "main"]
    cmd += ["--device", f"cuda:{gpu}", "--out-file", str(out_file), "gen", "--runs", gen_id]
    return cmd + (["--cache-from", *cache_from] if cache_from else [])


# ----- running one watched step -----

STOPPED: list[str] = []  # run folders this driver marked failed
_STOP_LOCK = threading.Lock()
ABORT = threading.Event()  # set when the driver is stopped: every lane stops its running step


class Aborted(RuntimeError):
    """The driver was stopped (signal or another lane's stall) while this step ran."""


def _probe(pid: int) -> float | None:
    """The watchdog's CPU probe, which also stops the step when the driver aborts (it runs in
    ``run_watched``'s loop, whose exception path stops the step's process group)."""
    if ABORT.is_set():
        raise Aborted("the driver is stopping")
    return watchdog.tree_cpu_seconds(pid)


def mark_announced(announce: Path, reason: str) -> list[str]:
    """Mark every folder a stopped step announced as failed, if it still says ``running``."""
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
        except OSError:  # a closed terminal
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
    """Run one job watched (rule 36); return the folder it wrote to ``--out-file`` (None on
    failure) and its seconds. A failed, stalled or interrupted job's folder never stays running."""
    fd, out = tempfile.mkstemp(prefix="mgen-out-", suffix=".txt")
    os.close(fd)
    fd, ann = tempfile.mkstemp(prefix="mgen-ann-", suffix=".txt")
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
        mark_announced(Path(ann), "stalled; stopped by the main_gen watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:  # Ctrl-C, SIGHUP/SIGTERM: run_watched stopped the step
        mark_announced(Path(ann), f"stopped: {type(exc).__name__} in the main_gen driver")
        raise
    finally:
        Path(out).unlink(missing_ok=True)
        Path(ann).unlink(missing_ok=True)


def run_lanes(
    work: Mapping[str, Sequence[Any]], one: Callable[[str, Any], dict[str, Any]]
) -> list[dict[str, Any]]:
    """Each card's items in order, the cards in parallel; one item's failure doesn't stop its lane
    (it is recorded); a stall or interrupt stops everything."""
    results: dict[str, list[dict[str, Any]]] = {g: [] for g in work}
    errors: list[BaseException] = []

    def lane(gpu: str) -> None:
        for item in work[gpu]:
            if errors or ABORT.is_set():
                return
            try:
                results[gpu].append(one(gpu, item))
            except BaseException as e:  # re-raised in the main thread
                errors.append(e)
                return

    threads = [threading.Thread(target=lane, args=(g,), daemon=True) for g in work]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=1.0)
                if errors:
                    ABORT.set()  # a stall in one lane stops the other lane's step too
    except BaseException:  # Ctrl-C / SIGHUP / SIGTERM in the main thread
        ABORT.set()
        for t in threads:  # each lane's step is stopped at its next poll; folders get marked
            t.join(timeout=watchdog.POLL_S + watchdog.KILL_WAIT_S + 30)
        raise
    if errors:
        raise errors[0]
    return [r for g in work for r in results[g]]


# ----- the job -----


def gen_env(gpu: str) -> dict[str, str]:
    return {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONDONTWRITEBYTECODE": "1"}


def generate_all(passes: Sequence[Pass], root: Path, gpus: Sequence[str], logs: Path) -> list[dict]:
    def one(gpu: str, p: Pass) -> dict[str, Any]:
        say(f"gen {p.label} on cuda:{gpu}")
        folder, secs = run_step(
            gen_cmd(p, root), env=gen_env(gpu), log_file=logs / f"gen-cuda{gpu}.log", label=p.label
        )
        rec: dict[str, Any] = {**asdict(p), "gpu": gpu, "seconds": round(secs)}
        if folder is None:
            rec["gen_run"], rec["result"] = None, "failed (see the lane log)"
            say(f"gen FAILED: {p.label}")
            return rec
        rec["gen_run"] = folder.name
        summ = json.loads((folder / "gen_summary.json").read_text("utf-8"))
        rec.update({k: summ.get(k) for k in ("n", "cap_hits", "empty")})
        rec["result"] = "done"
        say(f"gen done: {p.label}: {folder.name}, n {rec['n']}, cap {rec['cap_hits']}")
        return rec

    return run_lanes(lanes(passes, gpus), one)


def score_all(
    gen_ids: Sequence[str], root: Path, gpus: Sequence[str], logs: Path, work_dir: Path
) -> list[dict]:
    from vlsft.p2 import prepare_scorers, score_env

    scorers = prepare_scorers(root, logs / "scorers_copy.log", work_dir)
    done: list[str] = []
    lock = threading.Lock()
    per_gpu: dict[str, list[str]] = {g: [] for g in gpus}
    for i, gid in enumerate(gen_ids):
        per_gpu[gpus[i % len(gpus)]].append(gid)

    def one(gpu: str, gid: str) -> dict[str, Any]:
        with lock:
            cache = list(done)
        folder, secs = run_step(
            score_cmd(gid, cache, Path("PLACEHOLDER"), gpu),
            env=score_env(root, gpu, scorers),
            log_file=logs / f"score-cuda{gpu}.log",
            label=f"score {gid}",
        )
        rec = {"gen_run": gid, "gpu": gpu, "seconds": round(secs), "cache_from": len(cache)}
        if folder is None:
            rec["score_run"], rec["result"] = None, "failed (see the lane log)"
            say(f"score FAILED: {gid}")
            return rec
        with lock:
            done.append(folder.name)
        rec["score_run"], rec["result"] = folder.name, "done"
        say(f"scored {gid}: {folder.name} ({secs:.0f} s)")
        return rec

    return run_lanes({g: ids for g, ids in per_gpu.items() if ids}, one)


def d023_ids(gens: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ten A1 V primary passes' score runs (real and no image, no rerun) for D-231's read."""
    by_gen = {s["gen_run"]: s.get("score_run") for s in scores}
    ids = [
        by_gen.get(g["gen_run"])
        for g in gens
        if g["arm"] == "A1" and g["slice"] == "V" and g["view"] == "pick" and not g["repeat"]
    ]
    if not ids or any(i is None for i in ids):
        raise MainGenError(
            "D-231 read skipped: not every A1 V primary pass was generated and scored"
        )
    return ids


def cap_read(gens: Sequence[Mapping[str, Any]], cap_rate: float) -> list[dict[str, Any]]:
    """D-093: more than ``cap_rate`` of a pass's outputs at the cap -> inspect each hit first."""
    out = []
    for g in gens:
        if g.get("n"):
            rate = g["cap_hits"] / g["n"]
            out.append(
                {
                    "gen_run": g["gen_run"],
                    "cap_hits": g["cap_hits"],
                    "n": g["n"],
                    "empty": g["empty"],
                    "inspect": rate > cap_rate,
                }
            )
    return out


def report(rec: Mapping[str, Any]) -> str:
    lines = [f"# Main-run generation and scoring, stage {rec['stage']}", ""]
    if rec.get("f6_tag"):
        lines.append(f"- F6 tag of the analysis plan: `{rec['f6_tag']}`")
    lines.append(f"- code: `{rec.get('code', '?')}`")
    if rec.get("models"):
        lines += [
            "",
            "## Models (D-031 pick; D-238 final)",
            "| arm | seed | training run | pick | best epoch | final |",
            "|---|---|---|---|---|---|",
        ]
        for m in rec["models"]:
            lines.append(
                f"| {m['arm']} | {m['seed']} | `{m['train_run']}` | {m['checkpoint']} | "
                f"{m['best_epoch']:g} | {m['final_checkpoint']} |"
            )
    if rec.get("gens"):
        lines += [
            "",
            "## Generation passes",
            "| pass | run | n | cap hits | empty | result |",
            "|---|---|---|---|---|---|",
        ]
        for g in rec["gens"]:
            r = f" r{g['repeat']}" if g["repeat"] else ""
            lines.append(
                f"| {g['arm']} s{g['seed']} {g['slice']} {g['condition']}{r} {g['view']} | "
                f"`{g['gen_run']}` | {g.get('n')} | {g.get('cap_hits')} | {g.get('empty')} | "
                f"{g['result']} |"
            )
    if rec.get("cap_read"):
        hits = [c for c in rec["cap_read"] if c["inspect"]]
        lines += [
            "",
            f"**D-093 cap-hit read (> {rec['cap_rate']:g} of a pass at max_new_tokens -> inspect "
            f"each hit first):** "
            + (
                ", ".join(f"`{c['gen_run']}` {c['cap_hits']}/{c['n']}" for c in hits)
                or "no pass above"
            ),
        ]
    if rec.get("scores"):
        lines += ["", "## Score runs", "| gen run | score run | result |", "|---|---|---|"]
        for s in rec["scores"]:
            lines.append(f"| `{s['gen_run']}` | `{s['score_run']}` | {s['result']} |")
    for k, title in (("score_note", "Scoring"), ("d023", "D-231 read")):
        if k in rec:
            lines += ["", f"**{title}:** {rec[k]}"]
    if rec.get("stage") == "T":
        lines += [
            "",
            "**Not run here (code not on main yet; separate jobs):** " + "; ".join(NOT_BUILT_T),
        ]
    if rec.get("stopped_folders"):
        lines += ["", f"Run folders marked failed: {', '.join(rec['stopped_folders'])}"]
    if rec.get("error"):
        lines += [
            "",
            f"**STOPPED:** {rec['error']}",
            "Finished passes are kept and pushed; a finished job is never re-run (rule 27). "
            "Unscored passes of a --no-score job: `python -m vlsft.main_gen --stage <S> "
            "--gpus 0 1 --score-from <its analysis ID>`.",
        ]
    return "\n".join(lines) + "\n"


def main_gen_job(cfgs: Mapping[str, Any], root: Path, a: argparse.Namespace) -> int:
    cfg = cfgs["A1"]
    code_pin = runs.pin_code(REPO)  # every job of this chain runs the same commit
    STOPPED.clear()
    aid = runs.build_analysis_id(phase="main", what=f"mgen{a.stage.lower()}")
    rec: dict[str, Any] = {"stage": a.stage, "gpus": list(a.gpus), "code": code_pin}
    if a.f6_tag:
        rec["f6_tag"] = a.f6_tag
    folder = runs.create_job_folder(root / "analysis", aid)
    handler: logging.Handler | None = None
    code = 1
    sources: list[str] = []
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
        logs = folder  # lane logs sit in the folder (log names end .log; never pushed)
        if a.score_from:  # score the passes of an earlier --no-score job (same stage)
            prev = json.loads(
                (root / "analysis" / a.score_from / "main_gen_result.json").read_text("utf-8")
            )
            if prev.get("stage") != a.stage or "scores" in prev:
                raise MainGenError(
                    f"{a.score_from}: stage {prev.get('stage')}, scored "
                    f"{'scores' in prev}; --score-from needs an unscored stage-{a.stage} job"
                )
            rec["score_from"] = a.score_from
            rec["models"], rec["gens"] = prev.get("models", []), prev.get("gens", [])
            for k in ("cap_rate", "cap_read", "f6_tag"):
                if k in prev:
                    rec[k] = prev[k]
            gen_ids = [g["gen_run"] for g in rec["gens"] if g["gen_run"]]
            sources.append(a.score_from)
        else:
            rec["models"] = pick_models(cfgs, root)
            sources += [m["train_run"] for m in rec["models"]]
            sources += [m["nll_run"] for m in rec["models"]]
            passes = plan_passes(rec["models"], a.stage)
            say(f"{len(passes)} passes on cards {list(a.gpus)}")
            rec["gens"] = generate_all(passes, root, a.gpus, logs)
            gen_ids = [g["gen_run"] for g in rec["gens"] if g["gen_run"]]
            rec["cap_rate"] = float(cfg.get("p9_gates.cap_hit_rate"))
            rec["cap_read"] = cap_read(rec["gens"], rec["cap_rate"])
        sources += gen_ids
        if not a.score_from:
            rec["made"] = list(gen_ids)
        failed = [g for g in rec["gens"] if g["result"] != "done"]
        if a.no_score:
            rec["score_note"] = f"not run (--no-score); score these passes with --score-from {aid}"
        else:
            work = folder / "work"
            work.mkdir()
            rec["scores"] = score_all(gen_ids, root, a.gpus, logs, work)
            scored = [s["score_run"] for s in rec["scores"] if s["score_run"]]
            sources += scored
            rec.setdefault("made", []).extend(scored)
            failed += [s for s in rec["scores"] if s["result"] != "done"]
            if a.stage == "V" and rec["gens"]:
                try:
                    ids = d023_ids(rec["gens"], rec["scores"])
                    d023, _ = run_step(
                        [
                            sys.executable,
                            "-m",
                            "vlsft.d023_read",
                            "--mode",
                            "final",
                            "--score",
                            *ids,
                        ],
                        env=gen_env(a.gpus[0]),
                        log_file=logs / "d023.log",
                        label="D-231 read",
                    )
                    rec["d023"] = f"`{d023.name}`" if d023 else "FAILED (see d023.log)"
                    if d023:
                        sources.append(d023.name)
                        rec.setdefault("made", []).append(d023.name)
                    else:
                        failed.append({"step": "d023"})
                except MainGenError as e:
                    rec["d023"] = str(e)
                    failed.append({"step": "d023"})
        if failed:
            raise MainGenError(f"{len(failed)} step(s) failed; the report lists them")
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"main_gen STOPPED: {rec['error']}")
    except BaseException as e:  # Ctrl-C, SIGHUP/SIGTERM (as SystemExit): record, then re-raise
        rec["error"] = f"{type(e).__name__}: {e}"
        log.error("main_gen STOPPED: %s", rec["error"])
        raise
    finally:
        from vlsft.p2 import _ignore_stop_signals, _restore_signals

        old = _ignore_stop_signals()  # a second signal must not cut the cleanup short
        try:
            if STOPPED:
                rec["stopped_folders"] = list(STOPPED)
            if sources:
                runs.write_sources(folder, sources)
            (folder / "main_gen_summary.txt").write_text(report(rec), encoding="utf-8")
            (folder / "main_gen_result.json").write_text(
                json.dumps(rec, indent=2, default=str) + "\n", "utf-8"
            )
        except BaseException as e2:  # a failed report write is never `done`
            code = 1
            rec["error"] = f"{rec.get('error') or 'finished'}; then the report write failed: {e2}"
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
    if not a.no_push:  # only folders this job made (training and F5 runs are main-run's)
        push_all(root, [*rec.get("made", []), aid])
    print(report(rec), flush=True)
    print(f"main_gen {'done' if code == 0 else 'STOPPED'}: analysis/{aid}", flush=True)
    return code


def push_all(root: Path, ids: Sequence[str]) -> None:
    """Push each folder watched; warns only (STATUS and the report are already final)."""
    push = REPO / "scripts" / "push_results.sh"
    push_log = root / "scratch" / f"main-gen-push-{time.strftime('%Y%m%d-%H%M%S')}.log"
    push_log.parent.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        try:
            prc, _ = watchdog.run_watched(
                ["bash", str(push), rid],
                env=dict(os.environ),
                log_file=push_log,
                cwd=REPO,
                label=f"push {rid}",
                say=say,
                kill_s=float("inf"),
            )
        except Exception as e:  # one failed push never skips the rest
            say(f"push of {rid}: {type(e).__name__}: {e}")
            prc = -1
        if prc:
            say(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.main_gen", description=__doc__.splitlines()[0]
    )
    p.add_argument("--stage", choices=sorted(STAGE_PASSES), required=True)
    p.add_argument("--gpus", nargs="+", default=["0", "1"], help="cards; seeds alternate over them")
    p.add_argument("--f6-tag", default=None, help="stage T only: the analysis plan's F6 tag hash")
    p.add_argument("--no-score", action="store_true", help="generate only (before P2 has passed)")
    p.add_argument("--score-from", default=None, help="score an earlier --no-score job's passes")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    if a.stage == "T" and not (a.f6_tag and F6_RE.match(a.f6_tag)):
        raise SystemExit(
            "stage T writes main-run test outputs: it needs --f6-tag <40-hex hash of the user's F6 "
            "tag> (analysis plan §17: 'F6, final tag, before any main-run test output')"
        )
    if a.stage != "T" and a.f6_tag:
        raise SystemExit("--f6-tag is for stage T only")
    if a.no_score and a.score_from:
        raise SystemExit("--no-score and --score-from exclude each other")
    if len(set(a.gpus)) != len(a.gpus):
        raise SystemExit(f"--gpus repeats a card: {a.gpus}")
    import signal

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)
    from vlsft.train import load_cfg

    cfgs = {arm: load_cfg(arm, "main", False) for arm in ARMS}
    root = a.server_root or Path(cfgs["A1"].get("paths.server_root"))
    return main_gen_job(cfgs, root, a)


if __name__ == "__main__":
    sys.exit(main())
