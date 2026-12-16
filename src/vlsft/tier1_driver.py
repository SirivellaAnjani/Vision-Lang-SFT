"""Tier-1 zero-training follow-up driver (N1, N8, N3a, N5) as one resumable job (CLAUDE.md rule 12).

Each generation, N1 baseline, and scoring pass still writes its own fail-if-exists ``runs/tier1-*``
folder (rule 27), watched for stalls (rule 36):
- ``N1``: CPU-only baselines (``copy_findings``, ``lead1_findings``, ``normal_template`` from R);
- ``N8``: all-black image pass across all 5 main A1 seeds at picked ``checkpoint-240`` (T = 962);
- ``N3a``: untuned base ``Qwen2.5-VL-3B-Instruct`` across 4 conditions (``real``, ``no_image``,
  ``medoid``, ``opposite_label``) on T = 962;
- ``N5``: horizontally mirrored frontal pass across all 5 main A1 seeds at ``checkpoint-240``
  on T = 962.

Every finished pass is scored in ``envs/score`` (``score/score.py --stage main --phase tier1 gen``)
seeded with ``--cache-from`` pointing to all finished Stage-V + Stage-T score caches PLUS earlier
Tier-1 score caches (reusing cached GREEN/RadGraph/CheXbert entries with zero I-C2 drift).

Supports running all 4 tracks in one job (``--tracks all``) OR splitting into parallel 1-GPU Slurm
jobs (``--tracks N8``, ``--tracks N5``, ``--tracks N1``, ``--tracks N3a``) and resuming via
``--resume-from <tier1-driver-...>``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlsft import manifest, paths, runs, tier1_n1, watchdog
from vlsft import model as M
from vlsft.main_gen import (
    GEN_KEYS,
    check_score_keys,
    gen_env,
    mark_announced,
    say,
)
from vlsft.p2 import _ignore_stop_signals, _restore_signals, score_env, score_python_prefix
from vlsft.train import load_cfg

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("tier1_driver")
PHASE = "tier1"
VALID_TRACKS = ("N1", "N8", "N3a", "N5")
N3A_CONDITIONS = ("real", "no_image", "medoid", "opposite_label")
_SCORE_VARIANT_MAP = {
    ("N8", "black"): "n8-black",
    ("N5", "flipped"): "n5-flip",
    ("N3a", "real"): "n3a-real",
    ("N3a", "no_image"): "n3a-noimg",
    ("N3a", "medoid"): "n3a-med",
    ("N3a", "opposite_label"): "n3a-opp",
    ("N1", "copy_findings"): "n1-copy",
    ("N1", "lead1_findings"): "n1-lead1",
    ("N1", "normal_template"): "n1-tmpl",
}


class Tier1DriverError(RuntimeError):
    """A Tier-1 driver pre-flight check, pass, or scoring step failed."""


class Tier1Aborted(RuntimeError):
    """The Tier-1 driver is stopping (signal or sibling lane fatal error)."""


@dataclass(frozen=True)
class Tier1Pass:
    track: str  # "N1" | "N8" | "N3a" | "N5"
    kind: str  # "n1" | "trained" | "base"
    arm: str
    seed: int
    condition: str  # for N1: baseline name ("copy_findings", "lead1_findings", "normal_template")
    train_run: str | None = None
    checkpoint: str | None = None
    donor_map: str | None = None

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.track, self.arm, self.seed, self.condition)

    @property
    def label(self) -> str:
        if self.kind == "n1":
            return f"{self.track} {self.arm} {self.condition}"
        if self.kind == "base":
            return f"{self.track} base T {self.condition}"
        return f"{self.track} {self.arm} s{self.seed} T {self.condition} {self.checkpoint}"


def parse_tracks(raw: Sequence[str]) -> list[str]:
    """Parse ``--tracks`` accepting space- or comma-separated track names or ``all``."""
    tokens: list[str] = []
    for item in raw:
        for tok in re.split(r"[,\s]+", item):
            t = tok.strip()
            if t:
                tokens.append(t)
    if not tokens or "all" in [t.lower() for t in tokens]:
        return list(VALID_TRACKS)
    out: list[str] = []
    for t in tokens:
        if t not in VALID_TRACKS:
            raise Tier1DriverError(f"unknown track {t!r}; expected {VALID_TRACKS} or 'all'")
        if t not in out:
            out.append(t)
    return out


def driver_what(tracks: Sequence[str]) -> str:
    """Unique, ``WHAT_RE``-safe analysis tag per track selection (avoids parallel collisions)."""
    if tuple(tracks) == VALID_TRACKS:
        return "driverall"
    return "driver" + "".join(t.lower() for t in tracks)


def score_variant(p: Tier1Pass) -> str:
    """Short, unique, ``VARIANT_RE``-safe scoring run variant per Tier-1 pass."""
    mapped = _SCORE_VARIANT_MAP.get((p.track, p.condition))
    if mapped is not None:
        return mapped
    slug = re.sub(r"[^a-z0-9]+", "", p.condition.lower())[:8] or "x"
    return f"{p.track.lower()}-{slug}"


def load_main_context(root: Path, *, t_from: str, v_from: str) -> dict[str, Any]:
    """Extract the 5 main A1 picked checkpoints, donor_map, and all finished V+T score caches."""
    t_dir = root / "analysis" / t_from
    v_dir = root / "analysis" / v_from
    for label, d in (("--t-from", t_dir), ("--v-from", v_dir)):
        if not (d / "main_gen_result.json").is_file():
            raise Tier1DriverError(f"{label} {d.name}: missing main_gen_result.json")
        if not (d / runs.STATUS_FILE).is_file() or runs.read_status(d) != runs.DONE:
            raise Tier1DriverError(f"{label} {d.name}: STATUS is not done")
    t_rec = json.loads((t_dir / "main_gen_result.json").read_text(encoding="utf-8"))
    v_rec = json.loads((v_dir / "main_gen_result.json").read_text(encoding="utf-8"))
    if t_rec.get("stage") != "T":
        raise Tier1DriverError(f"--t-from {t_from}: expected stage 'T', got {t_rec.get('stage')!r}")
    if v_rec.get("stage") != "V":
        raise Tier1DriverError(f"--v-from {v_from}: expected stage 'V', got {v_rec.get('stage')!r}")

    a1_models = sorted(
        (m for m in t_rec.get("models", []) if m.get("arm") == "A1" and not m.get("is_d055")),
        key=lambda m: int(m["seed"]),
    )
    if not a1_models:
        raise Tier1DriverError(f"--t-from {t_from}: no A1 main models found")
    donor_map = t_rec.get("donor_map")
    if not donor_map:
        raise Tier1DriverError(f"--t-from {t_from}: missing donor_map")

    caches: list[str] = []
    for rec in (v_rec, t_rec):
        for s in rec.get("scores", []):
            sid = s.get("score_run")
            if s.get("result") != "done" or not sid or sid in caches:
                continue
            sdir = root / "runs" / str(sid)
            if (
                (sdir / runs.STATUS_FILE).is_file()
                and runs.read_status(sdir) == runs.DONE
                and (sdir / "pair_cache.jsonl").is_file()
            ):
                caches.append(str(sid))
    return {
        "a1_models": a1_models,
        "donor_map": str(donor_map),
        "seed_caches": caches,
        "t_from": t_from,
        "v_from": v_from,
    }


def plan_tier1_passes(
    tracks: Sequence[str],
    *,
    a1_models: Sequence[Mapping[str, Any]],
    donor_map: str,
) -> list[Tier1Pass]:
    """Build the ordered list of Tier-1 passes for the requested tracks."""
    out: list[Tier1Pass] = []
    for tr in tracks:
        if tr == "N1":
            for bname, (arm, _) in tier1_n1.BASELINES.items():
                out.append(Tier1Pass(track="N1", kind="n1", arm=arm, seed=0, condition=bname))
        elif tr == "N8":
            for m in sorted(a1_models, key=lambda x: int(x["seed"])):
                out.append(
                    Tier1Pass(
                        track="N8",
                        kind="trained",
                        arm="A1",
                        seed=int(m["seed"]),
                        condition="black",
                        train_run=str(m["train_run"]),
                        checkpoint=str(m["checkpoint"]),
                    )
                )
        elif tr == "N3a":
            for cond in N3A_CONDITIONS:
                out.append(
                    Tier1Pass(
                        track="N3a",
                        kind="base",
                        arm="base",
                        seed=0,
                        condition=cond,
                        donor_map=donor_map if cond == "opposite_label" else None,
                    )
                )
        elif tr == "N5":
            for m in sorted(a1_models, key=lambda x: int(x["seed"])):
                out.append(
                    Tier1Pass(
                        track="N5",
                        kind="trained",
                        arm="A1",
                        seed=int(m["seed"]),
                        condition="flipped",
                        train_run=str(m["train_run"]),
                        checkpoint=str(m["checkpoint"]),
                    )
                )
        else:
            raise Tier1DriverError(f"unsupported track {tr!r}")
    return out


def gen_cmd(p: Tier1Pass, root: Path, out_file: Path) -> list[str]:
    if p.kind == "base":
        cmd = [
            sys.executable,
            "-m",
            "vlsft.generate",
            "--base-model",
            "--server-root",
            str(root),
            "--phase",
            PHASE,
            "--slice",
            "T",
            "--condition",
            p.condition,
            "--out-file",
            str(out_file),
        ]
    elif p.kind == "trained":
        assert p.train_run is not None and p.checkpoint is not None
        cmd = [
            sys.executable,
            "-m",
            "vlsft.generate",
            "--train-run",
            str(root / "runs" / p.train_run),
            "--checkpoint",
            p.checkpoint,
            "--phase",
            PHASE,
            "--slice",
            "T",
            "--condition",
            p.condition,
            "--out-file",
            str(out_file),
        ]
    else:
        raise Tier1DriverError(f"gen_cmd called for non-GPU pass {p.label}")
    if p.donor_map is not None:
        cmd += ["--donor-map", str(root / "runs" / p.donor_map)]
    return cmd


def score_cmd(
    gen_run_id: str,
    root: Path,
    cache_ids: Sequence[str],
    out_file: Path,
    gpu: str,
    *,
    variant: str = "all",
) -> list[str]:
    cmd = [
        *score_python_prefix(),
        str(REPO / "score" / "score.py"),
        "--stage",
        "main",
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
        gen_run_id,
        "--variant",
        variant,
    ]
    if cache_ids:
        cmd += ["--cache-from", *cache_ids]
    return cmd


def _discover_tier1_caches(root: Path, existing: Sequence[str]) -> list[str]:
    """Include every already-finished ``runs/tier1-score-*/pair_cache.jsonl`` for I-C2 reuse."""
    out = list(existing)
    seen = set(out)
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return out
    for d in sorted(runs_dir.glob("tier1-score-*")):
        if not d.is_dir() or d.name in seen:
            continue
        if (
            (d / runs.STATUS_FILE).is_file()
            and runs.read_status(d) == runs.DONE
            and (d / "pair_cache.jsonl").is_file()
        ):
            out.append(d.name)
            seen.add(d.name)
    return out


def _persist_driver_state(
    folder: Path,
    rec: dict[str, Any],
    planned: Sequence[Tier1Pass],
    gen_records: Mapping[tuple, dict[str, Any]],
    score_records: Mapping[str, dict[str, Any]],
    sources: Sequence[str],
) -> None:
    """Atomically flush ``tier1_driver_result.json`` + ``SOURCES`` after every completed pass."""
    rec["gens"] = [gen_records[p.key] for p in planned if p.key in gen_records]
    rec["scores"] = [
        score_records[str(g["gen_run"])]
        for g in rec["gens"]
        if g.get("gen_run") and str(g["gen_run"]) in score_records
    ]
    payload = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    tmp = folder / f".tier1_driver_result.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(folder / "tier1_driver_result.json")
    if sources:
        runs.write_sources(folder, list(dict.fromkeys(sources)))


def _run_watched_step(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    label: str,
    out_file: Path,
    announce: Path,
    stop: threading.Event,
    say_: Callable[[str], None],
    watched: Callable[..., tuple[int, float]] = watchdog.run_watched,
    poll_s: float = watchdog.POLL_S,
) -> tuple[int, str, float]:
    """Run one subprocess under the stall watchdog with abort probe & announced-folder cleanup."""

    def _probe(pid: int) -> float | None:
        if stop.is_set():
            raise Tier1Aborted("tier1_driver stopping")
        return watchdog.tree_cpu_seconds(pid)

    step_env = {**env, runs.ANNOUNCE_ENV: str(announce)}
    try:
        rc, secs = watched(
            list(cmd),
            env=step_env,
            log_file=log_file,
            cwd=REPO,
            label=label,
            say=say_,
            cpu_probe=_probe,
            poll_s=poll_s,
        )
    except watchdog.StallError:
        mark_announced(announce, "stalled; stopped by tier1_driver watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:
        mark_announced(announce, f"stopped: {type(exc).__name__} in tier1_driver")
        raise

    raw_out = out_file.read_text(encoding="utf-8").strip() if out_file.is_file() else ""
    run_id = Path(raw_out).name if raw_out else ""
    if rc != 0 or not run_id:
        mark_announced(announce, f"tier1_driver exit rc={rc}")
    return int(rc), run_id, round(float(secs), 1)


def _load_resume(
    root: Path, resume_ids: Sequence[str]
) -> tuple[dict[tuple, dict], dict[str, dict]]:
    """Load completed gen/n1 and score records from earlier ``tier1-driver-*`` analysis folders."""
    done_gens: dict[tuple, dict[str, Any]] = {}
    done_scores: dict[str, dict[str, Any]] = {}
    for aid in resume_ids:
        path = root / "analysis" / aid / "tier1_driver_result.json"
        if not path.is_file():
            raise Tier1DriverError(f"--resume-from {aid}: missing {path}")
        rec = json.loads(path.read_text(encoding="utf-8"))
        for g in rec.get("gens", []):
            gid = g.get("gen_run")
            if g.get("result") != "done" or not gid:
                continue
            gdir = root / "runs" / str(gid)
            if (gdir / runs.STATUS_FILE).is_file() and runs.read_status(gdir) == runs.DONE:
                key = (str(g["track"]), str(g["arm"]), int(g["seed"]), str(g["condition"]))
                done_gens[key] = dict(g)
        for s in rec.get("scores", []):
            gid, sid = s.get("gen_run"), s.get("score_run")
            if s.get("result") != "done" or not gid or not sid:
                continue
            sdir = root / "runs" / str(sid)
            if (sdir / runs.STATUS_FILE).is_file() and runs.read_status(sdir) == runs.DONE:
                done_scores[str(gid)] = dict(s)
    return done_gens, done_scores


def _assign_gpu_lanes(
    passes: Sequence[Tier1Pass], gpus: Sequence[str]
) -> dict[str, list[Tier1Pass]]:
    """Assign GPU passes to cards keeping each seed on one card (D-073) and balancing load."""
    groups: dict[tuple[str, int], list[Tier1Pass]] = {}
    for p in passes:
        gkey = ("base", 0) if p.kind == "base" else (p.arm, p.seed)
        groups.setdefault(gkey, []).append(p)
    lanes: dict[str, list[Tier1Pass]] = {g: [] for g in gpus}
    for _, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        card = min(gpus, key=lambda g: len(lanes[g]))
        lanes[card].extend(items)
    return lanes


def _verify_ready(cfg: Any, root: Path, passes: Sequence[Tier1Pass], *, no_score: bool) -> None:
    bad_gen = [
        f"{k} ({leaf.status})"
        for k in GEN_KEYS
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad_gen:
        raise Tier1DriverError(f"non-final generation keys: {', '.join(bad_gen)}")
    if not no_score:
        check_score_keys(cfg)
    for p in passes:
        if p.kind == "trained":
            assert p.train_run is not None and p.checkpoint is not None
            ckpt = root / "runs" / p.train_run / "checkpoints" / p.checkpoint
            if not ckpt.is_dir():
                raise Tier1DriverError(f"{p.label}: missing checkpoint {ckpt}")
        if p.donor_map is not None:
            dm = root / "runs" / p.donor_map
            if not (dm / runs.STATUS_FILE).is_file() or runs.read_status(dm) != runs.DONE:
                raise Tier1DriverError(f"{p.label}: donor_map {dm} not done")


def run_driver(
    cfg: Any,
    root: Path,
    *,
    t_from: str,
    v_from: str,
    tracks: Sequence[str],
    gpus: Sequence[str],
    no_score: bool = False,
    resume_from: Sequence[str] = (),
    check_only: bool = False,
    say_: Callable[[str], None] = say,
    watched: Callable[..., tuple[int, float]] = watchdog.run_watched,
    poll_s: float = watchdog.POLL_S,
) -> Path:
    ctx = load_main_context(root, t_from=t_from, v_from=v_from)
    planned = plan_tier1_passes(tracks, a1_models=ctx["a1_models"], donor_map=ctx["donor_map"])
    _verify_ready(cfg, root, planned, no_score=no_score)

    done_gens, done_scores = _load_resume(root, resume_from)
    if check_only:
        say_(
            f"tier1_driver check-only OK: tracks={list(tracks)} planned={len(planned)} "
            f"carried_gens={len(done_gens)} carried_scores={len(done_scores)} "
            f"seed_caches={len(ctx['seed_caches'])}"
        )
        return root / "analysis"

    code = runs.pin_code(REPO)
    aid = runs.build_analysis_id(phase=PHASE, what=driver_what(tracks))
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)

    rec: dict[str, Any] = {
        "analysis_id": aid,
        "phase": PHASE,
        "tracks": list(tracks),
        "gpus": list(gpus),
        "t_from": t_from,
        "v_from": v_from,
        "donor_map": ctx["donor_map"],
        "a1_models": ctx["a1_models"],
        "resume_from": list(resume_from),
        "code": code,
        "gens": [],
        "scores": [],
        "seed_caches_count": len(ctx["seed_caches"]),
        "error": None,
    }
    lock = threading.Lock()
    stop = threading.Event()
    sources: list[str] = [t_from, v_from, *resume_from]
    # Keep per-pass records in deterministic order by pass.key
    gen_records: dict[tuple, dict[str, Any]] = {}
    score_records: dict[str, dict[str, Any]] = {}

    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={
                "split/SHA256SUMS": str(cfg.get("frozen.split")["sha256"]),
                "medoid/SHA256SUMS": str(cfg.get("frozen.medoid")["sha256"]),
            },
            determinism="Tier-1 driver: greedy batch 1 + deterministic N1 + envs/score batch 1",
            extra_meta={"tracks": list(tracks), "t_from": t_from, "v_from": v_from},
        )

        # Carry forward completed passes from --resume-from
        todo_n1: list[Tier1Pass] = []
        todo_gpu: list[Tier1Pass] = []
        for p in planned:
            if p.key in done_gens:
                gen_records[p.key] = done_gens[p.key]
                gid = str(done_gens[p.key]["gen_run"])
                sources.append(gid)
                if gid in done_scores:
                    score_records[gid] = done_scores[gid]
                    sources.append(str(done_scores[gid]["score_run"]))
                say_(f"[carry] {p.label} -> {gid}")
            elif p.kind == "n1":
                todo_n1.append(p)
            else:
                todo_gpu.append(p)

        _persist_driver_state(folder, rec, planned, gen_records, score_records, sources)

        # Step 1: Build N1 baselines in-process on CPU (seconds)
        if todo_n1:
            say_(f"Building {len(todo_n1)} N1 baseline(s) on CPU...")
            loaded, inputs = M.load_cases(cfg, root, ["R", "T20", "T10"])
            cases_r = sorted(loaded["R"], key=lambda c: c.uid)
            cases_t = sorted((*loaded["T20"], *loaded["T10"]), key=lambda c: c.uid)
            t0 = time.perf_counter()
            n1_folders = tier1_n1.build_n1_baselines(
                cfg,
                root,
                cases_r=cases_r,
                cases_t=cases_t,
                inputs=inputs,
                phase=PHASE,
                baselines=[p.condition for p in todo_n1],
            )
            dt = round(time.perf_counter() - t0, 2)
            for p in todo_n1:
                gdir = n1_folders[p.condition]
                gs = json.loads((gdir / "gen_summary.json").read_text(encoding="utf-8"))
                gen_records[p.key] = {
                    **asdict(p),
                    "gpu": "cpu",
                    "seconds": dt,
                    "gen_run": gdir.name,
                    "n": gs["n"],
                    "cap_hits": gs["cap_hits"],
                    "empty": gs["empty"],
                    "result": "done",
                }
                sources.append(gdir.name)
                say_(f"done {p.label} -> {gdir.name} ({gs['n']} cases)")
            _persist_driver_state(folder, rec, planned, gen_records, score_records, sources)

        # Step 2: Run GPU generation passes across available GPU(s)
        if todo_gpu:
            lanes = _assign_gpu_lanes(todo_gpu, gpus)
            step_log_dir = folder / "step_logs"
            step_log_dir.mkdir(exist_ok=True)
            errors: list[str] = []
            fatal_errors: list[BaseException] = []

            def run_lane(card: str, items: Sequence[Tier1Pass]) -> None:
                for p in items:
                    if stop.is_set() or fatal_errors:
                        return
                    try:
                        with tempfile.TemporaryDirectory(prefix="tier1_gen_") as td:
                            out_file = Path(td) / "out.txt"
                            announce = Path(td) / "announce.txt"
                            env = gen_env(card)
                            env["VLSFT_SERVER_ROOT"] = str(root)
                            log_file = (
                                step_log_dir / f"gen_{p.track}_{p.arm}_s{p.seed}_{p.condition}.log"
                            )
                            cmd = gen_cmd(p, root, out_file)
                            say_(f"[gpu:{card}] starting {p.label}")
                            rc, gid, dt = _run_watched_step(
                                cmd,
                                env=env,
                                log_file=log_file,
                                label=f"gpu:{card} {p.label}",
                                out_file=out_file,
                                announce=announce,
                                stop=stop,
                                say_=say_,
                                watched=watched,
                                poll_s=poll_s,
                            )
                            if rc != 0 or not gid:
                                with lock:
                                    gen_records[p.key] = {
                                        **asdict(p),
                                        "gpu": card,
                                        "seconds": dt,
                                        "gen_run": gid or None,
                                        "result": f"failed (rc={rc})",
                                    }
                                    errors.append(f"{p.label}: rc={rc}")
                                    _persist_driver_state(
                                        folder, rec, planned, gen_records, score_records, sources
                                    )
                                continue
                            gdir = root / "runs" / gid
                            gs = json.loads((gdir / "gen_summary.json").read_text(encoding="utf-8"))
                            with lock:
                                gen_records[p.key] = {
                                    **asdict(p),
                                    "gpu": card,
                                    "seconds": dt,
                                    "gen_run": gid,
                                    "n": gs["n"],
                                    "cap_hits": gs["cap_hits"],
                                    "empty": gs["empty"],
                                    "result": "done",
                                }
                                sources.append(gid)
                                _persist_driver_state(
                                    folder, rec, planned, gen_records, score_records, sources
                                )
                            say_(
                                f"[gpu:{card}] done {p.label} -> {gid} "
                                f"({gs['n']} cases, cap={gs['cap_hits']}, "
                                f"empty={gs['empty']}, {dt}s)"
                            )
                    except BaseException as exc:
                        with lock:
                            fatal_errors.append(exc)
                        stop.set()
                        return

            threads = [
                threading.Thread(target=run_lane, args=(card, items), daemon=True)
                for card, items in lanes.items()
                if items
            ]
            for th in threads:
                th.start()
            try:
                for th in threads:
                    while th.is_alive():
                        th.join(timeout=1.0)
                        if fatal_errors:
                            stop.set()
            except BaseException:
                stop.set()
                saved = _ignore_stop_signals()
                try:
                    for th in threads:
                        th.join(timeout=watchdog.POLL_S + watchdog.KILL_WAIT_S + 30)
                finally:
                    _restore_signals(saved)
                raise
            if fatal_errors:
                raise fatal_errors[0]
            if errors:
                raise Tier1DriverError(f"{len(errors)} generation pass(es) failed: {errors[0]}")

        # Step 3: Score every finished generation/N1 pass sequentially on gpus[0] with growing cache
        if not no_score:
            score_gpu = gpus[0]
            scorers_dir = root / cfg.get("scoring.models.scorers_dir")
            cache_ids = _discover_tier1_caches(root, ctx["seed_caches"])
            for s in score_records.values():
                sid = s.get("score_run")
                if (
                    sid
                    and (root / "runs" / str(sid) / "pair_cache.jsonl").is_file()
                    and sid not in cache_ids
                ):
                    cache_ids.append(str(sid))

            step_log_dir = folder / "step_logs"
            step_log_dir.mkdir(exist_ok=True)
            score_errors: list[str] = []

            for p in planned:
                if stop.is_set():
                    break
                g = gen_records.get(p.key)
                if not g or g.get("result") != "done" or not g.get("gen_run"):
                    continue
                gid = str(g["gen_run"])
                if gid in score_records and score_records[gid].get("result") == "done":
                    say_(f"[carry-score] {p.label} ({gid}) -> {score_records[gid]['score_run']}")
                    continue
                with tempfile.TemporaryDirectory(prefix="tier1_score_") as td:
                    out_file = Path(td) / "out.txt"
                    announce = Path(td) / "announce.txt"
                    env = score_env(root, score_gpu, scorers_dir)
                    cmd = score_cmd(
                        gid,
                        root,
                        cache_ids,
                        out_file,
                        score_gpu,
                        variant=score_variant(p),
                    )
                    log_file = step_log_dir / f"score_{p.track}_{p.arm}_s{p.seed}_{p.condition}.log"
                    say_(
                        f"[score gpu:{score_gpu}] {p.label} ({gid}) with {len(cache_ids)} cache(s)"
                    )
                    rc, sid, dt = _run_watched_step(
                        cmd,
                        env=env,
                        log_file=log_file,
                        label=f"score {p.label}",
                        out_file=out_file,
                        announce=announce,
                        stop=stop,
                        say_=say_,
                        watched=watched,
                        poll_s=poll_s,
                    )
                    if rc != 0 or not sid:
                        score_records[gid] = {
                            "track": p.track,
                            "arm": p.arm,
                            "seed": p.seed,
                            "condition": p.condition,
                            "gen_run": gid,
                            "score_run": sid or None,
                            "seconds": dt,
                            "result": f"failed (rc={rc})",
                        }
                        score_errors.append(f"score {p.label}: rc={rc}")
                        _persist_driver_state(
                            folder, rec, planned, gen_records, score_records, sources
                        )
                        continue
                    sdir = root / "runs" / sid
                    guards = json.loads((sdir / "guards.json").read_text(encoding="utf-8"))
                    score_records[gid] = {
                        "track": p.track,
                        "arm": p.arm,
                        "seed": p.seed,
                        "condition": p.condition,
                        "gen_run": gid,
                        "score_run": sid,
                        "seconds": dt,
                        "cache_stats": guards.get("cache_stats"),
                        "result": "done",
                    }
                    sources.append(sid)
                    if (sdir / "pair_cache.jsonl").is_file() and sid not in cache_ids:
                        cache_ids.append(sid)
                    _persist_driver_state(folder, rec, planned, gen_records, score_records, sources)
                    say_(
                        f"[score] done {p.label} -> {sid} "
                        f"({dt}s, cache={guards.get('cache_stats')})"
                    )
            if score_errors:
                raise Tier1DriverError(
                    f"{len(score_errors)} scoring pass(es) failed: {score_errors[0]}"
                )

        _persist_driver_state(folder, rec, planned, gen_records, score_records, sources)
        runs.set_status(folder, runs.DONE)
        say_(
            f"tier1_driver DONE: analysis/{aid} | "
            f"gens={len(rec['gens'])}/{len(planned)} scores={len(rec['scores'])}"
        )
    except BaseException as exc:
        stop.set()
        rec["error"] = f"{type(exc).__name__}: {exc}"
        saved = _ignore_stop_signals()
        try:
            with lock:
                _persist_driver_state(folder, rec, planned, gen_records, score_records, sources)
            runs.set_status(folder, f"failed: {type(exc).__name__}: {exc}".splitlines()[0][:300])
        finally:
            _restore_signals(saved)
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(f"signal {signum}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.tier1_driver", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--t-from", default="main-mgent-20261211-115922")
    p.add_argument("--v-from", default="main-mgenv-20261210-010525")
    p.add_argument(
        "--tracks",
        nargs="+",
        default=["all"],
        help="tracks to run: all, or subset of N1 N8 N3a N5 (space or comma separated)",
    )
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--no-score", action="store_true")
    p.add_argument("--resume-from", nargs="*", default=[])
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)

    for sig_name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), _exit_on_signal)

    cfg = load_cfg("A1", stage="main", pilot=False)
    root = paths.resolve_server_root(cfg, a.server_root)
    tracks = parse_tracks(a.tracks)
    folder = run_driver(
        cfg,
        root,
        t_from=a.t_from,
        v_from=a.v_from,
        tracks=tracks,
        gpus=a.gpus,
        no_score=a.no_score,
        resume_from=a.resume_from,
        check_only=a.check_only,
    )
    if a.out_file and not a.check_only:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
