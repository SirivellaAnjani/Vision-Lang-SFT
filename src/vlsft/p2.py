"""P2 as one job (CLAUDE.md rule 12): shell tests -> offline check -> scoring chain -> report.

P2 is the pilot's end-to-end scoring check (guide P2 row; D-093: one row per case x arm x
metric, a parse failure is missing, never 0, the error table saved). Each scoring pass is still
its own ``score/score.py gen`` job and folder (rule 27); this driver only chains them, stops at
the first failure, and writes one report ``analysis/<ID>/p2_summary.txt`` plus
``p2_result.json`` (both pushed with ``scripts/push_results.sh``, as are the score folders).

1. **Shell tests** (M5 spec §6, T-RE-1..4, 7, 8): ``pytest tests/score -m radeval`` in envs/score
   with ``VLSFT_REQUIRE_SCORERS=1``, offline, reading ``models/scorers-v1``. A failure stops P2.
2. **Offline check** (T-RE-5): with the network off (a dead local proxy), RadEval imports and
   every must-have scorer plus GREEN loads from the scorer folders, which stay unchanged.
   A failure stops P2 before any GREEN time is spent: it also shows the local scorer copy loads
   offline and stays unchanged (review M4). A stall in any step stops P2 (rule 36).
3. **Reference check** (``score.py refcheck``; M5 spec §3.8): D-080 item 6's zero-entity shares
   for RadGraph-XL and RaTEScore, D-146's k per reference, the strip counts. It gives the
   analysis plan's G-31 its numbers (the user, 2026-11-27: "Yes, add refcheck"). Reported, not
   a stop: it reads references only and feeds no scoring job.
4. **Scoring chain:** one ``gen`` job per generation run, in the order given, each reading every
   earlier job's pair cache (``--cache-from``; spec §3.5), all on one card (``parallel_cards``
   false). A failed job stops the chain.
5. **Report:** GREEN seconds per judged pair, judged pairs per case, each job's wall time and
   fixed overhead, peak GPU memory, GREEN section statuses, rows per job.

    python -m vlsft.p2 --select pilot-gen-A1-s9000-base-p1- pilot-gen-Bt-s9000-lr2e-4-m --gpu 0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import frozen, manifest, paths, runs, watchdog
from vlsft.config import Config, load_config

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p2")
SCORE_ENV = "/opt/dlproject/envs/score"  # D-173 (code/CLAUDE.md)
STANZA_DIR = "/opt/dlproject/cache/stanza"  # Stanza's models for T-RE-1's temporal metric
SCORE_PYTHON_ENV = "VLSFT_SCORE_PYTHON"  # DRAC: direct $SLURM_TMPDIR/envs/score/bin/python
SCORE_ENV_VAR = "VLSFT_SCORE_ENV"
STANZA_DIR_ENV = "VLSFT_STANZA_DIR"
CKPT_RE = re.compile(r"-m(\d+)-\d{8}-\d{6}-")  # monitor generation runs: ...-m<step>-<stamp>-


class P2Error(RuntimeError):
    """A P2 stage failed or its inputs are not clean."""


def say(msg: str) -> None:
    print(f"=== {time.strftime('%H:%M:%S')} {msg}", flush=True)
    log.info(msg)


def select_runs(runs_dir: Path, prefixes: Sequence[str]) -> list[str]:
    """Done generation runs per prefix, in prefix order; within one prefix by checkpoint step.

    Every prefix must match at least one ``done`` run; a run matched twice is refused.
    """
    chosen: list[str] = []
    for prefix in prefixes:
        if not prefix.startswith("pilot-gen-"):
            raise P2Error(f"{prefix!r} is not a generation-run prefix (pilot-gen-...)")
        found = sorted(
            p.name
            for p in runs_dir.iterdir()
            if p.is_dir()
            and p.name.startswith(prefix)
            and (p / "STATUS").is_file()
            and runs.read_status(p) == runs.DONE
            and (p / "generations.jsonl").is_file()
        )
        if not found:
            raise P2Error(f"no done generation run starts with {prefix!r}")
        found.sort(key=lambda n: (int(m.group(1)) if (m := CKPT_RE.search(n)) else -1, n))
        dup = sorted(set(found) & set(chosen))
        if dup:
            raise P2Error(f"run(s) matched by two prefixes: {dup}")
        chosen += found
    return chosen


COPY_SCORERS = (
    "import sys; from pathlib import Path; from vlsft import frozen; "
    "c = Path(sys.argv[1]); l = frozen.local_model_copy(c, Path(sys.argv[2])); "
    "frozen.verify_model(l, c.parent / (c.name + '.sha256')); print('verified copy:', l)"
)


def prepare_scorers(root: Path, log_file: Path, cwd: Path) -> Path:
    """The scorer folder every P2 step reads: a verified local-disk copy (D-173).

    RadGraph-XL's loader takes a file lock in its folder, and locks hang on NFS ``/data``: the
    first P2 (2026-11-30) sat about 55 min in its shell tests, stuck in T-RE-4 on
    ``radgraph-xl/vocabulary/.lock``. M5 spec §2.4's fallback: read a copy on local disk,
    checked against the canonical ``.sha256``. The copy and its hash (about 5.5 GB read from
    NFS) run as a watched subprocess (rule 36; review M3).
    """
    canonical = root / "models" / "scorers-v1"
    local_root = frozen.local_models_root()
    if local_root is None:
        return canonical
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
    }
    cmd = [sys.executable, "-c", COPY_SCORERS, str(canonical), str(local_root)]
    rc, _secs = run_logged(cmd, env, log_file, cwd)
    if rc:
        raise P2Error(f"the local scorer copy failed (exit {rc}); see {log_file.name}")
    return local_root / canonical.name


def score_env(root: Path, gpu: str, scorers: Path) -> dict[str, str]:
    """Environment for every envs/score process: local env, scorer folders, one card."""
    score_venv = os.environ.get(SCORE_ENV_VAR, "").strip() or SCORE_ENV
    stanza_dir = os.environ.get(STANZA_DIR_ENV, "").strip() or STANZA_DIR
    return {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": score_venv,
        "VLSFT_SERVER_ROOT": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": gpu,
        "STANZA_RESOURCES_DIR": stanza_dir,
        "VLSFT_REQUIRE_SCORERS": "1",
        "VLSFT_GREEN_DIR": str(root / "models" / "GREEN-RadLlama2-7b-832389d5"),
        "VLSFT_SCORERS_DIR": str(scorers),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_CACHE": str(scorers / "hf"),
        "NLTK_DATA": str(scorers / "nltk"),
    }


UV_SCORE = ["uv", "run", "--locked", "--project", str(REPO / "score")]


def score_python_prefix() -> list[str]:
    """Python launcher for scoring subprocesses.

    On DRAC compute nodes (air-gapped), set ``VLSFT_SCORE_PYTHON`` to
    ``$SLURM_TMPDIR/envs/score/bin/python`` so scoring invokes the ephemeral virtualenv directly
    without calling ``uv``.
    """
    py = os.environ.get(SCORE_PYTHON_ENV, "").strip()
    if py:
        return [py]
    return [*UV_SCORE, "python"]


def refcheck_cmd(out_file: Path, gpu: str) -> list[str]:
    """The references-only job (spec §3.8), on the same card as the scoring chain."""
    cmd = [*score_python_prefix(), str(REPO / "score" / "score.py"), "--stage", "pilot", "--pilot"]
    return [*cmd, "--device", f"cuda:{gpu}", "--out-file", str(out_file), "refcheck"]


REFCHECK_KEYS = (
    "n",
    "radgraph_zero_entity_share",
    "ratescore_zero_share",
    "no_relation_share",
    "empty_after_strip",
    "normalize_changed",
    "strip_changed",
)


def score_cmd(gen_id: str, cache_from: Sequence[str], out_file: Path, gpu: str) -> list[str]:
    """One scoring job; ``--cache-from`` names every earlier score job of this chain.

    ``--device cuda:<gpu>`` because score.py sets ``CUDA_VISIBLE_DEVICES`` from it.
    """
    cmd = [*score_python_prefix(), str(REPO / "score" / "score.py"), "--stage", "pilot", "--pilot"]
    cmd += ["--device", f"cuda:{gpu}", "--out-file", str(out_file), "gen", "--runs", gen_id]
    if cache_from:
        cmd += ["--cache-from", *cache_from]
    return cmd


OFFLINE_CHECK = """
import os,sys
from pathlib import Path
sys.path[:0]=[{repo!r}+'/score',{repo!r}+'/src']
from vlsft_score import models
S=Path({scorers!r});G=Path({green!r})
os.environ.update(models.offline_env(S,network_off=True))
b=models.snapshot(S);bg=models.snapshot(G)
import radeval
from vlsft_score import radgraph_run,chexbert_run,radeval_run,green_run
r=['No pleural effusion.'];h=['No effusion.']
print('radgraph-xl',radgraph_run.score(r,h,model_cache_dir=S/'radgraph')[0]['radgraph_partial'])
print('chexbert',chexbert_run.labels(r,scorer=chexbert_run.load(hf_cache=S/'hf'))[0])
print('rouge+bertscore',radeval_run.rouge_bertscore(radeval_run.load_rouge_bertscore(),r,h)[0])
green_run.load_scorer(G,output_dir=Path('.'),batch_size=1)
print('GREEN loaded')
models.check_unchanged(S,b);models.check_unchanged(G,bg)
print('T-RE-5 OK: offline with the network off; scorer folders unchanged')
"""


def status_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts of every ``*_status`` column's values (GREEN sections: ok / no_errors / failure)."""
    out: dict[str, Counter[str]] = {}
    for r in rows:
        for k, v in r.items():
            if k.endswith("_status"):
                out.setdefault(k, Counter())[str(v)] += 1
    return {k: dict(sorted(c.items())) for k, c in sorted(out.items())}


def job_summary(folder: Path, wall: float, gen_id: str) -> dict[str, Any]:
    """The numbers P2 reports for one scoring job, read from its own output files."""
    header = json.loads((folder / "results_header.json").read_text("utf-8"))
    timing = header.get("timing", {})
    rows = [json.loads(x) for x in (folder / "scores.jsonl").read_text("utf-8").splitlines() if x]
    cases = len({(r.get("run_id"), r.get("case_id")) for r in rows})
    guards = json.loads((folder / "guards.json").read_text("utf-8"))
    pairs = timing.get("green_pairs_judged") or 0
    green_s = timing.get("green_seconds") or 0.0
    return {
        "score_run": folder.name,
        "gen_run": gen_id,
        "cases": cases,
        "rows": len(rows),
        "wall_seconds": round(wall, 1),
        "green_seconds": round(green_s, 1),
        "green_pairs_judged": pairs,
        "green_seconds_per_pair": timing.get("green_seconds_per_pair"),
        "judged_pairs_per_case": (pairs / cases) if cases else None,
        "wall_seconds_per_case": (wall / cases) if cases else None,
        "non_green_seconds": round(wall - green_s, 1),
        "gpu_peak_allocated_gib": timing.get("gpu_peak_allocated_gib"),
        "gpu_peak_reserved_gib": timing.get("gpu_peak_reserved_gib"),
        "status_counts": status_counts(rows),
        "cache_stats": guards.get("cache_stats"),
        "removed_metrics": guards.get("removed_metrics"),
    }


def totals(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pairs = sum(j["green_pairs_judged"] for j in jobs)
    green = sum(j["green_seconds"] for j in jobs)
    cases = sum(j["cases"] for j in jobs)
    wall = sum(j["wall_seconds"] for j in jobs)
    peaks = [j["gpu_peak_reserved_gib"] for j in jobs if j["gpu_peak_reserved_gib"] is not None]
    peaks_a = [j["gpu_peak_allocated_gib"] for j in jobs if j["gpu_peak_allocated_gib"] is not None]
    return {
        "jobs": len(jobs),
        "cases": cases,
        "green_pairs_judged": pairs,
        "green_seconds": round(green, 1),
        "green_seconds_per_pair": (green / pairs) if pairs else None,
        "judged_pairs_per_case": (pairs / cases) if cases else None,
        "wall_seconds": round(wall, 1),
        "wall_seconds_per_case": (wall / cases) if cases else None,
        "mean_non_green_seconds_per_job": ((wall - green) / len(jobs)) if jobs else None,
        "gpu_peak_reserved_gib_max": max(peaks) if peaks else None,
        "gpu_peak_allocated_gib_max": max(peaks_a) if peaks_a else None,
    }


def _f(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def report(rec: Mapping[str, Any]) -> str:
    lines = ["# P2 report (end-to-end scoring)", ""]
    lines.append(f"- shell tests: {rec.get('shell_tests', 'not run')}")
    lines.append(f"- offline check (T-RE-5): {rec.get('offline_check', 'not run')}")
    lines.append(f"- reference check: {rec.get('refcheck_status', 'not run')}")
    ref = rec.get("refcheck")
    if ref:
        k = ref.get("partial_units_k", {})
        lines += [
            "",
            "## Reference check (D-080 item 6, D-146; the plan's G-31)",
            f"- references: {ref.get('n')}; empty after the XXXX strip: "
            f"{ref.get('empty_after_strip')}",
            f"- RadGraph-XL zero-entity share: {_f(ref.get('radgraph_zero_entity_share'), 4)}",
            f"- RaTEScore zero share (self-score 0, read as no entity [inferred]): "
            f"{_f(ref.get('ratescore_zero_share'), 4)}",
            f"- no-relation share (R4): {_f(ref.get('no_relation_share'), 4)}",
            f"- k, RadGraph-XL partial units per reference: min {k.get('min')}, median "
            f"{k.get('median')}, max {k.get('max')}",
            '- What counts as a "large" zero-entity share is open (G-31); these are numbers only.',
        ]
    t = rec.get("totals")
    if t:
        lines += [
            "",
            "## GREEN timing and memory (the P2 numbers)",
            f"- GREEN seconds per judged pair: **{_f(t['green_seconds_per_pair'])}** "
            f"({t['green_pairs_judged']} pairs judged, {_f(t['green_seconds'], 1)} s)",
            f"- judged pairs per case: {_f(t['judged_pairs_per_case'])} "
            "(2 forms; cache hits and stripped == raw pairs lower it)",
            f"- wall seconds per case, all scorers and overheads: {_f(t['wall_seconds_per_case'])}",
            f"- mean non-GREEN seconds per job (load, hash checks, other scorers): "
            f"{_f(t['mean_non_green_seconds_per_job'], 1)}",
            f"- peak GPU memory of one scoring process: reserved "
            f"{_f(t['gpu_peak_reserved_gib_max'])} GiB, allocated "
            f"{_f(t['gpu_peak_allocated_gib_max'])} GiB",
            f"- {t['jobs']} jobs, {t['cases']} cases, wall {_f(t['wall_seconds'] / 3600, 2)} h",
        ]
    jobs = rec.get("jobs", [])
    if jobs:
        lines += [
            "",
            "## Per job",
            "| gen run | cases | rows | wall s | GREEN s/pair | pairs/case | peak GiB | statuses |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for j in jobs:
            st = "; ".join(
                f"{k}: {', '.join(f'{v}={n}' for v, n in c.items())}"
                for k, c in j["status_counts"].items()
            )
            lines.append(
                f"| `{j['gen_run']}` | {j['cases']} | {j['rows']} | {_f(j['wall_seconds'], 0)} | "
                f"{_f(j['green_seconds_per_pair'])} | {_f(j['judged_pairs_per_case'])} | "
                f"{_f(j['gpu_peak_reserved_gib'])} | {st} |"
            )
    if "error" in rec:
        lines += ["", f"**STOPPED:** {rec['error']}"]
        if rec.get("stopped_folders"):
            lines.append(f"Run folders marked failed: {', '.join(rec['stopped_folders'])}")
        lines.append(
            "Score jobs finished before the stop are kept and pushed; a new P2 can read their "
            "caches. Re-run the rest with `--select` for the remaining runs."
        )
    return "\n".join(lines) + "\n"


def run_logged(
    cmd: Sequence[str], env: Mapping[str, str], log_file: Path, cwd: Path
) -> tuple[int, float]:
    """Run one step, its output on screen and in ``log_file``, under the stall watchdog.

    CLAUDE.md rule 36: a status line about every 5 min; a warning with a diagnosis after 10 min
    with no CPU progress; the step is stopped after 30 min (``watchdog.StallError`` stops P2).
    A stopped scoring job can't mark its own run folder, so this driver marks it ``failed``:
    a folder left at ``running`` blocks the guarded pull and the push.
    """
    fd, announce = tempfile.mkstemp(prefix="p2-job-", suffix=".txt")
    os.close(fd)
    try:
        rc, secs = watchdog.run_watched(
            cmd,
            env={**env, ANNOUNCE_ENV: announce},
            log_file=log_file,
            cwd=cwd,
            label=log_file.stem,
            say=say,
        )
        if rc:  # killed from outside (OOM killer, kill -9): its own handler never ran (J2)
            mark_stopped(Path(announce), f"exit {rc}; the step ended without marking its folder")
        return rc, secs
    except watchdog.StallError:
        mark_stopped(Path(announce), "stalled; stopped by the P2 watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:  # Ctrl-C etc.: run_watched stopped the step (re-check F12)
        mark_stopped(Path(announce), f"stopped: {type(exc).__name__} in the P2 driver")
        raise
    finally:
        Path(announce).unlink(missing_ok=True)


ANNOUNCE_ENV = "VLSFT_JOB_ANNOUNCE"  # score/vlsft_score/job.py writes its run folder here


STOPPED_FOLDERS: list[str] = []  # run folders this driver marked failed (for the report, F4)


def mark_stopped(announce: Path, reason: str) -> str | None:
    """Mark the run folder a stopped step announced as failed, if it still says ``running``."""
    text = announce.read_text(encoding="utf-8").strip() if announce.is_file() else ""
    if not text:
        return None
    folder = Path(text)
    if (folder / "STATUS").is_file() and runs.read_status(folder) == runs.RUNNING:
        runs.set_status(folder, failed_status(reason))
        STOPPED_FOLDERS.append(folder.name)
        try:
            say(f"marked {folder.name} failed ({reason})")
        except OSError:  # a closed terminal (J1)
            pass
        return folder.name
    return None


def failed_status(error: str | None) -> str:
    """A STATUS line ``runs.set_status`` accepts (``^failed: \\S.*$``): one line, never empty.

    A stall message spans several lines (its diagnosis), and an interrupt may carry no text;
    either used to make set_status raise and leave the folder at ``running`` (re-check C1).
    """
    text = " ".join(str(error or "").split()) or "interrupted"
    return f"failed: {text[:300]}"


def p2_job(cfg: Config, root: Path, a: argparse.Namespace) -> int:
    runs.pin_code(REPO)  # every stage runs the same commit
    STOPPED_FOLDERS.clear()  # per job (re-check m1)
    gen_ids = select_runs(root / "runs", a.select)
    aid = runs.build_analysis_id(phase="pilot", what="p2")
    rec: dict[str, Any] = {"select": list(a.select), "gen_runs": gen_ids, "gpu": a.gpu}
    code = 1
    handler: logging.Handler | None = None
    folder = runs.create_job_folder(root / "analysis", aid)
    try:
        handler = manifest.setup_job_logging(folder)
        work = folder / "work"  # T-RE-3 writes GREEN files to its working folder; never pushed
        work.mkdir()
        scorers = prepare_scorers(root, folder / "scorers_copy.log", work)
        rec["scorers_read_from"] = str(scorers)
        env = score_env(root, a.gpu, scorers)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={},
            determinism="driver only",
        )
        say(f"P2: {len(gen_ids)} generation runs: {gen_ids}")
        if a.skip_tests:
            rec["shell_tests"] = "skipped (--skip-tests)"
        else:
            tests = [
                *score_python_prefix(),
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-m",
                "radeval",
                "-q",
                "-rA",
            ]
            rc, secs = run_logged(
                [*tests, str(REPO / "tests" / "score")], env, folder / "shell_tests.log", work
            )
            rec["shell_tests"] = f"exit {rc} in {secs:.0f} s (log: shell_tests.log)"
            if rc:
                raise P2Error(f"shell tests failed (exit {rc}); see shell_tests.log")
        check = OFFLINE_CHECK.format(
            repo=str(REPO),
            scorers=env["VLSFT_SCORERS_DIR"],
            green=env["VLSFT_GREEN_DIR"],
        )
        rc, secs = run_logged(
            [*score_python_prefix(), "-c", check], env, folder / "offline_check.log", work
        )
        rec["offline_check"] = (
            f"{'passed' if rc == 0 else f'FAILED (exit {rc})'} in {secs:.0f} s "
            "(log: offline_check.log)"
        )
        if rc:  # review M4: the copy must load offline and stay unchanged before GREEN time
            raise P2Error(
                f"offline check failed (exit {rc}); nothing scored; see offline_check.log"
            )
        if a.skip_refcheck:
            rec["refcheck_status"] = "skipped (--skip-refcheck)"
        else:
            fd, tmp = tempfile.mkstemp(prefix="p2-refcheck-", suffix=".txt")
            os.close(fd)
            rc, secs = run_logged(
                refcheck_cmd(Path(tmp), a.gpu), env, folder / "refcheck.log", REPO
            )
            out = Path(tmp).read_text("utf-8").strip()
            Path(tmp).unlink(missing_ok=True)
            if rc or not out:
                rec["refcheck_status"] = f"FAILED (exit {rc}) in {secs:.0f} s (log: refcheck.log)"
            else:
                rec["refcheck_run"] = Path(out).name
                full = json.loads((Path(out) / "refcheck.json").read_text("utf-8"))
                rec["refcheck"] = {
                    **{k: full.get(k) for k in REFCHECK_KEYS},
                    "partial_units_k": full.get("partial_units_k", {}),
                }
                rec["refcheck_status"] = f"done in {secs:.0f} s: `{rec['refcheck_run']}`"
        done: list[str] = []
        rec["jobs"] = []
        for gen_id in gen_ids:
            fd, tmp = tempfile.mkstemp(prefix="p2-score-", suffix=".txt")
            os.close(fd)
            rc, secs = run_logged(
                score_cmd(gen_id, done, Path(tmp), a.gpu), env, folder / "scoring.log", REPO
            )
            out = Path(tmp).read_text("utf-8").strip()
            Path(tmp).unlink(missing_ok=True)
            if rc or not out:
                raise P2Error(f"scoring {gen_id} failed (exit {rc}); see scoring.log")
            job = Path(out)
            done.append(job.name)
            rec["jobs"].append(job_summary(job, secs, gen_id))
            rec["totals"] = totals(rec["jobs"])
            j = rec["jobs"][-1]
            say(
                f"scored {gen_id}: {j['cases']} cases, GREEN "
                f"{_f(j['green_seconds_per_pair'])} s/pair, wall {j['wall_seconds']:.0f} s"
            )
        rec["score_runs"] = done
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"P2 STOPPED: {rec['error']}")
    except BaseException as e:  # Ctrl-C, SIGHUP/SIGTERM (as SystemExit): record, then re-raise
        rec["error"] = f"{type(e).__name__}: {e}"
        log.error("P2 STOPPED: %s", rec["error"])  # R6: the stop is in log.txt too
        raise
    finally:
        # R1: a second Ctrl-C/SIGHUP must not cut the cleanup short; N2: undone at its end
        old_handlers = _ignore_stop_signals()
        try:
            rec.setdefault("score_runs", [j["score_run"] for j in rec.get("jobs", [])])
            if STOPPED_FOLDERS:
                rec["stopped_folders"] = list(STOPPED_FOLDERS)  # marked failed, not running
            extra = [rec["refcheck_run"]] if "refcheck_run" in rec else []
            runs.write_sources(folder, [*gen_ids, *extra, *rec["score_runs"]])
            (folder / "p2_summary.txt").write_text(report(rec), encoding="utf-8")
            (folder / "p2_result.json").write_text(
                json.dumps(rec, indent=2, default=str) + "\n", "utf-8"
            )
        except BaseException as e2:  # N1: a failed report write is never a `done`
            code = 1
            rec["error"] = (
                f"{rec.get('error') or 'P2 finished'}; then the report write failed: {e2}"
            )
            raise
        finally:
            # R1: always reached, even if a report write raised: never leave `running`
            runs.set_status(folder, runs.DONE if code == 0 else failed_status(rec.get("error")))
            manifest.finalize_manifest(folder, cfg)
            if handler is not None:
                logging.getLogger().removeHandler(handler)
                handler.close()
            _restore_signals(old_handlers)  # N2: Ctrl-C works again during the push
    if not a.no_push and not os.environ.get("SLURM_JOB_ID"):
        push = REPO / "scripts" / "push_results.sh"
        refc = [rec["refcheck_run"]] if "refcheck_run" in rec else []
        for rid in [*refc, *rec["score_runs"], aid]:
            # B-R1: `git push` over the network can hang, so it runs watched. B-N1: it comes
            # after P2's STATUS and report are final, so it warns only and is never stopped.
            try:
                push_log = root / "scratch" / f"p2-push-{aid}.log"
                push_log.parent.mkdir(parents=True, exist_ok=True)  # N5
                prc, _s = watchdog.run_watched(
                    ["bash", str(push), rid],
                    env={**os.environ, "DLPROJECT_ROOT": str(root)},
                    log_file=push_log,
                    cwd=REPO,
                    label=f"push {rid}",
                    say=say,
                    kill_s=float("inf"),
                )
            except Exception as e:  # N5: one failed push never skips the rest
                say(f"push of {rid}: {type(e).__name__}: {e}")
                prc = -1
            if prc:
                say(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")
    print(report(rec), flush=True)
    print(f"P2 {'done' if code == 0 else 'STOPPED'}: analysis/{aid}", flush=True)
    return code


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(f"signal {signum}")


def _ignore_stop_signals() -> dict[int, Any]:
    """Ignore Ctrl-C/SIGHUP/SIGTERM during cleanup (re-check R1); returns the old handlers."""
    import signal

    old: dict[int, Any] = {}
    for name in ("SIGINT", "SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            num = getattr(signal, name)
            try:
                old[num] = signal.signal(num, signal.SIG_IGN)
            except ValueError:  # not the main thread
                pass
    return old


def _restore_signals(old: Mapping[int, Any]) -> None:
    """Undo ``_ignore_stop_signals`` (re-check N2)."""
    import signal

    for num, handler in old.items():
        if handler is not None:
            try:
                signal.signal(num, handler)
            except ValueError:
                pass


def main(argv: list[str] | None = None) -> int:
    import signal

    # A closed tmux window (SIGHUP) or a plain kill (SIGTERM) would end Python with no
    # exception and no cleanup, leaving the step running and folders at `running` (re-check J1).
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)
    p = argparse.ArgumentParser(prog="python -m vlsft.p2", description=__doc__.splitlines()[0])
    p.add_argument(
        "--select",
        nargs="+",
        required=True,
        help="generation-run ID prefixes, scored in this order (by checkpoint within a prefix)",
    )
    p.add_argument("--gpu", default="0", help="the one card every scoring process uses")
    p.add_argument("--skip-tests", action="store_true", help="skip the shell tests (re-runs)")
    p.add_argument("--skip-refcheck", action="store_true", help="skip the reference check")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    return p2_job(cfg, root, a)


if __name__ == "__main__":
    sys.exit(main())
