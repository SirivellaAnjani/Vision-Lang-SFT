"""P8 as one job (CLAUDE.md rule 12): generate on V -> D-113 gates -> score -> rule S-1 -> report.

Each stage is still its own job and folder (rule 27); this driver only chains them, stops at the
first failure, and writes one report ``analysis/<ID>/p8_report.md`` (pushed with
``scripts/push_results.sh``, as are the stage folders). A stage that already ran can be re-run
alone with its own command (printed in the report).

1. **Models and checkpoints** (D-141 item 4, D-112): the image arm's chosen-LR runs for seeds 9000
   and 8000 (from the P7 result), each at its own lowest-val-loss half-epoch checkpoint (from its F5
   job), asserted to exist as ``checkpoint-<step>``.
2. **Four V passes** (``vlsft.generate``): each seed with its image (``real``) and without
   (``no_image``), D-145 type (i). With two GPUs, one seed per GPU in parallel.
3. **Gates** (``vlsft.p9gates``) before scoring (D-114 item 2; D-113).
4. **Scoring** (``score/score.py gen``) in ``envs/score``.
5. **S-1** (``vlsft.s1``) with the D-153 table (``--grid``) and D-154 predictions (``--refpool``).

    python -m vlsft.p8 --p7 <A1 P7 ID> --grid <s1_grid ID> --refpool <refpool ID> --gpus 0 1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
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


def pick_models(
    cfg: Config, root: Path, p7_id: str, exclude: Sequence[str] = ()
) -> list[dict[str, Any]]:
    from vlsft import model as M
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of

    res = json.loads((root / "analysis" / p7_id / "p7_result.json").read_text("utf-8"))
    if res.get("arm") != "A1" or res.get("outcome") != "decided":
        raise P8Error(
            f"{p7_id}: P8 needs the image arm's decided P7 (got {res.get('arm')}, "
            f"{res.get('outcome')})"
        )
    lr = float(res["chosen_lr"])
    split = groups_of(M.frozen_split(cfg, root))
    v_uids = [u for u, (s, _) in split.items() if s == "V"]
    out = []
    for seed in sorted(cfg.get("seeds.pilot"), reverse=True):  # 9000, 8000
        pairs, _ = find_runs(
            root / "runs",
            arm="A1",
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
                "seed": seed,
                "train_run": p.train.name,
                "best_epoch": table[0]["best_epoch"],
                "checkpoint": ckpt,
            }
        )
    return out


def run_step(cmd: list[str], what: str, *, env: Mapping[str, str] | None = None) -> Path:
    """Run one stage job; it writes its folder path to a private temp file (container /tmp)."""
    fd, tmp = tempfile.mkstemp(prefix="p8-", suffix=".txt")
    os.close(fd)
    out = Path(tmp)
    try:
        say(f"{what}: {' '.join(cmd)}")
        code = subprocess.run([*cmd, "--out-file", str(out)], cwd=REPO, env=env).returncode
        if code:
            raise P8Error(f"{what} failed (exit {code})")
        return Path(out.read_text("utf-8").strip())
    finally:
        out.unlink(missing_ok=True)


def gen_cmds(models: Sequence[Mapping[str, Any]], root: Path) -> list[tuple[int, list[str], str]]:
    py = sys.executable
    cmds = []
    for m in models:
        for cond in ("real", "no_image"):
            cmd = [
                py,
                "-m",
                "vlsft.generate",
                "--train-run",
                str(root / "runs" / m["train_run"]),
                "--checkpoint",
                m["checkpoint"],
                "--slice",
                "V",
                "--condition",
                cond,
            ]
            cmds.append((m["seed"], cmd, f"gen s{m['seed']} {cond}"))
    return cmds


def run_gens(cmds: Sequence[tuple[int, list[str], str]], gpus: Sequence[str]) -> list[str]:
    """One seed per GPU in parallel when two GPUs are given; sequential otherwise."""
    seeds = sorted({s for s, _, _ in cmds}, reverse=True)
    lanes = {s: gpus[i % len(gpus)] for i, s in enumerate(seeds)}
    if len(set(lanes.values())) == 1:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[0]}
        return [run_step(c, w, env=env).name for _, c, w in cmds]
    from concurrent.futures import ThreadPoolExecutor

    def lane(seed: int) -> list[str]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": lanes[seed]}
        return [run_step(c, w, env=env).name for s, c, w in cmds if s == seed]

    with ThreadPoolExecutor(len(seeds)) as ex:
        results = list(ex.map(lane, seeds))
    return [g for r in results for g in r]


def report(rec: Mapping[str, Any]) -> str:
    lines = ["# P8 report", "", f"- P7 result: `{rec['p7']}`"]
    for m in rec.get("models", []):
        lines.append(
            f"- seed {m['seed']}: `{m['train_run']}` at `{m['checkpoint']}` "
            f"(best epoch {m['best_epoch']:g})"
        )
    for k in ("gens", "gates", "score", "s1"):
        if k in rec:
            v = rec[k]
            lines.append(
                f"- {k}: " + ", ".join(f"`{x}`" for x in (v if isinstance(v, list) else [v]))
            )
    if "s1_result" in rec:
        r = rec["s1_result"]
        lines += ["", f"**Split by rule S-1: {r['split']}** (final: {r['final']})", ""]
        lines.append("| primary | counts (D-154) | P10 power n70 | P10 power n60 | K n70/n60 |")
        lines.append("|---|---|---|---|---|")
        for m, x in r["per_metric"].items():
            lines.append(
                f"| {m} | {r['counted'][m]} | {x['n70']['M']['power_p10']:.3f} | "
                f"{x['n60']['M']['power_p10']:.3f} | {x['n70']['K']['reachable']}/"
                f"{x['n60']['K']['reachable']} |"
            )
    if "error" in rec:
        lines += ["", f"**STOPPED:** {rec['error']}"]
        done = [k for k in ("gens", "gates", "score", "s1") if k in rec]
        lines.append(
            f"Stages finished before the stop: {done or 'none'}. Re-run only the failed stage "
            "with its own command (e.g. `python -m vlsft.s1 --score <id> --gates <id> "
            "--grid <id> --refpool <id> --s4-bug-hunt-done` after an S4 bug hunt); "
            "a finished stage is never re-run (rule 27)."
        )
    return "\n".join(lines) + "\n"


def p8_job(cfg: Config, root: Path, a: argparse.Namespace) -> int:
    runs.pin_code(REPO)  # every stage runs the same commit
    aid = runs.build_analysis_id(phase="pilot", what="p8")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    rec: dict[str, Any] = {"p7": a.p7, "grid": a.grid, "refpool": a.refpool}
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
        rec["models"] = pick_models(cfg, root, a.p7, a.exclude)
        rec["gens"] = run_gens(gen_cmds(rec["models"], root), a.gpus)
        gates = run_step([py, "-m", "vlsft.p9gates", "--gen", *rec["gens"]], "D-113 gates")
        rec["gates"] = gates.name
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": SCORE_ENV, "PYTHONDONTWRITEBYTECODE": "1"}
        score_cmd = [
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
            f"cuda:{a.gpus[0]}",
        ]
        # --out-file goes before the mode (score.py's top-level option), so build it here
        fd, tmp = tempfile.mkstemp(prefix="p8-score-", suffix=".txt")
        os.close(fd)
        say(f"score: {' '.join(score_cmd)} gen --runs ...")
        rc = subprocess.run(
            [*score_cmd, "--out-file", tmp, "gen", "--runs", *rec["gens"]], cwd=REPO, env=env
        ).returncode
        if rc:
            raise P8Error(f"scoring failed (exit {rc})")
        rec["score"] = Path(Path(tmp).read_text("utf-8").strip()).name
        Path(tmp).unlink(missing_ok=True)
        s1_cmd = [
            py,
            "-m",
            "vlsft.s1",
            "--score",
            rec["score"],
            "--gates",
            rec["gates"],
            "--grid",
            a.grid,
            "--refpool",
            a.refpool,
        ]
        if a.s4_bug_hunt_done:
            s1_cmd.append("--s4-bug-hunt-done")
        s1_folder = run_step(s1_cmd, "rule S-1")
        rec["s1"] = s1_folder.name
        rec["s1_result"] = json.loads((s1_folder / "s1_result.json").read_text("utf-8"))
        runs.write_sources(folder, [*rec["gens"], rec["gates"], rec["score"], rec["s1"], a.p7])
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"P8 STOPPED: {rec['error']}")
    finally:
        (folder / "p8_report.md").write_text(report(rec), encoding="utf-8")
        (folder / "p8_record.json").write_text(
            json.dumps(rec, indent=2, default=str) + "\n", "utf-8"
        )
        runs.set_status(folder, runs.DONE if code == 0 else f"failed: {rec.get('error', '')[:300]}")
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    if code == 0 and not a.no_push:
        push = REPO / "scripts" / "push_results.sh"
        for rid in [*rec["gens"], rec["gates"], rec["score"], rec["s1"], aid]:
            if subprocess.run(["bash", str(push), rid]).returncode:
                say(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")
    print(report(rec), flush=True)
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.p8", description=__doc__.splitlines()[0])
    p.add_argument("--p7", required=True, help="the image arm's P7 analysis ID (chosen LR)")
    p.add_argument("--grid", required=True, help="vlsft.s1_grid analysis ID (built before V)")
    p.add_argument("--refpool", required=True, help="vlsft.refpool analysis ID (D-154)")
    p.add_argument("--gpus", nargs="+", default=["0"], help="GPU indices; two = one seed each")
    p.add_argument("--s4-bug-hunt-done", action="store_true")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[], help="training run IDs to leave out")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    return p8_job(cfg, root, a)


if __name__ == "__main__":
    sys.exit(main())
