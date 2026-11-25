"""One-shot P5 determinism-speed run (D-190; research/p5_determinism_speed_choice.md §8).

One pasted line runs everything on both GPUs, writes one report and pushes it to the results
repo, so the laptop pulls one file instead of the user pasting many outputs:

    python -m vlsft.p5speed            # in tmux, from scratch/ (code/CLAUDE.md)

- GPU 1 (A1, the D-092 order; needs Bt's P5 PASS): P5 timing under lean (8 steps) -> the
  same-seed-twice pair under lean (gates A1's P5) -> P4 -> P5 (lean) -> P6.
- GPU 0: Bt P5 timing under lean (8 steps) -> Bt same-seed-twice under lean -> A1 P5 timing
  under hf (8 steps; last because slow).
- Each step is its own process and run folder (rule 27); a failed step stops only its own GPU's
  chain. The report lists every step's exit code, time, run folders, s/step and verdicts, the
  free Bt P5/P6 s/step numbers, and step-by-step hf-vs-lean loss and grad norm for Bt and A1.
- Writes ``analysis/xdet-p5speed-<UTC>/`` (``p5speed_summary.txt``, ``SOURCES``, ``STATUS``,
  plus the two chains' full output, not pushed), then runs ``scripts/push_results.sh`` on it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlsft import runs

SEED = 9000  # D-087 pilot seed; the pchecks and ssd defaults
TIMING_STEPS = 8
TAIL_LINES = 60


def steps_plan(py: str = sys.executable) -> dict[str, list[dict[str, Any]]]:
    """GPU -> ordered steps. ``prefixes`` name the run folders each step creates."""
    pc, ss = [py, "-m", "vlsft.pchecks"], [py, "-m", "vlsft.ssd"]
    t = ["--steps", str(TIMING_STEPS), "--phase", "xdet"]

    def timing(arm: str, mode: str) -> dict[str, Any]:
        return {
            "name": f"{arm} P5 timing, {mode} ({TIMING_STEPS} steps)",
            "cmd": [*pc, "p5", "--arm", arm, "--det", mode, *t],
            "prefixes": [f"xdet-p5-{arm}-s{SEED}-det{mode}-t{TIMING_STEPS}-"],
        }

    def ssd(arm: str) -> dict[str, Any]:
        return {
            "name": f"{arm} same-seed-twice, lean (gate)",
            "cmd": [*ss, "--arm", arm, "--det", "lean"],
            "prefixes": [f"pilot-ssd-{arm}-s{SEED}-detlean", f"pilot-ssdjudge-{arm}-"],
        }

    return {
        "1": [
            timing("A1", "lean"),
            ssd("A1"),
            {"name": "A1 P4", "cmd": [*pc, "p4", "--arm", "A1"], "prefixes": ["pilot-p4-A1-"]},
            {
                "name": "A1 P5, lean",
                "cmd": [*pc, "p5", "--arm", "A1", "--det", "lean"],
                "prefixes": ["pilot-p5-A1-", "pilot-p5judge-A1-", "pilot-gen-A1-"],
            },
            {
                "name": "A1 P6",
                "cmd": [*pc, "p6", "--arm", "A1"],
                "prefixes": ["pilot-p6-A1-", "pilot-p6judge-A1-", "pilot-gen-A1-"],
            },
        ],
        "0": [timing("Bt", "lean"), ssd("Bt"), timing("A1", "hf")],
    }


def _names(runs_dir: Path) -> set[str]:
    return {p.name for p in runs_dir.iterdir()} if runs_dir.is_dir() else set()


def _new_folders(runs_dir: Path, before: set[str], prefixes: Sequence[str]) -> list[str]:
    now = _names(runs_dir)
    return sorted(n for n in now - before if any(n.startswith(p) for p in prefixes))


def run_chain(
    gpu: str, steps: list[dict[str, Any]], runs_dir: Path, out_path: Path, results: list
) -> None:
    """Run ``steps`` in order on ``gpu``; stop at the first failure. Appends one record each."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    with out_path.open("a", encoding="utf-8") as out:
        for step in steps:
            before = _names(runs_dir)
            t0 = time.time()
            out.write(f"\n=== {time.strftime('%H:%M:%S')} GPU {gpu}: {step['name']}\n")
            out.write(" ".join(step["cmd"]) + "\n")
            out.flush()
            print(f"=== {time.strftime('%H:%M:%S')} GPU {gpu}: {step['name']}", flush=True)
            code = subprocess.run(
                step["cmd"], env=env, stdout=out, stderr=subprocess.STDOUT
            ).returncode
            rec = {
                "gpu": gpu,
                "name": step["name"],
                "exit": code,
                "minutes": round((time.time() - t0) / 60, 1),
                "folders": _new_folders(runs_dir, before, step["prefixes"]),
            }
            results.append(rec)
            print(f"    exit {code} after {rec['minutes']} min", flush=True)
            if code:
                return


def _json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _speed(folder: Path) -> str:
    s = _json(folder / "train_summary.json")
    if not s:
        return ""
    return (
        f"s/step median-after-3 {s.get('sec_per_step_median_after_3')}, "
        f"wall {s.get('sec_per_step_wall')}"
    )


def _verdict(folder: Path) -> str:
    for f in sorted(folder.glob("*_result.json")):
        r = _json(f) or {}
        bad = [k for k, v in r.get("criteria", {}).items() if v.get("verdict") == "FAIL"]
        return f"{f.name}: overall {r.get('overall')}" + (f"; FAIL: {bad}" if bad else "")
    return ""


def _train_log(metrics: Path) -> list[tuple[Any, Any, Any]]:
    recs = []
    for line in metrics.read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        if "loss" in r:
            recs.append((r["step"], r["loss"], r.get("grad_norm")))
    return sorted(recs)


def compare_lines(a: Path, b: Path, label_a: str, label_b: str) -> list[str]:
    """Step-by-step loss and grad norm of two runs' ``metrics.jsonl`` (first common steps)."""
    try:
        la, lb = _train_log(a / "metrics.jsonl"), _train_log(b / "metrics.jsonl")
    except (OSError, ValueError) as e:
        return [f"  (no comparison: {e})"]
    out = []
    for x, y in zip(la, lb, strict=False):
        tag = "EQUAL" if x == y else "differ"
        out.append(f"  step {x[0]}: {label_a} {x[1:]}  {label_b} {y[1:]}  {tag}")
    return out or ["  (no common logged steps)"]


def _newest(runs_dir: Path, prefix: str, need: str = "train_summary.json") -> Path | None:
    hits = [p for p in runs_dir.glob(prefix + "*") if (p / need).exists()]
    return max(hits, key=lambda p: p.name) if hits else None


def _tail(path: Path, n: int = TAIL_LINES) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return ["(no output file)"]


def build_report(
    root: Path, folder: Path, results: list[dict[str, Any]], meta: dict[str, str]
) -> str:
    runs_dir = root / "runs"
    L = [f"P5 determinism speed, one-shot run (D-190) — {folder.name}"]
    L += [f"{k}: {v}" for k, v in meta.items()]
    L += ["", "== Free numbers: Bt's finished P5 (hf, 4 workers) and P6 (set_seed only)"]
    for pre in (f"pilot-p5-Bt-s{SEED}-check-", f"pilot-p6-Bt-s{SEED}-check-"):
        f = _newest(runs_dir, pre)
        L.append(f"  {f.name if f else pre + '* (none)'}: {_speed(f) if f else ''}")
    L += ["", "== Steps (in order per GPU)"]
    for r in results:
        L.append(f"GPU {r['gpu']} | {r['name']} | exit {r['exit']} | {r['minutes']} min")
        for name in r["folders"]:
            d = runs_dir / name
            st = runs.read_status(d) if (d / runs.STATUS_FILE).exists() else "?"
            bits = [x for x in (_speed(d), _verdict(d)) if x]
            L.append(f"    {name} [{st}] " + " | ".join(bits))
    L += ["", "== hf vs lean, step by step (loss is rounded by the Trainer; grad norm is not)"]
    pairs = [
        (f"pilot-p5-Bt-s{SEED}-check-", f"xdet-p5-Bt-s{SEED}-detlean-t{TIMING_STEPS}-", "Bt"),
        (
            f"xdet-p5-A1-s{SEED}-dethf-t{TIMING_STEPS}-",
            f"xdet-p5-A1-s{SEED}-detlean-t{TIMING_STEPS}-",
            "A1",
        ),
    ]
    for pa, pb, arm in pairs:
        a, b = _newest(runs_dir, pa), _newest(runs_dir, pb)
        L.append(f"{arm}: {a.name if a else 'missing'} (hf) vs {b.name if b else 'missing'} (lean)")
        L += compare_lines(a, b, "hf", "lean") if a and b else ["  (a run is missing)"]
    for gpu in sorted({r["gpu"] for r in results}):
        failed = [r for r in results if r["gpu"] == gpu and r["exit"]]
        if failed:
            L += ["", f"== GPU {gpu} stopped at '{failed[-1]['name']}': last {TAIL_LINES} lines"]
            L += _tail(folder / f"chain_gpu{gpu}.txt")
    return "\n".join(L) + "\n"


def _git_head(code_dir: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(code_dir), "log", "--oneline", "-1"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return "?"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.p5speed", description=__doc__.splitlines()[0])
    p.add_argument(
        "--server-root",
        type=Path,
        default=Path(os.environ.get("DLPROJECT_ROOT", "/data/DLproject")),
        help="default: DLPROJECT_ROOT or /data/DLproject (as scripts/push_results.sh)",
    )
    p.add_argument("--no-push", action="store_true", help="skip scripts/push_results.sh")
    a = p.parse_args(argv)
    root = a.server_root
    gate = list((root / "runs").glob("pilot-p5judge-Bt-*/p5judge_result.json"))
    if not any((_json(g) or {}).get("overall") == "PASS" for g in gate):
        print("STOP: no Bt P5 PASS yet (D-092: A1's P4-P6 start after it)", flush=True)
        return 1
    aid = runs.build_analysis_id(phase="xdet", what="p5speed")
    folder = runs.create_job_folder(root / "analysis", aid)
    meta = {
        "code": _git_head(Path(__file__).resolve().parents[2]),
        "started (UTC)": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    print(f"analysis folder: {folder}", flush=True)
    results: list[dict[str, Any]] = []
    threads = [
        threading.Thread(
            target=run_chain,
            args=(gpu, steps, root / "runs", folder / f"chain_gpu{gpu}.txt", results),
        )
        for gpu, steps in steps_plan().items()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    results.sort(key=lambda r: r["gpu"], reverse=True)  # GPU 1 (A1) first, as run
    meta["ended (UTC)"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    report = build_report(root, folder, results, meta)
    (folder / "p5speed_summary.txt").write_text(report, encoding="utf-8")
    sources = [n for r in results for n in r["folders"]] or [g.parent.name for g in gate]
    runs.write_sources(folder, sources)
    runs.set_status(folder, runs.DONE)
    print(report, flush=True)
    if not a.no_push:
        push = Path(__file__).resolve().parents[2] / "scripts" / "push_results.sh"
        pushed = subprocess.run(["bash", str(push), aid]).returncode
        print(f"push_results exit {pushed} ({aid})", flush=True)
    return 0 if all(r["exit"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
