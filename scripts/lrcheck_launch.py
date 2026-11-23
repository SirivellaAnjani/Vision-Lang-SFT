"""P7 LR-check launcher, minimal (work_by_phase 1.9; guide §4; D-032, D-057, D-087, D-092).

For one arm, one schedule and one seed on one GPU, runs each LR in turn: a training job
(``python -m vlsft.train``) and then its F5 job (``python -m vlsft.nll``, per-case NLL on V at
step 0 and every half-epoch checkpoint), each its own process and run folder (rule 27). A failed
job stops the loop; finished runs are kept. The comparison itself is M2's ``vlsft.stats.lrcheck``.

D-092 order: Bt cosine on GPU 0 and Bt constant on GPU 1 at the same time (the D-032 schedule
test), then the seed-8000 runs (D-087 option (d)), then A1 spread over both GPUs:

    CUDA_VISIBLE_DEVICES=0 python scripts/lrcheck_launch.py --arm Bt --sched cosine
    CUDA_VISIBLE_DEVICES=1 python scripts/lrcheck_launch.py --arm Bt --sched constant
    CUDA_VISIBLE_DEVICES=0 python scripts/lrcheck_launch.py --arm A1 --sched cosine --lrs 5e-5 2e-4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from vlsft.train import load_cfg, lr_tag


def new_folder(runs_dir: Path, before: set[str], prefix: str) -> Path:
    made = sorted(
        p for p in runs_dir.iterdir() if p.name not in before and p.name.startswith(prefix)
    )
    if len(made) != 1:
        raise SystemExit(f"expected one new {prefix}* folder in {runs_dir}, found {made}")
    return made[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lrcheck_launch.py", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--sched", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--seed", type=int, default=None, help="default seeds.pilot[1] = 9000 (D-087)")
    p.add_argument("--lrs", type=float, nargs="+", default=None, help="default lrcheck.grid")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    cfg = load_cfg(a.arm)
    seed = a.seed if a.seed is not None else cfg.get("seeds.pilot")[1]
    lrs = a.lrs or cfg.get("lrcheck.grid")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    runs_dir = root / "runs"
    done = []
    for lr in lrs:
        variant = lr_tag(lr) + ("-const" if a.sched == "constant" else "")
        before = {q.name for q in runs_dir.iterdir()}
        cmd = [
            sys.executable,
            "-m",
            "vlsft.train",
            "--arm",
            a.arm,
            "--seed",
            str(seed),
            "--lr",
            repr(lr),
            "--sched",
            a.sched,
            "--variant",
            variant,
        ]
        cmd += ["--server-root", str(root)] if a.server_root else []
        cmd += ["--no-wandb"] if a.no_wandb else []
        print(f"=== {time.strftime('%H:%M:%S')} train: {' '.join(cmd)}", flush=True)
        if subprocess.run(cmd).returncode:
            print(f"training failed at LR {lr}; stopping", flush=True)
            return 1
        train = new_folder(runs_dir, before, f"pilot-train-{a.arm}-s{seed}-{variant}-")
        before = {q.name for q in runs_dir.iterdir()}
        cmd = [sys.executable, "-m", "vlsft.nll", "--train-run", str(train), "--slice", "V"]
        print(f"=== {time.strftime('%H:%M:%S')} F5: {' '.join(cmd)}", flush=True)
        if subprocess.run(cmd).returncode:
            print(f"F5 failed for {train.name}; stopping", flush=True)
            return 1
        nll_run = new_folder(runs_dir, before, f"pilot-nll-{a.arm}-s{seed}-")
        done.append({"lr": lr, "train_run": train.name, "nll_run": nll_run.name})
        print(json.dumps(done[-1]), flush=True)
    print("LR check runs done:\n" + json.dumps(done, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
