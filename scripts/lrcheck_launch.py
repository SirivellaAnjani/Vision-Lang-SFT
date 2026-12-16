"""P7 LR-check launcher, minimal (work_by_phase 1.9; guide §4; D-032, D-057, D-087, D-092).

For one arm, one schedule and one seed on one GPU, runs each LR in turn: a training job
(``python -m vlsft.train``) and then its F5 job (``python -m vlsft.nll``, per-case NLL on V at
step 0 and every half-epoch checkpoint), each its own process and run folder (rule 27). A failed
job stops the loop; finished runs are kept. After F5 it runs the D-113 monitor job
(``python -m vlsft.monitor_gen``) on the same run unless ``--no-monitor``; a monitor failure is
reported and the loop goes on (it can be re-run alone). The comparison itself is ``vlsft.p7``.

D-092 order: Bt cosine on GPU 0 and Bt constant on GPU 1 at the same time (the D-032 schedule
test), then the seed-8000 runs (D-087 option (d)), then A1 spread over both GPUs:

    CUDA_VISIBLE_DEVICES=0 python scripts/lrcheck_launch.py --arm Bt --sched cosine
    CUDA_VISIBLE_DEVICES=1 python scripts/lrcheck_launch.py --arm Bt --sched constant
    CUDA_VISIBLE_DEVICES=0 python scripts/lrcheck_launch.py --arm A1 --sched cosine --lrs 5e-5 2e-4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from vlsft.train import load_cfg, lr_tag


def run_job(cmd: list[str], what: str) -> Path | None:
    """Run one job in its own process; it writes its run folder to a private temp file
    (/tmp is container-local, never /data), so parallel launchers can't confuse folders."""
    fd, tmp = tempfile.mkstemp(prefix="lrcheck-", suffix=".txt")
    os.close(fd)
    out = Path(tmp)
    try:
        print(f"=== {time.strftime('%H:%M:%S')} {what}: {' '.join(cmd)}", flush=True)
        if subprocess.run([*cmd, "--out-file", str(out)]).returncode:
            return None
        return Path(out.read_text(encoding="utf-8").strip())
    finally:
        out.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lrcheck_launch.py", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1", "A15"), required=True)
    p.add_argument("--sched", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--phase", default="pilot", help="run-ID phase (default: pilot; A15 uses a15)")
    p.add_argument("--seed", type=int, default=None, help="default seeds.pilot[1] = 9000 (D-087)")
    p.add_argument("--lrs", type=float, nargs="+", default=None, help="default lrcheck.grid")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-monitor", action="store_true", help="skip the D-113 monitor job")
    a = p.parse_args(argv)
    from vlsft import runs

    print(f"code pinned to {runs.pin_code()[:12]} (every job refuses other code)", flush=True)
    cfg = load_cfg(a.arm)
    seed = a.seed if a.seed is not None else cfg.get("seeds.pilot")[1]
    lrs = a.lrs or cfg.get("lrcheck.grid")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    done = []
    for lr in lrs:
        variant = lr_tag(lr) + ("-const" if a.sched == "constant" else "")
        cmd = [
            sys.executable,
            "-m",
            "vlsft.train",
            "--arm",
            a.arm,
            "--seed",
            str(seed),
            "--phase",
            a.phase,
            "--lr",
            repr(lr),
            "--sched",
            a.sched,
            "--variant",
            variant,
        ]
        cmd += ["--server-root", str(root)] if a.server_root else []
        cmd += ["--no-wandb"] if a.no_wandb else []
        train = run_job(cmd, "train")
        if train is None:
            print(f"training failed at LR {lr}; stopping", flush=True)
            return 1
        cmd = [sys.executable, "-m", "vlsft.nll", "--train-run", str(train), "--slice", "V"]
        nll_run = run_job(cmd, "F5")
        if nll_run is None:
            print(f"F5 failed for {train.name}; stopping", flush=True)
            return 1
        monitor = None
        if not a.no_monitor:  # D-113, own process (rule 27); a failure never stops training
            cmd = [sys.executable, "-m", "vlsft.monitor_gen", "--train-run", str(train)]
            monitor = run_job(cmd, "monitor")
            if monitor is None:
                print(f"monitor failed for {train.name}; re-run it alone later", flush=True)
        done.append(
            {"lr": lr, "train_run": train.name, "nll_run": nll_run.name, "monitor": bool(monitor)}
        )
        print(json.dumps(done[-1]), flush=True)
    print("LR check runs done:\n" + json.dumps(done, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
