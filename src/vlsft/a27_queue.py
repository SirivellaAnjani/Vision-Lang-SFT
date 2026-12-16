"""A27 training + F5 validation-NLL queue for one GPU (D-252; CLAUDE.md rule 27).

Runs each requested seed as two isolated subprocess jobs:
1. ``python -m vlsft.train --arm A27 --phase a27 --seed <SEED>`` (5 epochs, 600 steps, cosine,
   main A1 LR 2e-4 reused and disclosed, merger fp32 1e-5, all 3,193 cases on split-v1 with
   ``[frontal, lateral]`` where available and ``[frontal]`` otherwise);
2. ``python -m vlsft.nll --train-run <train_folder> --slice V`` (teacher-forced token-averaged
   validation NLL at step 0 + all 10 half-epoch checkpoints for D-031 checkpoint selection).

    CUDA_VISIBLE_DEVICES=0 python -m vlsft.a27_queue --server-root "$JOB_ROOT" 1000
    python -m vlsft.a27_queue --check-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from vlsft import runs
from vlsft import train as T

PHASE = "a27"
ARM = "A27"


def check_config() -> None:
    """Verify every A27 training key is decided and data.views is two-view (D-252, D-262)."""
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    T.require_train_keys(cfg, "a27 training")
    print(
        f"config OK for {ARM}: stage {cfg.get('run.stage')}, views {cfg.get('data.views')}, "
        f"optim.lr {cfg.get('optim.lr')}, sched {cfg.get('sched.type')}, "
        f"epochs {cfg.get('train.epochs')}, "
        f"batch {cfg.get('train.per_device_batch')}x{cfg.get('train.grad_accum')}, "
        f"merger.lr {cfg.get('merger.lr')}, seeds.main {cfg.get('seeds.main')}",
        flush=True,
    )


def run_job(cmd: list[str], what: str) -> Path | None:
    fd, tmp = tempfile.mkstemp(prefix="a27q-", suffix=".txt")
    os.close(fd)
    out = Path(tmp)
    try:
        print(f"=== {time.strftime('%H:%M:%S')} {what}: {' '.join(cmd)}", flush=True)
        if subprocess.run([*cmd, "--out-file", str(out)]).returncode:
            return None
        text = out.read_text(encoding="utf-8").strip()
        return Path(text) if text else None
    finally:
        out.unlink(missing_ok=True)


def train_cmd(seed: int, *, no_wandb: bool = False, server_root: Path | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "vlsft.train", "--arm", ARM, "--seed", str(seed), "--phase", PHASE]
    if server_root is not None:
        cmd += ["--server-root", str(server_root)]
    if no_wandb:
        cmd += ["--no-wandb"]
    return cmd


def nll_cmd(train_dir: Path) -> list[str]:
    return [sys.executable, "-m", "vlsft.nll", "--train-run", str(train_dir), "--slice", "V"]


def run_seeds(
    seed_list: Sequence[int],
    *,
    no_wandb: bool = False,
    server_root: Path | None = None,
    job: Callable[[list[str], str], Path | None] = run_job,
) -> list[dict[str, object]]:
    done: list[dict[str, object]] = []
    for seed in seed_list:
        rec: dict[str, object] = {"item": f"{ARM} s{seed}", "train_run": None, "nll_run": None}
        tr = job(train_cmd(seed, no_wandb=no_wandb, server_root=server_root), f"train A27 s{seed}")
        if tr is None:
            rec["result"] = "train failed"
        else:
            rec["train_run"] = tr.name
            nll_run = job(nll_cmd(tr), f"F5 A27 s{seed}")
            rec["nll_run"] = nll_run.name if nll_run else None
            rec["result"] = "ok" if nll_run else "F5 failed (re-run it alone)"
        print(f"{time.strftime('%H:%M:%S')} {json.dumps(rec)}", flush=True)
        done.append(rec)
    return done


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.a27_queue", description=__doc__.splitlines()[0]
    )
    p.add_argument("seeds", nargs="*", type=int, help="Main seeds to run (subset of 1000..5000)")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--check-only", action="store_true", help="CPU config check only, then exit")
    a = p.parse_args(argv)
    check_config()
    if a.check_only:
        return 0
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    allowed = set(cfg.get("seeds.main"))
    if not a.seeds:
        raise SystemExit("pass one or more seeds from seeds.main (1000..5000)")
    bad_seeds = [s for s in a.seeds if s not in allowed]
    if bad_seeds:
        raise SystemExit(
            f"A27 seeds must be in seeds.main {sorted(allowed)} (D-088), got {bad_seeds}"
        )
    print(f"code pinned to {runs.pin_code()[:12]} (every job refuses other code)", flush=True)
    done = run_seeds(a.seeds, no_wandb=a.no_wandb, server_root=a.server_root)
    bad = [d for d in done if d["result"] != "ok"]
    print(f"a27 queue done: {len(done) - len(bad)}/{len(done)} ok\n" + json.dumps(done, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
