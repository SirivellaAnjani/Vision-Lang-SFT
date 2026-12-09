"""Main-run queue for one GPU: for each item, the training job, then its F5 job (track main-run).

Each job is its own process and run folder (rule 27): ``python -m vlsft.train --phase main``,
then ``python -m vlsft.nll --slice V`` on that run. A failed job is logged and the queue moves on
to the next item (the folder keeps its ``failed`` STATUS; nothing is retried). The D-113 monitor
is not run here: every checkpoint is kept, so it runs later as its own job. Pushing is left to
the launch line, after both queues end (one results clone; two pushers would race).

Items are ``ARM:SEED`` or ``A1:SEED:merger=LR`` (D-055's pre-registered sensitivity run):

    CUDA_VISIBLE_DEVICES=0 python -m vlsft.main_queue A1:1000 A1:2000 Bt:1000
    CUDA_VISIBLE_DEVICES=1 python -m vlsft.main_queue Bt:3000 A1:1000:merger=1e-4

``--check-only`` loads both arms at stage ``main`` and checks every key a training job reads is
decided (D-262), then exits: the launch line runs it first, CPU only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ITEM_RE = re.compile(r"^(A1|Bt):(\d+)(?::merger=([0-9.eE+-]+))?$")


@dataclass(frozen=True)
class Item:
    arm: str
    seed: int
    merger_lr: float | None = None

    @property
    def label(self) -> str:
        m = f" merger {self.merger_lr:g}" if self.merger_lr is not None else ""
        return f"{self.arm} s{self.seed}{m}"


def parse_item(text: str) -> Item:
    m = ITEM_RE.match(text)
    if not m:
        raise SystemExit(f"bad queue item {text!r}: use ARM:SEED or A1:SEED:merger=LR")
    merger = float(m.group(3)) if m.group(3) else None
    if merger is not None and m.group(1) != "A1":
        raise SystemExit(f"{text}: merger=LR is for A1 only (D-055)")
    return Item(m.group(1), int(m.group(2)), merger)


def check_config(phase: str = "main") -> None:
    """Both arms load at the phase's stage and every key training reads is decided (D-262)."""
    from vlsft.train import load_cfg, require_train_keys, stage_for

    for arm in ("A1", "Bt"):
        cfg = load_cfg(arm, stage_for(phase), False)
        require_train_keys(cfg, f"{phase} training ({arm})")
        seeds = cfg.get("seeds.main")
        print(
            f"config OK for {arm}: stage {cfg.get('run.stage')}, optim.lr {cfg.get('optim.lr')}, "
            f"sched {cfg.get('sched.type')}, epochs {cfg.get('train.epochs')}, "
            f"batch {cfg.get('train.per_device_batch')}x{cfg.get('train.grad_accum')}, "
            f"merger.lr {cfg.get('merger.lr')}, seeds.main {seeds}",
            flush=True,
        )


def run_job(cmd: list[str], what: str) -> Path | None:
    """One job in its own process; its run folder path comes back through a private temp file
    (/tmp is container-local, never /data), so two queues can't confuse folders."""
    fd, tmp = tempfile.mkstemp(prefix="mainq-", suffix=".txt")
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


def train_cmd(item: Item, phase: str, no_wandb: bool, server_root: Path | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "vlsft.train", "--arm", item.arm, "--seed", str(item.seed)]
    cmd += ["--phase", phase]
    if item.merger_lr is not None:
        cmd += ["--merger-lr", repr(item.merger_lr)]
    if server_root is not None:
        cmd += ["--server-root", str(server_root)]
    return cmd + (["--no-wandb"] if no_wandb else [])


def nll_cmd(train: Path) -> list[str]:
    return [sys.executable, "-m", "vlsft.nll", "--train-run", str(train), "--slice", "V"]


def run_queue(
    items: Sequence[Item],
    *,
    phase: str = "main",
    no_wandb: bool = False,
    server_root: Path | None = None,
    job: Callable[[list[str], str], Path | None] = run_job,
) -> list[dict[str, object]]:
    """Train then F5 per item; a failure is recorded and the queue goes on."""
    done: list[dict[str, object]] = []
    for item in items:
        rec: dict[str, object] = {"item": item.label, "train_run": None, "nll_run": None}
        train = job(train_cmd(item, phase, no_wandb, server_root), f"train {item.label}")
        if train is None:
            rec["result"] = "train failed"
        else:
            rec["train_run"] = train.name
            nll_run = job(nll_cmd(train), f"F5 {item.label}")
            rec["nll_run"] = nll_run.name if nll_run else None
            rec["result"] = "ok" if nll_run else "F5 failed (re-run it alone)"
        print(f"{time.strftime('%H:%M:%S')} {json.dumps(rec)}", flush=True)
        done.append(rec)
    return done


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.main_queue", description=__doc__.split("\n")[0]
    )
    p.add_argument("items", nargs="*", help="ARM:SEED or A1:SEED:merger=LR, run in this order")
    p.add_argument("--phase", default="main")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--check-only", action="store_true", help="config check only (CPU), then exit")
    a = p.parse_args(argv)
    from vlsft import runs

    check_config(a.phase)
    if a.check_only:
        return 0
    items = [parse_item(t) for t in a.items]
    if not items:
        raise SystemExit("no queue items")
    print(f"code pinned to {runs.pin_code()[:12]} (every job refuses other code)", flush=True)
    done = run_queue(items, phase=a.phase, no_wandb=a.no_wandb, server_root=a.server_root)
    bad = [d for d in done if d["result"] != "ok"]
    print(f"queue done: {len(done) - len(bad)}/{len(done)} ok\n" + json.dumps(done, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
