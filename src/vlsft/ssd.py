"""Same-seed-twice check (D-071; D-092 step 2): two identical short training runs under full
determinism must log identical losses at every step.

"P5-style" read as: the same determinism mode as P5 (``vlsft.determinism``, before CUDA; D-071,
default ``lean`` per D-190) and short,
but the **real recipe** (dropout, data shuffling, warm-up + schedule) on R, so every random stream
is exercised; P5's dropout 0 on 16 cases could not see an unseeded one (track p7-glue). Each run
is its own process and run folder (stage ``ssd``, variants ``det<mode>`` and ``det<mode>-r2``,
e.g. ``detlean``); the judge
(stage ``ssdjudge``) compares, step by step: the logged ``loss`` (rounded by the Trainer), the
unrounded ``grad_norm``, ``learning_rate`` and ``target_tokens``, plus the final adapter file.

    python -m vlsft.ssd --arm Bt                 # both runs, then the judge (one GPU)
    python -m vlsft.ssd --arm Bt --det hf        # the same under transformers' full mode
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import determinism, frozen
from vlsft import model as M

SSD_STEPS = 50  # coding choice (rule 19): past the 25 warm-up updates; minutes per run
COMPARED = ("loss", "grad_norm", "learning_rate", "target_tokens")


def ssd_train(
    cfg: Any,
    root: Path,
    arm: str,
    seed: int,
    *,
    rep: int,
    model_dir: Path,
    train_cases: Sequence[Any],
    inputs: Mapping[str, str],
    report_to: Sequence[str],
    warn_only: bool,
    steps: int = SSD_STEPS,
    device: str = "cuda",
    dtype: Any = None,
    det_mode: str = determinism.DEFAULT,
) -> Path:
    from vlsft.train import train_job

    per_epoch = math.ceil(len(train_cases) / cfg.get("train.per_device_batch"))
    folder, _, _ = train_job(
        cfg,
        root,
        arm,
        seed,
        phase="pilot",
        stage="ssd",
        variant=f"det{det_mode}" if rep == 1 else f"det{det_mode}-r{rep}",
        model_dir=model_dir,
        train_cases=train_cases,
        eval_cases=None,
        inputs=inputs,
        plan={"steps_per_epoch": per_epoch, "save_steps": steps, "max_steps": steps},
        report_to=report_to,
        device=device,
        dtype=dtype,
        determinism=determinism.describe(det_mode, warn_only),
    )
    return folder


def _log(folder: Path) -> list[dict[str, Any]]:
    from vlsft.p7 import train_records

    return train_records(folder / "metrics.jsonl")


def compare(a: Path, b: Path) -> dict[str, tuple[bool, Any]]:
    """Criterion -> (equal?, detail) for two same-seed runs."""
    la, lb = _log(a), _log(b)
    out: dict[str, tuple[bool, Any]] = {}
    sa, sb = [r["step"] for r in la], [r["step"] for r in lb]
    out["same logged steps"] = (sa == sb, {"n": [len(sa), len(sb)]})
    for key in COMPARED:
        first = next(
            (
                {"step": x["step"], "a": x.get(key), "b": y.get(key)}
                for x, y in zip(la, lb, strict=False)
                if x.get(key) != y.get(key)
            ),
            None,
        )
        out[f"identical per-step {key}"] = (first is None and sa == sb, first or "all equal")
    finite = all(math.isfinite(r["loss"]) for r in la + lb)
    out["no NaN or inf in the loss"] = (finite, la[-1]["loss"] if la else None)
    ha, hb = (_adapter_sha(f) for f in (a, b))
    out["identical final adapter file (sha256)"] = (ha == hb, {"a": ha[:16], "b": hb[:16]})
    return out


def _adapter_sha(folder: Path) -> str:
    last = sorted(
        (folder / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])
    )[-1]
    return frozen.sha256_file(last / "adapter_model.safetensors")


def judge(
    cfg: Any, root: Path, arm: str, seed: int, a: Path, b: Path, inputs: Mapping[str, str]
) -> bool:
    from vlsft.pchecks import Check

    chk = Check(
        cfg,
        root,
        tag="ssdjudge",
        arm=arm,
        seed=seed,
        variant="judge",
        inputs=inputs,
        determinism="compares two runs; no randomness",
        parent_run=a.name,
    )

    def body(c: Check) -> None:
        c.result["info"] |= {"run_a": a.name, "run_b": b.name}
        for name, (ok, detail) in compare(a, b).items():
            c.crit(name, ok, detail)

    return chk.run(body)


def _child(cmd: list[str]) -> Path | None:
    fd, tmp = tempfile.mkstemp(prefix="ssd-", suffix=".txt")  # /tmp: container-local
    os.close(fd)
    out = Path(tmp)
    try:
        print(f"=== {time.strftime('%H:%M:%S')} {' '.join(cmd)}", flush=True)
        if subprocess.run([*cmd, "--out-file", str(out)]).returncode:
            return None
        return Path(out.read_text(encoding="utf-8").strip())
    finally:
        out.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.ssd", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--seed", type=int, default=9000, help="default 9000 (D-087 pilot seed)")
    p.add_argument("--rep", type=int, default=None, help="internal: run one repetition only")
    p.add_argument("--steps", type=int, default=SSD_STEPS)
    p.add_argument("--warn-only", action="store_true", help="deterministic algos warn only")
    p.add_argument("--det", choices=determinism.MODES, default=determinism.DEFAULT)
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)
    if a.rep is None:  # parent: two child processes, then the judge (CPU only)
        from vlsft import runs

        print(f"code pinned to {runs.pin_code()[:12]} (every job refuses other code)", flush=True)
        base = [sys.executable, "-m", "vlsft.ssd", "--arm", a.arm, "--seed", str(a.seed)]
        base += ["--steps", str(a.steps), "--det", a.det]
        base += ["--warn-only"] if a.warn_only else []
        base += ["--no-wandb"] if a.no_wandb else []
        base += ["--server-root", str(a.server_root)] if a.server_root else []
        folders = []
        for rep in (1, 2):
            f = _child([*base, "--rep", str(rep)])
            if f is None:
                print(f"same-seed run {rep} failed; stopping", flush=True)
                return 1
            folders.append(f)
        from vlsft.train import load_cfg

        cfg = load_cfg(a.arm)
        root = a.server_root or Path(cfg.get("paths.server_root"))
        return 0 if judge(cfg, root, a.arm, a.seed, *folders, inputs={}) else 1

    determinism.enable(a.seed, warn_only=a.warn_only, mode=a.det)  # D-071: before CUDA
    from vlsft.train import load_cfg, require_one_gpu

    require_one_gpu()
    cfg = load_cfg(a.arm)
    root = a.server_root or Path(cfg.get("paths.server_root"))
    model_dir = root / "models" / M.MODEL_NAME
    frozen.verify_model(model_dir, M.sha_file_of(model_dir))
    cases, inputs = M.load_cases(cfg, root, ["R"])
    inputs = {**inputs, M.sha_file_of(model_dir).name: frozen.sha256_file(M.sha_file_of(model_dir))}
    folder = ssd_train(
        cfg,
        root,
        a.arm,
        a.seed,
        rep=a.rep,
        model_dir=model_dir,
        train_cases=cases["R"],
        inputs=inputs,
        report_to=[] if a.no_wandb else list(cfg.get("tracking.report_to")),
        warn_only=a.warn_only,
        steps=a.steps,
        det_mode=a.det,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
