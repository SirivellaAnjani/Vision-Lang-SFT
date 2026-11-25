"""D-113 monitor: greedy, batch 1, the 64 frozen ``monitor_ids-v1`` V cases at every saved
half-epoch checkpoint of a training run (guide §5.5, §5.7; D-072, D-113).

Rule 27: its own job, on saved checkpoints, never inside training. Each checkpoint is one M4
generation pass (``vlsft.generate.gen_job``) in its own run folder, variant
``<train variant>-m<step>``; the model is rebuilt per checkpoint with ``vlsft.model.load_trained``
(A1's merger restored in fp32 and checked). Monitoring only: the S4 / empty-output readings
(P9 gates) are an analysis step on these generations.

    python -m vlsft.monitor_gen --train-run /data/DLproject/runs/<train run ID>
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import frozen, nll, runs
from vlsft import generate as G
from vlsft import model as M


class MonitorJobError(RuntimeError):
    """The frozen monitor IDs don't match V, or the run has nothing to monitor."""


def monitor_ids(cfg: Any, server_root: Path) -> tuple[list[int], dict[str, str]]:
    """The frozen monitor case IDs (hash-checked against the config pin) and their input hash."""
    pin = cfg.get("frozen.monitor_ids")
    folder = frozen.load_frozen(
        server_root / "data" / "processed", pin["name"], pin["version"], pin["sha256"]
    )
    with (folder / "monitor_ids.csv").open(encoding="utf-8") as fh:
        ids = [int(r["uid"]) for r in csv.DictReader(fh)]
    return ids, {f"{pin['name']}-v{pin['version']}/SHA256SUMS": pin["sha256"]}


def monitor_cases(cfg: Any, ids: Sequence[int], v_cases: Sequence[Any]) -> list[Any]:
    """The monitor cases, in uid order; all must be V cases and there must be monitor.n_cases."""
    n = cfg.get("monitor.n_cases")
    if len(set(ids)) != len(ids) or len(ids) != n:
        raise MonitorJobError(f"{len(ids)} monitor IDs ({len(set(ids))} distinct); need {n}")
    by_uid = {c.uid: c for c in v_cases}
    if missing := sorted(set(ids) - set(by_uid)):
        raise MonitorJobError(f"monitor IDs not in V: {missing[:10]}")
    return [by_uid[u] for u in sorted(ids)]


def already_done(runs_dir: Path, train_run: str) -> set[str]:
    """Checkpoints of ``train_run`` that already have a finished D-113 pass (a re-run resumes)."""
    out = set()
    for summ in runs_dir.glob("*/gen_summary.json"):
        folder = summ.parent
        if runs.read_status(folder) != runs.DONE:
            continue
        if json.loads(summ.read_text(encoding="utf-8")).get("monitor") != "D-113":
            continue
        meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
        if meta.get("parent_run") == train_run:
            out.add(meta["checkpoint"])
    return out


def variant(train_variant: str | None, step: int) -> str:
    return f"{train_variant}-m{step}" if train_variant else f"m{step}"


def monitor_job(
    cfg: Any,
    server_root: Path,
    *,
    train_run: Path,
    meta: Mapping[str, Any],
    arm: str,
    seed: int,
    model_dir: Path,
    cases: Sequence[Any],
    inputs: Mapping[str, str],
    steps: Sequence[int] | None = None,
    device: str = "cuda",
    dtype: Any = None,
) -> list[Path]:
    """One generation folder per checkpoint; returns them in step order."""
    import torch

    dtype = dtype or torch.bfloat16
    ckpts = nll.checkpoints(train_run)
    if steps:
        ckpts = [c for c in ckpts if int(c.name.split("-")[1]) in set(steps)]
        if not ckpts:
            raise MonitorJobError(f"none of steps {list(steps)} saved under {train_run.name}")
    done = already_done(server_root / "runs", train_run.name)
    if skip := [c.name for c in ckpts if c.name in done]:
        print(f"monitor: already done for {skip} (kept, not repeated)", flush=True)
    ckpts = [c for c in ckpts if c.name not in done]
    condition = "real" if M.arm_has_image(arm) else "no_image"  # the arm's own condition (D-113)
    proc = M.load_processor(model_dir, cfg) if ckpts else None
    folders = []
    for ckpt in ckpts:
        step = int(ckpt.name.split("-")[1])
        model, info = M.load_trained(model_dir, ckpt, cfg, dtype, device)
        try:
            folder, rows = G.gen_job(
                cfg,
                server_root,
                arm=arm,
                seed=seed,
                phase=meta["phase"],
                model=model,
                proc=proc,
                cases=cases,
                slice_="V",
                condition=condition,
                variant=variant(meta.get("variant"), step),
                inputs=inputs,
                parent_run=train_run.name,
                checkpoint=ckpt.name,
                device=device,
                extra={**info, "monitor": "D-113", "train_variant": meta.get("variant")},
            )
        finally:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        empty = sum(not r["output"].strip() for r in rows)
        cap = sum(r["hit_cap"] for r in rows)
        print(f"monitor {ckpt.name}: {len(rows)} outputs, {empty} empty, {cap} cap hits -> "
              f"{folder.name}", flush=True)  # fmt: skip
        folders.append(folder)
    return folders


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.monitor_gen", description=__doc__.splitlines()[0]
    )
    p.add_argument("--train-run", type=Path, required=True, help="runs/<train run ID> folder")
    p.add_argument("--steps", type=int, nargs="*", help="checkpoint steps (default: every one)")
    p.add_argument("--out-file", type=Path, default=None, help="write the folders here")
    a = p.parse_args(argv)
    from vlsft.train import job_config, require_one_gpu

    require_one_gpu()
    cfg, root, arm, seed, meta = job_config(a.train_run)
    ids, id_hash = monitor_ids(cfg, root)
    cases, inputs = M.load_cases(cfg, root, ["V"])
    folders = monitor_job(
        cfg,
        root,
        train_run=a.train_run,
        meta=meta,
        arm=arm,
        seed=seed,
        model_dir=root / "models" / M.MODEL_NAME,
        cases=monitor_cases(cfg, ids, cases["V"]),
        inputs={**inputs, **id_hash},
        steps=a.steps,
    )
    if a.out_file:
        a.out_file.write_text("".join(f"{f}\n" for f in folders), encoding="utf-8")
    print(f"monitor done: {len(folders)} checkpoint passes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
