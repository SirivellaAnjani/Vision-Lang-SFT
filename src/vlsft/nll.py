"""F5: per-case summed NLL and target-token count, teacher-forced (guide §4 item 1; M2 spec §2.6).

The one val-loss quantity for the LR choice and the checkpoint choice is
``sum NLL / sum target tokens`` over V, from this hook (guide §4 item 1, D-057, D-111). The
Trainer's ``eval_loss`` is a plain mean of per-batch token means (fact check, major), so it is only
logged and compared in P4. Each case is its own batch of one, rendered by TRL's own collator, so
the supervised tokens are exactly ``<impression><|im_end|>\\n`` (D-162).

As a job (rule 27): ``python -m vlsft.nll --train-run <runs/ID> --slice V`` scores the base model
(step 0: adapter off; A1's merger in fp32, D-093 P4b) and every ``checkpoint-*`` of a training run,
and writes ``nll.csv`` (step, case_id, nll_sum, n_tokens) in its own job folder.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs
from vlsft import model as M

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("nll")


def autocast(device: str, enabled: bool) -> Any:
    import torch

    if device == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def per_case_nll(
    model: Any,
    proc: Any,
    rows: Sequence[Mapping[str, Any]],
    device: str,
    *,
    amp: bool = True,
) -> list[tuple[float, int]]:
    """(summed NLL in nats, target-token count) per row, in row order, model in eval mode."""
    import torch
    import torch.nn.functional as F

    coll = M.collator(proc)
    was_training = model.training
    model.eval()
    out = []
    try:
        for r in rows:
            batch = coll([M.RowDataset([r])[0]])
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            with torch.no_grad(), autocast(device, amp):
                logits = model(**batch).logits
            shift_logits = logits[0, :-1].float()
            shift_labels = labels[0, 1:]
            keep = shift_labels != -100
            nll = F.cross_entropy(shift_logits[keep], shift_labels[keep], reduction="sum")
            out.append((float(nll), int(keep.sum())))
    finally:
        model.train(was_training)
    return out


def token_loss(pairs: Sequence[tuple[float, int]]) -> float:
    return sum(n for n, _ in pairs) / sum(t for _, t in pairs)


def batch_mean_loss(pairs: Sequence[tuple[float, int]], batch: int) -> float:
    """What the Trainer's eval_loss computes: the mean over batches of per-batch token means."""
    means = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        means.append(sum(n for n, _ in chunk) / sum(t for _, t in chunk))
    return sum(means) / len(means)


def checkpoints(train_folder: Path) -> list[Path]:
    found = sorted(
        (train_folder / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])
    )
    if not found:
        raise SystemExit(f"no checkpoint-* under {train_folder / 'checkpoints'}")
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.nll", description=__doc__.splitlines()[0])
    p.add_argument("--train-run", type=Path, required=True, help="runs/<train run ID> folder")
    p.add_argument("--slice", default="V", choices=("V", "R", "T10", "T20"))
    p.add_argument("--steps", type=int, nargs="*", help="checkpoint steps (default: all + 0)")
    p.add_argument("--no-step0", action="store_true", help="skip the base-model reference")
    a = p.parse_args(argv)
    import torch

    from vlsft.train import job_config, require_one_gpu

    require_one_gpu()
    cfg, root, arm, seed, train_meta = job_config(a.train_run)
    model_dir = root / "models" / M.MODEL_NAME
    cases, inputs = M.load_cases(cfg, root, [a.slice])
    rows = M.make_rows(cases[a.slice], arm)
    amp = True  # matches the Trainer's eval forward (bf16 autocast); P4 checks the two agree
    run_id = runs.build_run_id(
        phase=train_meta["phase"],
        stage="nll",
        arm=arm,
        seed=seed,
        variant=f"{a.slice}",
        cfg6=cfg.cfg6(),
    )
    folder = runs.create_job_folder(root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    manifest.write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=REPO,
        run_seed=seed,
        inputs_sha256=inputs,
        determinism="set_seed only (D-071)",
        parent_run=a.train_run.name,
        checkpoint="all" if not a.steps else ",".join(map(str, a.steps)),
    )
    summary: dict[str, Any] = {"slice": a.slice, "n_cases": len(rows), "autocast_bf16": amp}
    try:
        proc = M.load_processor(model_dir, cfg)
        ckpts = checkpoints(a.train_run)
        if a.steps:
            ckpts = [c for c in ckpts if int(c.name.split("-")[1]) in set(a.steps)]
        todo: list[tuple[int, Path | None]] = [] if a.no_step0 else [(0, None)]
        todo += [(int(c.name.split("-")[1]), c) for c in ckpts]
        with (folder / "nll.csv").open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
            for step, ckpt in todo:
                t0 = time.perf_counter()
                if ckpt is None:
                    model = M.load_model(model_dir, torch.bfloat16, "cuda")
                    if cfg.get("merger.train"):
                        M.cast_merger_fp32(model)  # the P4b reference for A1 (D-093)
                    model.eval()
                else:
                    model, _ = M.load_trained(model_dir, ckpt, cfg, torch.bfloat16, "cuda")
                pairs = per_case_nll(model, proc, rows, "cuda", amp=amp)
                for c, (nll, tok) in zip(cases[a.slice], pairs, strict=True):
                    w.writerow([step, c.uid, repr(nll), tok])
                fh.flush()
                summary[f"loss_step{step}"] = token_loss(pairs)
                log.info(
                    "step %d: token loss %.6f (%.0f s)",
                    step,
                    token_loss(pairs),
                    time.perf_counter() - t0,
                )
                print(
                    f"step {step}: token-averaged {a.slice} loss {token_loss(pairs):.6f}",
                    flush=True,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()
        (folder / "nll_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    print(f"nll job {folder}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
