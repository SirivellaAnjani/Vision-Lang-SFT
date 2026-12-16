"""A27 mandatory 2-step H100 GPU smoke gate (D-252): mixed 1/2-image collation, batch-16 VRAM,
fp32 merger save/reload, and schema-v2 generation (real + no_image).

PLUMBING GATE, NOT A RESULT: runs strictly before launching the 5-seed A27 training array to
verify TRL 0.25.0 ``DataCollatorForVisionLanguageModeling`` + ``Qwen2_5_VLProcessor`` on mixed
1-view / 2-view batches and measure H100 80 GB peak VRAM at batch 16 with 512*28^2 px per image.

Server (Fir GPU job ``slurm/a27_01_gpu_smoke.sbatch``):
    CUDA_VISIBLE_DEVICES=0 python -m vlsft.a27_smoke --server-root "$JOB_ROOT"
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import frozen, generate, paths, runs, schema
from vlsft import model as M
from vlsft import train as T
from vlsft.data import cohort

PHASE = "a27"
ARM = "A27"
SMOKE_SEED = 9000  # pilot seed accepted by seeds.seeds_json (D-087); never merges into main


class SmokeError(RuntimeError):
    """An A27 two-view smoke check failed."""


def select_smoke_cases(
    train_cases: Sequence[cohort.Case],
    val_cases: Sequence[cohort.Case],
    *,
    batch_size: int = 16,
    n_one_view_in_train: int = 2,
    n_gen_each: int = 2,
) -> tuple[list[cohort.Case], list[cohort.Case], list[cohort.Case]]:
    """Pick deterministic R/V subsets for the 2-step smoke check.

    Returns ``(all_two_view_batch, mixed_train_cases, gen_cases)`` where:
    - ``all_two_view_batch`` has ``batch_size`` two-view cases (worst-case 16x2-view batch);
    - ``mixed_train_cases`` has ``2 * batch_size`` cases (``2 * batch_size - n_one_view_in_train``
      two-view + ``n_one_view_in_train`` frontal-only) for 2 training steps at ``batch_size``;
    - ``gen_cases`` has ``n_gen_each`` two-view + ``n_gen_each`` frontal-only V cases.
    """
    if batch_size < 2:
        raise SmokeError(f"batch_size must be >= 2, got {batch_size}")
    if not 1 <= n_one_view_in_train < batch_size:
        raise SmokeError(
            f"n_one_view_in_train must be in [1, {batch_size - 1}], got {n_one_view_in_train}"
        )
    r_two = [c for c in train_cases if c.has_lateral]
    r_one = [c for c in train_cases if not c.has_lateral]
    need_r_two = 2 * batch_size - n_one_view_in_train
    if len(r_two) < max(batch_size, need_r_two) or len(r_one) < n_one_view_in_train:
        raise SmokeError(
            f"R slice lacks smoke cases: have {len(r_two)} two-view, {len(r_one)} one-view; "
            f"need {max(batch_size, need_r_two)} and {n_one_view_in_train}"
        )
    v_two = [c for c in val_cases if c.has_lateral]
    v_one = [c for c in val_cases if not c.has_lateral]
    if len(v_two) < n_gen_each or len(v_one) < n_gen_each:
        raise SmokeError(
            f"V slice lacks smoke cases: have {len(v_two)} two-view, {len(v_one)} one-view; "
            f"need {n_gen_each} each"
        )
    all_two_batch = list(r_two[:batch_size])
    mixed_train = [*r_two[:need_r_two], *r_one[:n_one_view_in_train]]
    gen_cases = [*v_two[:n_gen_each], *v_one[:n_gen_each]]
    return all_two_batch, mixed_train, gen_cases


def verify_collated_batch(
    proc: Any,
    cases: Sequence[cohort.Case],
    *,
    label: str,
) -> dict[str, Any]:
    """Run TRL's ``DataCollatorForVisionLanguageModeling`` on ``cases`` and verify invariants.

    Checks:
    - exact ``image_grid_thw`` row count == sum of views across the batch (e.g. 32 or 30);
    - exact ``<|image_pad|>`` count in ``input_ids`` == ``sum(t*h*w) // merge_size**2``;
    - zero ``<|image_pad|>`` tokens supervised (``labels != -100``);
    - every example has > 0 supervised completion tokens.
    """
    ds = M.CaseDataset(cases, ARM, views=cohort.VIEWS_TWO_VIEW)
    examples = [ds[i] for i in range(len(cases))]
    want_imgs = sum(len(e["images"]) for e in examples)
    coll = M.collator(proc)
    batch = coll(examples)
    pad_id = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    merge = int(proc.image_processor.merge_size)
    grid = batch.get("image_grid_thw")
    if grid is None:
        raise SmokeError(f"{label}: image_grid_thw missing from collated batch")
    n_grid_rows = int(grid.reshape(-1, 3).shape[0])
    if n_grid_rows != want_imgs:
        raise SmokeError(f"{label}: image_grid_thw has {n_grid_rows} rows, expected {want_imgs}")
    want_pads = sum(int(t) * int(h) * int(w) for t, h, w in grid.reshape(-1, 3).tolist()) // (
        merge * merge
    )
    ids = batch["input_ids"]
    labels = batch["labels"]
    got_pads = int((ids == pad_id).sum())
    if got_pads != want_pads or got_pads == 0:
        raise SmokeError(f"{label}: {got_pads} <|image_pad|> tokens != expected {want_pads}")
    sup_mask = labels != -100
    sup_pads = int(((ids == pad_id) & sup_mask).sum())
    if sup_pads != 0:
        raise SmokeError(f"{label}: {sup_pads} <|image_pad|> tokens are supervised")
    per_row_sup = [int(sup_mask[i].sum()) for i in range(ids.shape[0])]
    if any(x <= 0 for x in per_row_sup):
        raise SmokeError(f"{label}: zero supervised tokens on row(s) {per_row_sup}")
    return {
        "label": label,
        "n_rows": len(cases),
        "n_two_view": sum(c.has_lateral for c in cases),
        "n_one_view": sum(not c.has_lateral for c in cases),
        "n_images": want_imgs,
        "grid_rows": n_grid_rows,
        "total_image_tokens": got_pads,
        "seq_len": int(ids.shape[1]),
        "min_target_tokens": min(per_row_sup),
        "max_target_tokens": max(per_row_sup),
    }


def render_smoke_text(summary: Mapping[str, Any]) -> str:
    lines = [
        "=== A27 Two-View 2-Step GPU Smoke Gate (D-252; PLUMBING, NOT A RESULT) ===",
        f"verdict: {'PASS' if summary.get('passed') else 'FAIL'}",
        f"smoke_run_id: {summary.get('smoke_run_id')}",
        f"batch_size: {summary.get('batch_size')}",
        f"trainable: {summary.get('trainable')} (expected {summary.get('expected_trainable')})",
        f"merger_dtype: {summary.get('merger_dtype')}",
        f"loss_first: {summary.get('loss_first')} | loss_last: {summary.get('loss_last')} | "
        f"finite: {summary.get('loss_finite')}",
        f"peak_allocated_gib: {summary.get('peak_allocated_gib')} | "
        f"peak_reserved_gib: {summary.get('peak_reserved_gib')}",
        f"sec_per_step_wall: {summary.get('sec_per_step_wall')}",
        f"collator_all_two_view: {summary.get('collator_all_two_view')}",
        f"collator_mixed: {summary.get('collator_mixed')}",
        f"reload_merger_fix: {summary.get('reload_merger_fix')}",
        f"gen_real_run: {summary.get('gen_real_run')} | views: {summary.get('gen_real_views')}",
        f"gen_noimg_run: {summary.get('gen_noimg_run')} | views: {summary.get('gen_noimg_views')}",
    ]
    return "\n".join(lines) + "\n"


def run_smoke(
    root: Path,
    *,
    batch_size: int = 16,
    steps: int = 2,
    n_one_view_in_train: int = 2,
    n_gen_each: int = 2,
    device: str = "cuda",
) -> tuple[Path, dict[str, Any]]:
    """Run the full 2-step A27 smoke gate and return ``(smoke_folder, summary)``."""
    import torch

    cuda = device == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    T.require_train_keys(cfg, "a27 smoke")
    if batch_size != cfg.get("train.per_device_batch"):
        from vlsft.config import override

        override(cfg, "train.per_device_batch", batch_size, "a27 smoke --batch")
    if not cuda:
        from vlsft.config import override

        override(cfg, "optim.name", "adamw_torch", "a27 smoke CPU")

    model_dir = root / "models" / M.MODEL_NAME
    if cuda:
        frozen.verify_model(model_dir, M.sha_file_of(model_dir))
    cases, inputs = M.load_cases(cfg, root, ["R", "V"])
    sha_file = M.sha_file_of(model_dir)
    if sha_file.is_file():
        inputs = {**inputs, sha_file.name: frozen.sha256_file(sha_file)}

    all_two_batch, mixed_train, gen_cases = select_smoke_cases(
        cases["R"],
        cases["V"],
        batch_size=batch_size,
        n_one_view_in_train=n_one_view_in_train,
        n_gen_each=n_gen_each,
    )

    proc = M.load_processor(model_dir, cfg)
    coll_all2 = verify_collated_batch(proc, all_two_batch, label="all_two_view_batch")
    mixed_preview = [
        *mixed_train[: batch_size - n_one_view_in_train],
        *mixed_train[-n_one_view_in_train:],
    ]
    coll_mixed = verify_collated_batch(proc, mixed_preview, label="mixed_2view_1view_batch")

    t0 = time.perf_counter()
    folder, train_summary, _ = T.train_job(
        cfg,
        root,
        ARM,
        SMOKE_SEED,
        phase=PHASE,
        stage="smoke",
        variant="2view",
        model_dir=model_dir,
        train_cases=mixed_train,
        eval_cases=gen_cases,
        inputs=inputs,
        plan={"steps_per_epoch": steps, "save_steps": steps, "max_steps": steps},
        report_to=[],
        device=device,
        dtype=dtype,
        run_kind="ablation A27 2-step GPU smoke gate (D-252; plumbing, not a result)",
    )

    ckpt_name = f"checkpoint-{steps}"
    ckpt_dir = folder / "checkpoints" / ckpt_name
    try:
        if not ckpt_dir.is_dir():
            raise SmokeError(f"smoke checkpoint missing: {ckpt_dir}")

        model, reload_info = M.load_trained(model_dir, ckpt_dir, cfg, dtype, device)
        try:
            real_dir, real_rows = generate.gen_job(
                cfg,
                root,
                arm=ARM,
                seed=SMOKE_SEED,
                phase=PHASE,
                model=model,
                proc=proc,
                cases=gen_cases,
                slice_="V",
                condition="real",
                variant=f"smokeimg-c{steps}",
                inputs=inputs,
                parent_run=folder.name,
                checkpoint=ckpt_name,
                device=device,
                extra=reload_info,
                run_kind="ablation A27 smoke gen (real)",
            )
            noimg_dir, noimg_rows = generate.gen_job(
                cfg,
                root,
                arm=ARM,
                seed=SMOKE_SEED,
                phase=PHASE,
                model=model,
                proc=proc,
                cases=gen_cases,
                slice_="V",
                condition="no_image",
                variant=f"smokenoimg-c{steps}",
                inputs=inputs,
                parent_run=folder.name,
                checkpoint=ckpt_name,
                device=device,
                extra=reload_info,
                run_kind="ablation A27 smoke gen (no_image)",
            )
        finally:
            del model
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()

        want_real_views = [2 if c.has_lateral else 1 for c in gen_cases]
        got_real_views = [r["n_views"] for r in real_rows]
        got_noimg_views = [r["n_views"] for r in noimg_rows]
        if got_real_views != want_real_views:
            raise SmokeError(f"real gen n_views {got_real_views} != expected {want_real_views}")
        if any(v != 0 for v in got_noimg_views):
            raise SmokeError(f"no_image gen n_views {got_noimg_views} != all 0")
        if not all(
            r["schema_version"] == schema.SCHEMA_VERSION_TWO_VIEW for r in real_rows + noimg_rows
        ):
            raise SmokeError("smoke generations did not use schema_version=2")
    except BaseException as exc:
        runs.set_status(folder, f"failed: {type(exc).__name__}: {exc}".splitlines()[0][:300])
        raise

    grads = train_summary.get("first_step_grads", {})
    eval_losses = train_summary.get("eval_loss", {})
    eval_finite = all(math.isfinite(float(v)) for v in eval_losses.values())
    passed = bool(
        train_summary.get("loss_finite")
        and math.isfinite(float(train_summary.get("loss_first", float("nan"))))
        and math.isfinite(float(train_summary.get("loss_last", float("nan"))))
        and eval_finite
        and train_summary.get("merger_dtype") == "float32"
        and reload_info.get("merger_fix") in ("fix1", "fix2")
        and grads.get("vision_with_grad") == 0
        and grads.get("merger_with_grad", 0) > 0
        and grads.get("lora_grad_nonzero", 0) > 0
        and runs.read_status(real_dir) == runs.DONE
        and runs.read_status(noimg_dir) == runs.DONE
    )
    summary: dict[str, Any] = {
        "PLUMBING_NOT_A_RESULT": True,
        "passed": passed,
        "smoke_run_id": folder.name,
        "batch_size": batch_size,
        "steps": steps,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "views": cohort.VIEWS_TWO_VIEW,
        "trainable": train_summary.get("trainable"),
        "expected_trainable": train_summary.get("expected_trainable"),
        "merger_dtype": train_summary.get("merger_dtype"),
        "loss_first": train_summary.get("loss_first"),
        "loss_last": train_summary.get("loss_last"),
        "loss_finite": train_summary.get("loss_finite"),
        "first_step_grads": grads,
        "peak_allocated_gib": train_summary.get("peak_allocated_gib"),
        "peak_reserved_gib": train_summary.get("peak_reserved_gib"),
        "sec_per_step_wall": train_summary.get("sec_per_step_wall"),
        "collator_all_two_view": coll_all2,
        "collator_mixed": coll_mixed,
        "reload_merger_fix": reload_info.get("merger_fix"),
        "gen_real_run": real_dir.name,
        "gen_real_views": got_real_views,
        "gen_noimg_run": noimg_dir.name,
        "gen_noimg_views": got_noimg_views,
    }
    (folder / "a27_smoke_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    txt = render_smoke_text(summary)
    (folder / "a27_smoke_summary.txt").write_text(txt, encoding="utf-8")
    print(txt, flush=True)
    if not passed:
        runs.set_status(folder, "failed: smoke checks did not all pass")
        raise SmokeError("A27 smoke gate checks did not all pass (see a27_smoke_summary.json)")
    return folder, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.a27_smoke", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--batch", type=int, default=16, help="per-device batch size (default: 16)")
    p.add_argument("--steps", type=int, default=2, help="training steps (default: 2)")
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)
    T.require_one_gpu()
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    root = paths.resolve_server_root(cfg, a.server_root)
    folder, _ = run_smoke(root, batch_size=a.batch, steps=a.steps, device="cuda")
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
