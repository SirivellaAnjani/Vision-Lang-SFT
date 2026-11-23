"""S-run: a throwaway end-to-end GPU smoke run. PLUMBING, NOT A RESULT (D-081 convention).

Nothing it writes is scored, reported or used for a decision. It doesn't replace P0-P9 or M3/M4
(DLProject ``research/pilot_definition_check.md`` §5; plan §5.2 "S-run" row, Tier 2, rule 19).

One arm per process: load Qwen2.5-VL-3B-Instruct (bf16, sdpa, offline) -> plain PEFT LoRA -> ~16
M1 rows (Bt: no image; A1: with image) -> 30-50 TRL ``SFTTrainer`` steps (``max_length=None``) ->
greedy-generate 5 cases in memory -> save the adapter -> reload base + adapter fresh -> generate
again -> ``generations.jsonl`` (M0 schema v1) in its own gen folder. Prints seconds per step,
peak memory and the outputs. Run folders: ``runs/xsrun-{train,gen}-<arm>-...`` (D-144).

S-run-only settings (flagged here, not config keys): LoRA on the 7 LM linears, r 16 / alpha 32 /
dropout 0.05 (D-063, register #25); LR 1e-4 constant, no warm-up; non-reentrant gradient
checkpointing (#47); greedy, ``max_new_tokens`` 128 (#50), ``repetition_penalty=1.0`` (D-086).
Cases: the R slice of ``--split-csv`` if given, else the first cohort cases by uid, and then the
``split`` field "R" is a placeholder (no split exists yet). The generated cases are training cases.

On the server, one GPU per process: ``CUDA_VISIBLE_DEVICES=0 python scripts/smoke_e2e.py --arm Bt``
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import io
import json
import logging
import math
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import frozen, manifest, prompts, runs, schema
from vlsft.config import load_config, pilot_banner
from vlsft.data import cohort, source

REPO = Path(__file__).resolve().parents[1]
MODEL_NAME = "Qwen2.5-VL-3B-Instruct"
PHASE = "xsrun"  # an extra run between phases (D-144 run-ID rule), never a pilot P-step
LORA_TARGETS = (
    r"^model\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
)
EXPECTED_3B_TRAINABLE = 29_933_568  # D-063; guide P4 (37,152,768 = vision MLPs leaked)
LR = 1.0e-4
DECODING = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 128,
    "repetition_penalty": 1.0,  # D-086: a keyword, never Qwen's shipped 1.05
    "temperature": None,  # the shipped generation_config says do_sample=true, temperature 1e-6
    "use_cache": True,
}
CHECKPOINT = "checkpoints/final"
log = logging.getLogger("smoke_e2e")


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


def sha_file_of(model_dir: Path) -> Path:
    return model_dir.parent / f"{model_dir.name}.sha256"  # not with_suffix: the name has dots


def load_cases(
    local_dir: Path, shard_sha256: Mapping[str, str], n: int, split_csv: Path | None = None
) -> list[cohort.Case]:
    """M1's path: shard hashes, rows, the cohort rule. Only R-slice cases if a split is given."""
    source.check_shards(local_dir, shard_sha256)
    cases = cohort.build_cohort(source.load_rows(local_dir, shard_sha256)).cases
    if split_csv is not None:
        with split_csv.open(encoding="utf-8") as fh:
            train = {int(r["uid"]) for r in csv.DictReader(fh) if r["slice"] == "R"}
        cases = [c for c in cases if c.uid in train]
    if len(cases) < n:
        raise SystemExit(f"only {len(cases)} usable cases, need {n}")
    return cases[:n]


def make_rows(cases: Sequence[cohort.Case], arm: str) -> list[dict[str, Any]]:
    """M1's row builder; the only arm difference is the image (D-116)."""
    from PIL import Image

    has_image = arm == "A1"
    rows = [
        prompts.build_row(
            case_id=c.uid,
            findings=c.findings,
            impression=c.impression,
            condition="real" if has_image else "no_image",
            image=Image.open(io.BytesIO(c.frontal)) if has_image else None,
            arm_has_image=has_image,
        )
        for c in cases
    ]
    prompts.check_rows(rows)
    return rows


class RowDataset:
    """Fresh dicts on every fetch (TRL's collator rewrites rows in place), three columns only."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        return {
            "prompt": copy.deepcopy(r["prompt"]),
            "completion": copy.deepcopy(r["completion"]),
            "images": list(r["images"]),
        }


def load_model(model_dir: Path, dtype: Any, device: str) -> Any:
    from transformers import Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.to(device)


def load_processor(model_dir: Path, cfg: Any) -> Any:
    import transformers

    proc = transformers.AutoProcessor.from_pretrained(model_dir)
    proc.image_processor = transformers.Qwen2VLImageProcessor.from_pretrained(
        model_dir,
        min_pixels=cfg.get("processor.min_pixels"),
        max_pixels=cfg.get("processor.max_pixels"),
    )  # D-083; the slow class (D-084), as in tests/test_rows_trl.py
    return proc


def generate(model: Any, proc: Any, rows: Sequence[Mapping[str, Any]], device: str) -> list[dict]:
    """Greedy, one case at a time, rendered the way TRL's collator renders the prompt."""
    import torch
    from trl.data_utils import prepare_multimodal_messages

    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    out = []
    for r in rows:
        msgs = prepare_multimodal_messages(copy.deepcopy(r["prompt"]), images=list(r["images"]))
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(
            text=[text],
            images=list(r["images"]) or None,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            ids = model.generate(**enc, **DECODING)
        new = ids[0, enc["input_ids"].shape[1] :].tolist()
        out.append(
            {
                "ids": new,
                "output": proc.tokenizer.decode(new, skip_special_tokens=True),
                "hit_cap": len(new) >= DECODING["max_new_tokens"] and new[-1] not in eos,
                "seconds": round(time.perf_counter() - t0, 3),
            }
        )
    return out


def _gib(n_bytes: int) -> float:
    return round(n_bytes / 2**30, 2)


def run_arm(
    cfg: Any,
    server_root: Path,
    arm: str,
    model_dir: Path,
    cases: Sequence[cohort.Case],
    *,
    steps: int,
    batch: int,
    n_gen: int,
    cases_note: str,
    device: str,
    dtype: Any,
) -> dict[str, Any]:
    """Train one arm, generate before and after a save/reload, write two run folders."""
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cuda = device == "cuda"
    seed = cfg.get("seeds.pilot")[0]
    gen_variant = f"{'img' if arm == 'A1' else 'noimg'}-c{steps}"
    ids = {
        stage: runs.build_run_id(
            phase=PHASE, stage=stage, arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
        )
        for stage, variant in (("train", "smoke"), ("gen", gen_variant))
    }
    sha_file = sha_file_of(model_dir)
    inputs = dict(cfg.get("data.source.shard_sha256"))
    inputs[sha_file.name] = frozen.sha256_file(sha_file) if sha_file.is_file() else "absent"
    folder = runs.create_job_folder(server_root / "runs", ids["train"])
    handler = manifest.setup_job_logging(folder)
    manifest.write_manifest(
        folder,
        cfg,
        run_id=ids["train"],
        repo=REPO,
        run_seed=seed,
        inputs_sha256=inputs,
        determinism="S-run: not checked",
    )
    summary: dict[str, Any] = {"PLUMBING_NOT_A_RESULT": True, "arm": arm, "run_ids": ids}
    summary |= {"cases": cases_note, "steps": steps, "per_device_batch": batch, "device": device}

    class StepTimer(TrainerCallback):
        def __init__(self) -> None:
            self.times: list[float] = []

        def on_step_begin(self, *_args: Any, **_kw: Any) -> None:
            if cuda:
                torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_step_end(self, *_args: Any, **_kw: Any) -> None:
            if cuda:
                torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

    try:
        rows = make_rows(cases, arm)
        proc = load_processor(model_dir, cfg)
        model = load_model(model_dir, dtype, device)
        summary |= {"dtype": str(model.dtype), "attn": model.config._attn_implementation}
        say(f"[{arm}] {model_dir.name}: dtype {summary['dtype']}, attention {summary['attn']}")
        args = SFTConfig(
            output_dir=str(folder / "trainer"),
            max_steps=steps,
            per_device_train_batch_size=batch,
            gradient_accumulation_steps=1,
            learning_rate=LR,
            lr_scheduler_type="constant",
            warmup_steps=0,
            max_length=None,
            completion_only_loss=True,
            bf16=cuda,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            seed=seed,
            data_seed=seed,
            dataloader_num_workers=0,
            disable_tqdm=True,
        )
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        )
        timer = StepTimer()
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=RowDataset(rows),
            processing_class=proc,
            peft_config=lora,
            callbacks=[timer],
        )
        trainable = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
        summary["trainable_params"] = sum(p.numel() for _, p in trainable)
        summary["trainable_on_vision"] = sum("visual" in n for n, _ in trainable)
        say(
            f"[{arm}] trainable {summary['trainable_params']:,} (the 3B with LM-only LoRA expects "
            f"{EXPECTED_3B_TRAINABLE:,}); on the vision tower: {summary['trainable_on_vision']}"
        )
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        trainer.train()
        wall = time.perf_counter() - t0
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        after_warmup = timer.times[3:] or timer.times
        summary |= {
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_finite": all(math.isfinite(x) for x in losses),
            "sec_per_step_median_after_3": round(statistics.median(after_warmup), 3),
            "sec_per_step_wall_incl_data": round(wall / steps, 3),
        }
        if cuda:
            summary["train_peak_allocated_gib"] = _gib(torch.cuda.max_memory_allocated())
            summary["train_peak_reserved_gib"] = _gib(torch.cuda.max_memory_reserved())
        with (folder / "metrics.jsonl").open("x", encoding="utf-8") as fh:
            for i, (loss, sec) in enumerate(zip(losses, timer.times, strict=False), start=1):
                fh.write(json.dumps({"step": i, "loss": loss, "seconds": round(sec, 4)}) + "\n")
        gen_rows = rows[:n_gen]
        trainer.model.eval()
        before = generate(trainer.model, proc, gen_rows, device)
        adapter = folder / CHECKPOINT
        trainer.save_model(str(adapter))
        del trainer, model
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        fresh = PeftModel.from_pretrained(load_model(model_dir, dtype, device), adapter).eval()
        after = generate(fresh, proc, gen_rows, device)
        if cuda:
            summary["gen_peak_allocated_gib"] = _gib(torch.cuda.max_memory_allocated())
        same = sum(a["ids"] == b["ids"] for a, b in zip(after, before, strict=True))
        summary["reload_same_tokens"] = f"{same}/{len(after)}"
        summary["outputs_before_save"] = [b["output"] for b in before]
        summary["outputs_after_reload"] = [a["output"] for a in after]
        write_gen(cfg, server_root, ids, arm, seed, cases[:n_gen], after, inputs)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        text = "S-run: PLUMBING, NOT A RESULT\n" + "".join(
            f"{k}: {v}\n" for k, v in summary.items()
        )
        (folder / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        (folder / "s_run_summary.txt").write_text(text, encoding="utf-8")
        say(text)
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return summary


def write_gen(
    cfg: Any,
    server_root: Path,
    ids: Mapping[str, str],
    arm: str,
    seed: int,
    cases: Sequence[cohort.Case],
    outs: Sequence[Mapping[str, Any]],
    inputs: Mapping[str, str],
) -> None:
    """The generation pass's own folder (D-144), with parent_run + checkpoint."""
    folder = runs.create_job_folder(server_root / "runs", ids["gen"])
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=ids["gen"],
            repo=REPO,
            run_seed=seed,
            inputs_sha256=inputs,
            determinism="S-run: not checked",
            parent_run=ids["train"],
            checkpoint=CHECKPOINT,
        )
        with_image = arm == "A1"
        rows = [
            {
                "schema_version": schema.SCHEMA_VERSION,
                "run_id": ids["gen"],
                "parent_run": ids["train"],
                "checkpoint": CHECKPOINT,
                "arm": arm,
                "seed": seed,
                "case_id": str(c.uid),
                "split": "R",  # a placeholder in cohort mode; see the module docstring
                "input_condition": "real" if with_image else "no_image",
                "donor_pass": None,
                "donor_case_id": None,
                "frontal_image_id": c.frontal_bytes_sha256 if with_image else None,
                "flipped": False,
                "medoid_id": None,
                "output": o["output"],
                "n_new_tokens": len(o["ids"]),
                "hit_cap": o["hit_cap"],
                "starts_with_impression_prefix": o["output"]
                .lstrip()
                .lower()
                .startswith("impression:"),
                "decoding": dict(DECODING),
                "seconds": o["seconds"],
            }
            for c, o in zip(cases, outs, strict=True)
        ]
        schema.write_generations(folder / "generations.jsonl", rows)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smoke_e2e.py", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch", type=int, default=4, help="per-device batch (the memory probe)")
    p.add_argument("--n-train", type=int, default=16)
    p.add_argument("--n-gen", type=int, default=5)
    p.add_argument("--split-csv", type=Path, default=None, help="P0b's split.csv: R cases only")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=0 (or 1)")
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / f"{a.arm}.yaml",
        stage="pilot",
        pilot=True,
    )
    print(pilot_banner(cfg), flush=True)
    root = a.server_root or Path(cfg.get("paths.server_root"))
    model_dir = root / "models" / MODEL_NAME
    t0 = time.perf_counter()
    frozen.verify_model(model_dir, sha_file_of(model_dir))
    print(f"model hashes OK ({time.perf_counter() - t0:.0f} s)", flush=True)
    t0 = time.perf_counter()
    cases = load_cases(
        root / cfg.get("data.source.local_dir"),
        cfg.get("data.source.shard_sha256"),
        a.n_train,
        a.split_csv,
    )
    note = (
        f"R slice of {a.split_csv}"
        if a.split_csv
        else "first cohort cases by uid; no split yet, so split 'R' is a placeholder"
    )
    print(f"{len(cases)} cases ({note}) in {time.perf_counter() - t0:.0f} s", flush=True)
    s = run_arm(
        cfg,
        root,
        a.arm,
        model_dir,
        cases,
        steps=a.steps,
        batch=a.batch,
        n_gen=a.n_gen,
        cases_note=note,
        device="cuda",
        dtype=torch.bfloat16,
    )
    ok = s["dtype"] == "torch.bfloat16" and s["attn"] == "sdpa" and s["loss_finite"]
    return 0 if ok and s["trainable_on_vision"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
