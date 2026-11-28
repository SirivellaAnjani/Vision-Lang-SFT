"""M4: the generation job. Greedy, batch 1 (D-072), explicit decoding (D-086), no prefix strip
(D-116), M0's generations.jsonl schema. Track m3m4, 2026-11-23.

Rule 27: its own job; it loads a checkpoint by path. A1's merger is restored in fp32 and checked
bit for bit against the checkpoint (``vlsft.model.load_trained``).

Server:
``python -m vlsft.generate --train-run /data/DLproject/runs/<ID> --checkpoint checkpoint-600``
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, schema
from vlsft import model as M
from vlsft import noimg_template as NT

REPO = Path(__file__).resolve().parents[2]
SPLIT_OF_SLICE = {"R": "R", "V": "V", "T10": "T", "T20": "T"}
log = logging.getLogger("generate")


def decoding(cfg: Any) -> dict[str, Any]:
    """Every decoding setting passed explicitly; the shipped generation_config samples (D-086)."""
    if cfg.get("generation.batch_size") != 1:
        raise SystemExit("generation.batch_size must be 1 (D-072)")
    return {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": cfg.get("generation.max_new_tokens"),
        "repetition_penalty": cfg.get("generation.repetition_penalty"),
        "temperature": None,
        "use_cache": True,
    }


def amp_context(device: str, enabled: bool) -> Any:
    import torch

    if enabled and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def render(proc: Any, row: Mapping[str, Any]) -> str:
    """The prompt exactly as TRL's collator renders it, plus the generation prompt."""
    from trl.data_utils import prepare_multimodal_messages

    msgs = prepare_multimodal_messages(copy.deepcopy(row["prompt"]), images=list(row["images"]))
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode(proc: Any, row: Mapping[str, Any]) -> Any:
    """The model input of one generation row (CPU tensors)."""
    return proc(
        text=[render(proc, row)],
        images=list(row["images"]) or None,
        return_tensors="pt",
        add_special_tokens=False,
    )


def noimg_checker(proc: Any, cases: Sequence[Any]) -> Callable[[Mapping[str, Any], Any], None]:
    """C-1 (D-240 item 3): a no-image generation input must equal the frozen template with the
    case's findings, carry no pixels, and equal Bt's input for the same case."""
    tmpl = NT.load()
    by_uid = {c.uid: c for c in cases}

    def check(row: Mapping[str, Any], enc: Any) -> None:
        c = by_uid[int(row["case_id"])]
        if row["images"] or any(enc.get(k) is not None for k in ("pixel_values", "image_grid_thw")):
            raise NT.TemplateMismatch(f"case {c.uid}: a no-image input carries an image")
        bt = encode(proc, M.make_rows([c], "Bt")[0])["input_ids"][0].tolist()
        NT.check_ids(
            enc["input_ids"][0].tolist(),
            findings=c.findings,
            tok=proc.tokenizer,
            tmpl=tmpl,
            bt_ids=bt,
            case_id=c.uid,
        )

    return check


def generate(
    model: Any,
    proc: Any,
    rows: Iterable[Mapping[str, Any]],
    device: str,
    dec: Mapping[str, Any],
    *,
    amp: bool = False,
    check: Callable[[Mapping[str, Any], Any], None] | None = None,
) -> list[dict[str, Any]]:
    """Greedy, one case at a time. ``check(row, enc)`` runs on each input before the model."""
    import torch

    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    out = []
    for r in rows:
        enc = encode(proc, r)
        if check is not None:
            check(r, enc)
        enc = enc.to(device)
        t0 = time.perf_counter()
        with torch.no_grad(), amp_context(device, amp):
            ids = model.generate(**enc, **dec)
        new = ids[0, enc["input_ids"].shape[1] :].tolist()
        out.append(
            {
                "ids": new,
                "output": proc.tokenizer.decode(new, skip_special_tokens=True),
                "hit_cap": len(new) >= dec["max_new_tokens"] and (not new or new[-1] not in eos),
                "seconds": round(time.perf_counter() - t0, 3),
            }
        )
    return out


def generation_rows(
    *,
    run_id: str,
    parent_run: str | None,
    checkpoint: str | None,
    arm: str,
    seed: int,
    split: str,
    condition: str,
    cases: Sequence[Any],
    outs: Sequence[Mapping[str, Any]],
    dec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    with_image = condition == "real"
    return [
        {
            "schema_version": schema.SCHEMA_VERSION,
            "run_id": run_id,
            "parent_run": parent_run,
            "checkpoint": checkpoint,
            "arm": arm,
            "seed": seed,
            "case_id": str(c.uid),
            "split": split,
            "input_condition": condition,
            "donor_pass": None,
            "donor_case_id": None,
            "frontal_image_id": c.frontal_bytes_sha256 if with_image else None,
            "flipped": False,
            "medoid_id": None,
            "output": o["output"],
            "n_new_tokens": len(o["ids"]),
            "hit_cap": o["hit_cap"],
            "starts_with_impression_prefix": o["output"].lstrip().lower().startswith("impression:"),
            "decoding": dict(dec),
            "seconds": o["seconds"],
        }
        for c, o in zip(cases, outs, strict=True)
    ]


def gen_job(
    cfg: Any,
    server_root: Path,
    *,
    arm: str,
    seed: int,
    phase: str,
    model: Any,
    proc: Any,
    cases: Sequence[Any],
    slice_: str,
    condition: str,
    variant: str,
    inputs: Mapping[str, str],
    parent_run: str | None,
    checkpoint: str | None,
    device: str = "cuda",
    extra: Mapping[str, Any] | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Write one generation pass to its own run folder (D-144)."""
    run_id = runs.build_run_id(
        phase=phase, stage="gen", arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
    )
    folder = runs.create_job_folder(server_root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    rows: list[dict[str, Any]] = []
    noimg = condition == "no_image"
    try:
        if noimg:  # inside try: a bad golden file still ends in STATUS failed
            inputs = {**inputs, **NT.golden_input_hash()}
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=seed,
            inputs_sha256=inputs,
            determinism="greedy, batch 1 (D-072)",
            parent_run=parent_run,
            checkpoint=checkpoint,
        )
        dec = decoding(cfg)
        amp = bool(cfg.get("generation.autocast_bf16"))
        check = None
        if noimg:  # C-1: every input checked before any generation, then again in the loop
            check = noimg_checker(proc, cases)
            for r in M.iter_rows(cases, arm, condition):
                check(r, encode(proc, r))
            log.info("no-image template check passed on %d inputs (%s)", len(cases), NT.GOLDEN_NAME)
        outs = generate(
            model, proc, M.iter_rows(cases, arm, condition), device, dec, amp=amp, check=check
        )
        rows = generation_rows(
            run_id=run_id,
            parent_run=parent_run,
            checkpoint=checkpoint,
            arm=arm,
            seed=seed,
            split=SPLIT_OF_SLICE[slice_],
            condition=condition,
            cases=cases,
            outs=outs,
            dec=dec,
        )
        schema.write_generations(folder / "generations.jsonl", rows)
        summary = {
            "n": len(rows),
            "cap_hits": sum(r["hit_cap"] for r in rows),
            "empty": sum(not r["output"].strip() for r in rows),
            "autocast_bf16": amp,
            **(extra or {}),
        }
        (folder / "gen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.generate", description=__doc__.splitlines()[0]
    )
    p.add_argument("--train-run", type=Path, required=True, help="runs/<train run ID> folder")
    p.add_argument("--checkpoint", required=True, help="e.g. checkpoint-600")
    p.add_argument("--slice", default="V", choices=sorted(SPLIT_OF_SLICE))
    p.add_argument("--condition", default=None, help="default: real (A1), no_image (Bt)")
    p.add_argument("--n", type=int, default=None, help="first N cases by uid (default: all)")
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    import torch

    from vlsft.train import job_config, require_one_gpu

    require_one_gpu()
    cfg, root, arm, seed, meta = job_config(a.train_run)
    condition = a.condition or ("real" if M.arm_has_image(arm) else "no_image")
    model_dir = root / "models" / M.MODEL_NAME
    cases, inputs = M.load_cases(cfg, root, [a.slice])
    todo = cases[a.slice][: a.n] if a.n else cases[a.slice]
    ckpt = a.train_run / "checkpoints" / a.checkpoint
    model, info = M.load_trained(model_dir, ckpt, cfg, torch.bfloat16, "cuda")
    proc = M.load_processor(model_dir, cfg)
    step = a.checkpoint.split("-")[-1]
    folder, rows = gen_job(
        cfg,
        root,
        arm=arm,
        seed=seed,
        phase=meta["phase"],
        model=model,
        proc=proc,
        cases=todo,
        slice_=a.slice,
        condition=condition,
        variant=f"{schema.CONDITION_TO_VARIANT[condition]}-c{step}",
        inputs=inputs,
        parent_run=a.train_run.name,
        checkpoint=a.checkpoint,
        extra=info,
    )
    print(f"gen job {folder}: {len(rows)} outputs; merger restore {info}", flush=True)
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
