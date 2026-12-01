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
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, schema
from vlsft import model as M
from vlsft import noimg_template as NT
from vlsft.config import override

REPO = Path(__file__).resolve().parents[2]
SPLIT_OF_SLICE = {"R": "R", "V": "V", "T10": "T", "T20": "T"}
log = logging.getLogger("generate")


RP_ALLOWED_OVERRIDES = (1.05,)  # D-086: the pre-registered V comparison; 1.0 stays primary


def decoding(cfg: Any, repetition_penalty: float | None = None) -> dict[str, Any]:
    """Every decoding setting passed explicitly; the shipped generation_config samples (D-086).
    ``repetition_penalty`` overrides the config only for D-086's 1.05 comparison pass."""
    if cfg.get("generation.batch_size") != 1:
        raise SystemExit("generation.batch_size must be 1 (D-072)")
    rp = cfg.get("generation.repetition_penalty")
    if repetition_penalty is not None:
        if repetition_penalty not in RP_ALLOWED_OVERRIDES:
            raise SystemExit(f"--repetition-penalty {repetition_penalty}: only 1.05 (D-086)")
        rp = repetition_penalty
    return {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": cfg.get("generation.max_new_tokens"),
        "repetition_penalty": rp,
        "temperature": None,
        "use_cache": True,
    }


def rp_variant(repetition_penalty: float | None) -> str:
    """The run-ID variant suffix of a 1.05 pass (``-rp105``); empty for the primary 1.0."""
    if repetition_penalty is None:
        return ""
    return "-rp" + f"{repetition_penalty:g}".replace(".", "")


def repeat_variant(repeat: int | None) -> str:
    """An intentional repeat pass's run-ID suffix ``-r<N>`` (code/CLAUDE.md "Names"; D-073's
    identical-settings rerun). ``None`` for the first pass; a repeat number is >= 2."""
    if repeat is None:
        return ""
    if repeat < 2:
        raise SystemExit(
            f"--repeat {repeat}: a repeat number is 2 or more (the first pass has none)"
        )
    return f"-r{repeat}"


def effective_generation_config(model: Any, dec: Mapping[str, Any]) -> dict[str, Any]:
    """D-086: the config ``generate`` actually runs with (the shipped one merged with our
    keywords, transformers 4.57.6), checked against the keywords for the settings that count."""
    gc, _ = model._prepare_generation_config(None, **dict(dec))
    eff = gc.to_dict()
    for k in ("do_sample", "num_beams", "max_new_tokens", "repetition_penalty"):
        if eff.get(k) != dec[k]:
            raise SystemExit(f"effective generation config {k}={eff.get(k)!r}, passed {dec[k]!r}")
    return eff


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


class InputCheckError(RuntimeError):
    """A generation input breaks D-209's always-on check: a bug (D-052), never a result."""


def check_input_ids(
    ids: Sequence[int],
    *,
    n_images: int,
    has_pixels: bool,
    grid: Sequence[Sequence[int]] | None,
    image_pad_id: int,
    merge_size: int,
    noimg_ids: Sequence[int] | None,
    case_id: Any,
) -> int:
    """D-209 for one generation input; returns its image-token count.

    With an image: pixel values present, one ``image_grid_thw`` row per image, and exactly
    sum(t*h*w) / merge_size**2 image tokens in ``input_ids`` (> 0); the same case's input with the
    image withheld (``noimg_ids``) has no image token and differs. Without an image: no pixels,
    no grid, no image token."""
    pads = sum(1 for t in ids if t == image_pad_id)
    if not n_images:
        if has_pixels or grid is not None or pads:
            raise InputCheckError(
                f"case {case_id}: a no-image input carries image content "
                f"(pixels {has_pixels}, grid {grid}, {pads} image tokens)"
            )
        return 0
    if not has_pixels or grid is None:
        raise InputCheckError(f"case {case_id}: an image input without pixel values or grid")
    if len(grid) != n_images:
        raise InputCheckError(f"case {case_id}: {len(grid)} grid rows for {n_images} image(s)")
    want = sum(int(t) * int(h) * int(w) for t, h, w in grid) // (merge_size * merge_size)
    if pads == 0 or pads != want:
        raise InputCheckError(
            f"case {case_id}: {pads} image tokens in input_ids; the grid {grid} needs {want}"
        )
    if noimg_ids is None:
        raise InputCheckError(f"case {case_id}: no image-withheld input to compare against")
    if image_pad_id in noimg_ids:
        raise InputCheckError(f"case {case_id}: the image-withheld input has image tokens")
    if list(noimg_ids) == list(ids):
        raise InputCheckError(f"case {case_id}: the image and image-withheld inputs are equal")
    return pads


def input_checker(proc: Any) -> Callable[[Mapping[str, Any], Any], int]:
    """D-209: the always-on check ``generate`` runs on every input before the model."""
    pad_id = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    merge = int(proc.image_processor.merge_size)

    def check(row: Mapping[str, Any], enc: Any) -> int:
        n_images = len(row["images"])
        pv = enc.get("pixel_values")
        g = enc.get("image_grid_thw")
        noimg = None
        if n_images:  # same prompt text in every condition (prompts.user_text), image removed
            noimg = encode(proc, {**row, "images": []})["input_ids"][0].tolist()
        return check_input_ids(
            enc["input_ids"][0].tolist(),
            n_images=n_images,
            has_pixels=pv is not None and int(pv.numel()) > 0,
            grid=None if g is None else g.tolist(),
            image_pad_id=pad_id,
            merge_size=merge,
            noimg_ids=noimg,
            case_id=row["case_id"],
        )

    return check


class MedoidMismatch(RuntimeError):
    """The medoid input differs from ``medoid-v1/medoid.json`` (D-185)."""


def check_medoid_input(
    row: Mapping[str, Any], grid: Sequence[Sequence[int]] | None, medoid: Mapping[str, Any]
) -> None:
    """D-185: every medoid row carries the medoid's id and exactly ``medoid.json``'s grid."""
    if row["input_condition"] != "medoid" or row["medoid_id"] != int(medoid["medoid_uid"]):
        raise MedoidMismatch(
            f"case {row['case_id']}: condition {row['input_condition']!r}, medoid_id "
            f"{row['medoid_id']!r}; medoid.json has uid {medoid['medoid_uid']}"
        )
    want = [[int(x) for x in medoid["grid"]]]
    got = None if grid is None else [[int(x) for x in g] for g in grid]
    if got != want:
        raise MedoidMismatch(
            f"case {row['case_id']}: the processor's image_grid_thw {got} != medoid.json's {want}"
        )


def load_medoid(cfg: Any, server_root: Path, cases: Iterable[Any]) -> tuple[Any, dict[str, Any]]:
    """The frozen ``medoid-v1`` record and the medoid's case (its bytes hash-checked; D-185)."""
    from vlsft import frozen
    from vlsft.data import cohort

    pin = cfg.get("frozen.medoid")
    folder = frozen.load_frozen(
        server_root / "data" / "processed", pin["name"], pin["version"], pin["sha256"]
    )
    rec = json.loads((folder / "medoid.json").read_text("utf-8"))
    uid = int(rec["medoid_uid"])
    hit = [c for c in cases if c.uid == uid]
    if len(hit) != 1:
        raise MedoidMismatch(f"medoid uid {uid}: {len(hit)} matching cases loaded")
    case = hit[0]
    if case.frontal_bytes_sha256 != rec["frontal_bytes_sha256"]:
        raise MedoidMismatch(f"medoid uid {uid}: frontal bytes differ from medoid.json")
    if cohort.bytes_sha256(case.frontal) != rec["frontal_bytes_sha256"]:
        raise MedoidMismatch(f"medoid uid {uid}: frontal bytes hash differs from medoid.json")
    return case, rec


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
    """Greedy, one case at a time. Every input passes D-209's check (always on), then
    ``check(row, enc)`` if given, before the model sees it."""
    import torch

    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    d209 = input_checker(proc)
    out = []
    for r in rows:
        enc = encode(proc, r)
        n_image_tokens = d209(r, enc)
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
                "image_tokens": n_image_tokens,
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
    medoid: Any | None = None,
) -> list[dict[str, Any]]:
    if (condition == "medoid") != (medoid is not None):
        raise MedoidMismatch("the medoid case is given exactly for the medoid condition")

    def image_id(c: Any) -> str | None:
        if medoid is not None:
            return str(medoid.frontal_bytes_sha256)
        return c.frontal_bytes_sha256 if condition == "real" else None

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
            "frontal_image_id": image_id(c),
            "flipped": False,
            "medoid_id": None if medoid is None else str(medoid.uid),
            "output": o["output"],
            "n_new_tokens": len(o["ids"]),
            "hit_cap": o["hit_cap"],
            "starts_with_impression_prefix": o["output"].lstrip().lower().startswith("impression:"),
            "decoding": dict(dec),
            "seconds": o["seconds"],
        }
        for c, o in zip(cases, outs, strict=True)
    ]


_UNSET = object()


def _resolved_value(entry: Any) -> Any:
    if isinstance(entry, Mapping) and "value" in entry:
        return entry["value"]
    return entry


def _same_opt_float(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


def _valid_opt_mlr(value: Any, where: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise SystemExit(f"{where}: invalid merger.lr {value!r}")
    return float(value)


def resolve_train_run(
    cfg: Any, train_run: Path, meta: Mapping[str, Any]
) -> tuple[str, str | None, float | None]:
    """Propagate ``merger.lr`` from ``train_run``'s resolved config so D-055 never collides with
    headline A1 in ``cfg6`` or run ID (D-281, analysis plan §14b).

    Returns ``(mlr_variant_suffix, run_kind, actual_merger_lr)``.
    """
    from vlsft.train import lr_tag

    resolved = manifest.load_resolved(train_run)
    default_mlr = _valid_opt_mlr(
        cfg.get("merger.lr"),  # enforces D-262 finality and records key read
        "config merger.lr",
    )
    if "merger.lr" not in resolved:
        raise SystemExit(f"merger.lr missing from {train_run.name}/config.resolved.yaml")
    resolved_mlr = _valid_opt_mlr(
        _resolved_value(resolved["merger.lr"]), f"{train_run.name}/config.resolved.yaml"
    )
    if "merger_lr" in meta:
        meta_mlr = _valid_opt_mlr(meta["merger_lr"], f"{train_run.name}/train_meta.json")
        if not _same_opt_float(meta_mlr, resolved_mlr):
            raise SystemExit(
                f"merger.lr differs between {train_run.name}/train_meta.json "
                f"({meta['merger_lr']!r}) and config.resolved.yaml ({resolved_mlr!r})"
            )
    run_kind = meta.get("run_kind")
    if run_kind is not None and not isinstance(run_kind, str):
        raise SystemExit(f"{train_run.name}: invalid run_kind {run_kind!r}")
    mlr_suffix = ""
    if not _same_opt_float(resolved_mlr, default_mlr):
        if not cfg.get("merger.train"):
            raise SystemExit(
                f"{train_run.name}: cannot override merger.lr={resolved_mlr!r} "
                "when merger.train is false"
            )
        if resolved_mlr is None:
            raise SystemExit(f"{train_run.name}: invalid merger.lr None when merger.train is true")
        override(cfg, "merger.lr", resolved_mlr, f"{train_run.name} config.resolved.yaml")
        mlr_suffix = f"-m{lr_tag(resolved_mlr)}"
    elif resolved_mlr is not None:
        mlr_tok = f"m{lr_tag(resolved_mlr)}"
        if re.search(rf"(?:^|-){re.escape(mlr_tok)}(?:-|$)", str(meta.get("variant", ""))):
            mlr_suffix = f"-{mlr_tok}"
    return mlr_suffix, run_kind, resolved_mlr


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
    medoid: tuple[Any, Mapping[str, Any]] | None = None,
    repetition_penalty: float | None = None,
    run_kind: str | None = None,
    merger_lr: Any = _UNSET,
) -> tuple[Path, list[dict[str, Any]]]:
    """Write one generation pass to its own run folder (D-144). ``medoid`` = (the medoid's case,
    its ``medoid.json`` record) from ``load_medoid``, for the medoid condition only (D-185)."""
    if (condition == "medoid") != (medoid is not None):
        raise MedoidMismatch("a medoid pass needs load_medoid's (case, record), and only it")
    if merger_lr is not _UNSET:
        actual_mlr = merger_lr
    elif hasattr(cfg, "peek"):
        try:
            actual_mlr = cfg.peek("merger.lr")
        except KeyError:
            actual_mlr = None
    else:
        actual_mlr = None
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
        if medoid is not None:  # the frozen medoid-v1 pin (D-185) goes in the manifest
            inputs = {**inputs, "medoid/SHA256SUMS": cfg.get("frozen.medoid")["sha256"]}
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
            extra_meta={"run_kind": run_kind, "merger_lr": actual_mlr},
        )
        dec = decoding(cfg, repetition_penalty)
        if repetition_penalty is not None:
            log.info("D-086 comparison pass: repetition_penalty %s (1.0 stays primary)", dec)
        eff = effective_generation_config(model, dec)
        (folder / "effective_generation_config.json").write_text(
            json.dumps(eff, indent=2, sort_keys=True, default=str) + "\n", "utf-8"
        )
        amp = bool(cfg.get("generation.autocast_bf16"))
        check = None
        if noimg:  # C-1: every input checked before any generation, then again in the loop
            check = noimg_checker(proc, cases)
            for r in M.iter_rows(cases, arm, condition):
                check(r, encode(proc, r))
            log.info("no-image template check passed on %d inputs (%s)", len(cases), NT.GOLDEN_NAME)
        m_case = None
        if medoid is not None:  # D-185: every medoid input has medoid.json's id and grid
            m_case, m_rec = medoid

            def medoid_check(r: Mapping[str, Any], enc: Any) -> None:
                g = enc.get("image_grid_thw")
                check_medoid_input(r, None if g is None else g.tolist(), m_rec)

            check = medoid_check

            log.info("medoid pass: uid %s, grid %s (medoid-v1)", m_case.uid, m_rec["grid"])
        outs = generate(
            model,
            proc,
            M.iter_rows(cases, arm, condition, medoid=m_case),
            device,
            dec,
            amp=amp,
            check=check,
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
            medoid=m_case,
        )
        schema.write_generations(folder / "generations.jsonl", rows)
        summary = {
            "n": len(rows),
            "input_check_d209": f"passed on {len(outs)} inputs",
            "image_tokens": sorted({o["image_tokens"] for o in outs}),
            "cap_hits": sum(r["hit_cap"] for r in rows),
            "empty": sum(not r["output"].strip() for r in rows),
            "autocast_bf16": amp,
            "repetition_penalty": dec["repetition_penalty"],
            **(extra or {}),
            "run_kind": run_kind,
            "merger_lr": actual_mlr,
        }
        (folder / "gen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        import signal
        import threading

        # Mask termination signals during failed-STATUS write so a second signal cannot truncate
        # STATUS or leave the folder at running (p8-guards recheck3 M1 / m-a).
        saved_handlers: list[tuple[int, Any]] = []
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGHUP", "SIGTERM"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    saved_handlers.append((sig, signal.signal(sig, signal.SIG_IGN)))
        try:
            runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        finally:
            for sig, prev in saved_handlers:
                signal.signal(sig, prev)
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
    p.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="D-086's V comparison only: 1.05 (default: the config's 1.0)",
    )
    p.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="intentional repeat number (>= 2, e.g. D-073's rerun): run-ID variant gets -r<N>",
    )
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    variant_tail = rp_variant(a.repetition_penalty) + repeat_variant(a.repeat)  # refuses early
    import signal

    def on_signal(signum: int, _frame: object) -> None:  # a closed window: STATUS failed, not
        raise KeyboardInterrupt(f"signal {signum}")  # left at running (gen_job's except)

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)
    import torch

    from vlsft.train import job_config, require_one_gpu

    require_one_gpu()
    cfg, root, arm, seed, meta = job_config(a.train_run)
    mlr_tail, run_kind, merger_lr = resolve_train_run(cfg, a.train_run, meta)
    condition = a.condition or ("real" if M.arm_has_image(arm) else "no_image")
    model_dir = root / "models" / M.MODEL_NAME
    slices = [a.slice] + (["V"] if condition == "medoid" and a.slice != "V" else [])
    cases, inputs = M.load_cases(cfg, root, slices)
    todo = cases[a.slice][: a.n] if a.n else cases[a.slice]
    medoid = None
    if condition == "medoid":  # D-185: the medoid is a V frontal, whatever slice is generated
        medoid = load_medoid(cfg, root, [c for s in slices for c in cases[s]])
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
        variant=f"{schema.CONDITION_TO_VARIANT[condition]}-c{step}{mlr_tail}{variant_tail}",
        inputs=inputs,
        parent_run=a.train_run.name,
        checkpoint=a.checkpoint,
        extra=info,
        medoid=medoid,
        repetition_penalty=a.repetition_penalty,
        run_kind=run_kind,
        merger_lr=merger_lr,
    )
    print(f"gen job {folder}: {len(rows)} outputs; merger restore {info}", flush=True)
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
