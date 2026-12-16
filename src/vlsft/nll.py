"""F5: per-case summed NLL and target-token count, teacher-forced (guide §4 item 1; M2 spec §2.6).

The one val-loss quantity for the LR choice and the checkpoint choice is
``sum NLL / sum target tokens`` over V, from this hook (guide §4 item 1, D-057, D-111). The
Trainer's ``eval_loss`` is a plain mean of per-batch token means (fact check, major), so it is only
logged and compared in P4. Each case is its own batch of one, rendered by TRL's own collator, so
the supervised tokens are exactly ``<impression><|im_end|>\\n`` (D-162).

As a job (rule 27): ``python -m vlsft.nll --train-run <runs/ID> --slice V`` scores the base model
(step 0: adapter off; A1's merger in fp32, D-093 P4b) and every ``checkpoint-*`` of a training run,
and writes ``nll.csv`` (step, case_id, nll_sum, n_tokens) in its own job folder.

``--condition no_image`` scores an A1 run with the X-ray withheld (D-056; D-220 item 4 (c)): the
same ``no_image`` rows as ``vlsft.generate --condition no_image`` and P8 (D-116 prompt, D-145
type (i)). Its run ID carries ``noimg`` and its manifest the condition; P7 ignores it (report-only).

``--condition opposite_label`` / ``same_label`` (D-255 item 2, plan §7.10) score an A1 run with
each test case's D-039 donor X-ray (``--donor-map``: the ``vlsft.donor_maps`` run folder), the
recipient's own prompt and target (``vlsft.donor_rows``); ``--slice T`` = T20 + T10 (D-196).
Every job also writes ``grid.csv``: each row's ``image_grid_thw`` and image-token count (D-255
item 3), read once at the first scored step.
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
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, schema
from vlsft import model as M
from vlsft import noimg_template as NT
from vlsft.data import cohort

REPO = Path(__file__).resolve().parents[2]
CONDITIONS = ("real", "no_image", "opposite_label", "same_label")  # D-056; donors: D-255
DONOR_CONDITIONS = ("opposite_label", "same_label")
SLICES = {"V": ("V",), "R": ("R",), "T10": ("T10",), "T20": ("T20",), "T": ("T20", "T10")}
GRID_HEADER = ("case_id", "t", "h", "w", "n_image_tokens")
GRID_HEADER_TWO_VIEW = (
    "case_id",
    "n_views",
    "t",
    "h",
    "w",
    "lat_t",
    "lat_h",
    "lat_w",
    "n_image_tokens",
)
log = logging.getLogger("nll")


class InputCheckError(RuntimeError):
    """A batch's image content doesn't match its row (image content without an image, or none)."""


def own_condition(arm: str) -> str:
    """The condition an arm trains and is selected on: A1 with its image, Bt without."""
    return "real" if M.arm_has_image(arm) else "no_image"


def resolve_condition(arm: str, condition: str | None) -> str:
    cond = condition or own_condition(arm)
    if cond not in CONDITIONS:
        raise SystemExit(f"--condition {cond!r}: F5 supports {CONDITIONS}")
    if cond in ("real", *DONOR_CONDITIONS) and not M.arm_has_image(arm):
        raise SystemExit(f"--condition {cond}: arm {arm} has no image input (D-054)")
    return cond


def variant_code(cond: str) -> str:
    """Run-ID code of a condition: noimg, mism-opp, mism-same (schema R9 + the donor pass)."""
    if cond in DONOR_CONDITIONS:
        tag = "opp" if cond == "opposite_label" else "same"
        return f"{schema.CONDITION_TO_VARIANT['donor']}-{tag}"
    return schema.CONDITION_TO_VARIANT[cond]


def grid_record(
    row: Any, batch: Mapping[str, Any], image_pad_id: int, *, two_view: bool = False
) -> list[Any]:
    """D-255 item 3: the batch's ``image_grid_thw`` and its image-token count.

    Under ``two_view=True`` (A27, D-252), records ``n_views``, frontal ``(t, h, w)``, and
    optional lateral ``(lat_t, lat_h, lat_w)`` alongside total ``n_image_tokens``.
    """
    g = batch.get("image_grid_thw")
    n_tok = int((batch["input_ids"] == image_pad_id).sum())
    if not two_view:
        if g is None:
            return [row["case_id"], "", "", "", n_tok]
        t, h, w = (int(x) for x in g.reshape(-1, 3)[0].tolist())
        return [row["case_id"], t, h, w, n_tok]
    if g is None:
        return [row["case_id"], 0, "", "", "", "", "", "", n_tok]
    grids = g.reshape(-1, 3).tolist()
    n_v = len(grids)
    ft, fh, fw = (int(x) for x in grids[0])
    if n_v >= 2:
        lt: Any = int(grids[1][0])
        lh: Any = int(grids[1][1])
        lw: Any = int(grids[1][2])
    else:
        lt = lh = lw = ""
    return [row["case_id"], n_v, ft, fh, fw, lt, lh, lw, n_tok]


def write_grid_csv(
    path: Path, rows: Iterable[Sequence[Any]], *, header: Sequence[str] = GRID_HEADER
) -> None:
    """Write ``grid.csv`` atomically once without overwriting an existing file (D-255 item 3)."""
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        with tmp.open("x", encoding="utf-8", newline="") as fh:
            gw = csv.writer(fh, lineterminator="\n")
            gw.writerow(header)
            gw.writerows(rows)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def check_image_content(batch: Mapping[str, Any], n_images: int, image_pad_id: int) -> None:
    """Every F5 batch: an image row carries pixels and image tokens, a no-image row neither."""
    g = batch.get("image_grid_thw")
    pixels = batch.get("pixel_values") is not None or g is not None
    pads = bool((batch["input_ids"] == image_pad_id).any())
    if n_images and not (pixels and pads):
        raise InputCheckError(f"image row without pixels/image tokens ({pixels=}, {pads=})")
    if n_images and g is not None and int(g.reshape(-1, 3).shape[0]) != n_images:
        raise InputCheckError(
            f"image_grid_thw has {int(g.reshape(-1, 3).shape[0])} rows for {n_images} image(s)"
        )
    if not n_images and (pixels or pads):
        raise InputCheckError(f"no-image row reached the model with ({pixels=}, {pads=})")


def autocast(device: str, enabled: bool) -> Any:
    import torch

    if device == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def per_case_nll(
    model: Any,
    proc: Any,
    rows: Iterable[Mapping[str, Any]],
    device: str,
    *,
    amp: bool = True,
    check: Callable[[Mapping[str, Any], Mapping[str, Any]], None] | None = None,
    grid: list[list[Any]] | None = None,
    two_view: bool = False,
) -> list[tuple[float, int]]:
    """(summed NLL in nats, target-token count) per row, in row order, model in eval mode.
    ``check(row, batch)`` runs on each collated batch before the model (C-1 for no-image)."""
    import torch
    import torch.nn.functional as F

    coll = M.collator(proc)
    pad_id = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    was_training = model.training
    model.eval()
    out = []
    try:
        for r in rows:
            batch = coll([M.RowDataset([r])[0]])
            check_image_content(batch, len(r["images"]), pad_id)
            if check is not None:
                check(r, batch)
            if grid is not None:
                grid.append(grid_record(r, batch, pad_id, two_view=two_view))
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


def noimg_checker(
    proc: Any, cases: Sequence[Any]
) -> Callable[[Mapping[str, Any], Mapping[str, Any]], None]:
    """C-1 (D-240 item 3) on an F5 batch of one: the prompt part (labels -100; no padding in a
    batch of one) must equal the frozen template with the case's findings, and the whole batch
    (ids and labels) must equal Bt's for the same case."""
    tmpl = NT.load()
    coll = M.collator(proc)
    by_uid = {c.uid: c for c in cases}

    def check(row: Mapping[str, Any], batch: Mapping[str, Any]) -> None:
        c = by_uid[int(row["case_id"])]
        if row["images"] or any(
            batch.get(k) is not None for k in ("pixel_values", "image_grid_thw")
        ):
            raise NT.TemplateMismatch(f"case {c.uid}: a no-image input carries an image")
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        n = sum(1 for x in labels if x == -100)
        if labels[:n] != [-100] * n:
            raise NT.TemplateMismatch(f"case {c.uid}: masked labels are not one leading block")
        bt = coll([M.RowDataset(M.make_rows([c], "Bt"))[0]])
        NT.check_ids(
            ids[:n],
            findings=c.findings,
            tok=proc.tokenizer,
            tmpl=tmpl,
            bt_ids=bt["input_ids"][0].tolist()[:n],
            case_id=c.uid,
        )
        if ids != bt["input_ids"][0].tolist() or labels != bt["labels"][0].tolist():
            raise NT.TemplateMismatch(f"case {c.uid}: the F5 batch differs from Bt's")

    return check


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


def nll_job(
    cfg: Any,
    root: Path,
    *,
    arm: str,
    seed: int,
    train_meta: Mapping[str, Any],
    train_run: Path,
    model_dir: Path,
    cases: Sequence[Any],
    slice_: str,
    inputs: Mapping[str, str],
    steps: Sequence[int] | None = None,
    step0: bool = True,
    device: str = "cuda",
    dtype: Any = None,
    condition: str | None = None,
    donor_of: Mapping[str, str] | None = None,
    donor_pool: Mapping[str, Any] | None = None,
    donor_map_sha: str | None = None,
    run_kind: str | None = None,
    merger_lr: float | None = None,
) -> Path:
    """One F5 job: per-case NLL at step 0 (base) and at each checkpoint, in its own folder.

    ``condition`` defaults to the arm's own (unchanged behaviour); ``no_image`` on A1 withholds
    the X-ray (D-056) and adds ``noimg`` to the run ID's variant."""
    import torch

    dtype = dtype or torch.bfloat16
    amp = True  # matches the Trainer's eval forward (bf16 autocast; generation_autocast_choice.md)
    cond = resolve_condition(arm, condition)
    views = (
        cfg.get("data.views")
        if hasattr(cfg, "entries") and "data.views" in cfg.entries
        else M.views_for(arm)
    )
    two_view = views == cohort.VIEWS_TWO_VIEW
    own = cond == own_condition(arm)
    base = slice_ if own else f"{slice_}-{variant_code(cond)}"
    donor = cond in DONOR_CONDITIONS
    if two_view and donor:
        raise SystemExit(f"--condition {cond} is out of scope for two-view A27 (D-252)")
    if donor and (donor_of is None or donor_pool is None or donor_map_sha is None):
        raise SystemExit(f"--condition {cond} needs --donor-map (D-039 map, D-255 item 2)")
    tag = train_meta.get("variant")
    run_id = runs.build_run_id(
        phase=train_meta["phase"],
        stage="nll",
        arm=arm,
        seed=seed,
        variant=f"{base}-{tag}" if tag else base,
        cfg6=cfg.cfg6(),
    )
    folder = runs.create_job_folder(root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    noimg = cond == "no_image"
    summary: dict[str, Any] = {
        "slice": slice_,
        "n_cases": len(cases),
        "autocast_bf16": amp,
        "condition": cond,
        "arm_own_condition": own,
        "views": views,
        **({"run_kind": run_kind} if run_kind is not None else {}),
        **({"merger_lr": merger_lr} if merger_lr is not None else {}),
    }
    try:
        if noimg:  # inside try: a bad golden file still ends in STATUS failed
            inputs = {**inputs, **NT.golden_input_hash()}
        if donor:
            inputs = {**inputs, f"donor_map_{cond}.csv": donor_map_sha}
            summary["donor_map_sha256"] = donor_map_sha
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=seed,
            inputs_sha256=inputs,
            determinism="set_seed only (D-071)",
            parent_run=train_run.name,
            checkpoint="all" if not steps else ",".join(map(str, steps)),
            extra_meta={
                "input_condition": cond,
                "arm_own_condition": own,
                "views": views,
                **({"run_kind": run_kind} if run_kind is not None else {}),
                **({"merger_lr": merger_lr} if merger_lr is not None else {}),
            },
        )
        proc = M.load_processor(model_dir, cfg)
        check = None
        if noimg:  # C-1: every input checked before any model loads, then again per checkpoint
            check = noimg_checker(proc, cases)
            coll = M.collator(proc)
            for r in M.iter_rows(cases, arm, cond, views=views):
                check(r, coll([M.RowDataset([r])[0]]))
            log.info("no-image template check passed on %d inputs (%s)", len(cases), NT.GOLDEN_NAME)
            summary["noimg_template"] = NT.GOLDEN_NAME
        ckpts = checkpoints(train_run)
        if steps:
            ckpts = [c for c in ckpts if int(c.name.split("-")[1]) in set(steps)]
        todo: list[tuple[int, Path | None]] = [(0, None)] if step0 else []
        todo += [(int(c.name.split("-")[1]), c) for c in ckpts]

        def rows() -> Any:
            if donor:
                from vlsft.donor_rows import iter_donor_rows

                return iter_donor_rows(cases, arm, donor_of, donor_pool)
            return M.iter_rows(cases, arm, cond, views=views)

        wrote_grid = False
        grid_header = GRID_HEADER_TWO_VIEW if two_view else GRID_HEADER
        with (folder / "nll.csv").open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
            for step, ckpt in todo:
                t0 = time.perf_counter()
                if ckpt is None:
                    model = M.load_model(model_dir, dtype, device)
                    if cfg.get("merger.train"):
                        M.cast_merger_fp32(model)  # the P4b reference for A1 (D-093)
                    model.eval()
                else:
                    model, _ = M.load_trained(model_dir, ckpt, cfg, dtype, device)
                grid: list[list[Any]] = []
                pairs = per_case_nll(
                    model,
                    proc,
                    rows(),
                    device,
                    amp=amp,
                    check=check,
                    grid=None if wrote_grid else grid,
                    two_view=two_view,
                )
                if not wrote_grid and grid:
                    write_grid_csv(folder / "grid.csv", grid, header=grid_header)
                    wrote_grid = True
                for c, (x, tok) in zip(cases, pairs, strict=True):
                    w.writerow([step, c.uid, repr(x), tok])
                fh.flush()
                summary[f"loss_step{step}"] = token_loss(pairs)
                label = slice_ if own else f"{slice_} {cond}"
                msg = f"step {step}: token-averaged {label} loss {token_loss(pairs):.6f}"
                log.info("%s (%.0f s)", msg, time.perf_counter() - t0)
                print(msg, flush=True)
                del model
                gc.collect()
                if device == "cuda":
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
    return folder


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.nll", description=__doc__.splitlines()[0])
    p.add_argument("--train-run", type=Path, required=True, help="runs/<train run ID> folder")
    p.add_argument("--slice", default="V", choices=tuple(SLICES), help="T = T20 + T10 (D-196)")
    p.add_argument("--steps", type=int, nargs="*", help="checkpoint steps (default: all + 0)")
    p.add_argument("--no-step0", action="store_true", help="skip the base-model reference")
    p.add_argument(
        "--condition",
        default=None,
        choices=CONDITIONS,
        help="default: the arm's own (A1 real, Bt no_image); no_image on A1 = D-056 pass; "
        "opposite_label / same_label = D-039 donor X-ray (D-255), with --donor-map",
    )
    p.add_argument(
        "--donor-map", type=Path, default=None, help="the vlsft.donor_maps run folder (runs/<ID>)"
    )
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    from vlsft.train import job_config, require_one_gpu

    require_one_gpu()
    cfg, root, arm, seed, train_meta = job_config(a.train_run)
    from vlsft.generate import resolve_train_run

    _, run_kind, merger_lr = resolve_train_run(cfg, a.train_run, train_meta)
    cond = resolve_condition(arm, a.condition)  # refuse before loading data
    if cfg.peek("data.views") == cohort.VIEWS_TWO_VIEW and cond in DONOR_CONDITIONS:
        raise SystemExit(f"--condition {cond}: donor conditions are out of scope for A27 (D-252)")
    slices = SLICES[a.slice]
    donor_of = pool = sha = None
    if a.condition in DONOR_CONDITIONS:
        if slices != ("T20", "T10"):
            raise SystemExit("donor conditions run on the test slice (--slice T, D-255)")
        if a.donor_map is None:
            raise SystemExit(f"--condition {a.condition} needs --donor-map")
        if (
            not (a.donor_map / runs.STATUS_FILE).is_file()
            or runs.read_status(a.donor_map) != runs.DONE
        ):
            raise SystemExit(f"--donor-map {a.donor_map}: not a finished vlsft.donor_maps run")
        import hashlib

        from vlsft.donor_maps import FILES, read_map

        path = a.donor_map / FILES[a.condition]
        donor_of = {r: row["donor_uid"] for r, row in read_map(path).items()}
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded, inputs = M.load_cases(cfg, root, list(slices))
    cases = sorted((c for s in slices for c in loaded[s]), key=lambda c: c.uid)
    if a.condition in DONOR_CONDITIONS:
        pool = {str(c.uid): c for c in cases}
    folder = nll_job(
        cfg,
        root,
        arm=arm,
        seed=seed,
        train_meta=train_meta,
        train_run=a.train_run,
        model_dir=root / "models" / M.MODEL_NAME,
        cases=cases,
        slice_=a.slice,
        inputs=inputs,
        steps=a.steps,
        step0=not a.no_step0,
        condition=a.condition,
        donor_of=donor_of,
        donor_pool=pool,
        donor_map_sha=sha,
        run_kind=run_kind,
        merger_lr=merger_lr,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    print(f"nll job {folder}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
