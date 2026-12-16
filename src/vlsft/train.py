"""M3: the training job (F3 LoRA + merger, F4 SFTTrainer config, F12 JSONL callback).

Track m3m4, 2026-11-23 (rule 26: minimal; rule 27: this job writes adapters and logs only; the
only evaluation inside it is the Trainer's validation loss).
Build note: ``research/m3_m4_build_note.md``.

What it guarantees (each could change a reported number):
- seeded LoRA init: ``set_seed(seed)`` right before ``SFTTrainer`` (D-087; TRL wraps PEFT first);
- impression-only loss via TRL's prompt-completion rows, ``max_length=None`` (D-042, D-162);
- A1: the merger trains in fp32 (base merger cast *before* PEFT copies it) in its own optimizer
  group at ``merger.lr``; Bt: no merger wrapper and no image in any batch (D-054, D-055);
- explicit weight decay per group (D-042), integer half-epoch ``save_steps`` with every checkpoint
  kept and ``max_steps % save_steps == 0`` (D-031), cosine + 25 warm-up updates (D-032, D-064);
- per-step target-token counts in train mode (D-044), our own ``metrics.jsonl`` and W&B (D-060).

Report-only (D-213): each optimizer group's pre-clip gradient norm (``grad_norm_lora``,
``grad_norm_merger`` in A1) beside the Trainer's global ``grad_norm`` on every logged step.

Server: ``python -m vlsft.train --arm Bt --seed 9000 --lr 1e-4`` (one visible GPU).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs
from vlsft import model as M
from vlsft.config import (
    PILOT_STAGES,
    Config,
    load_config,
    override,
    pilot_banner,
    requires_decided,
)

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
# Keys that decide how a checkpoint is rebuilt; a later job refuses if the repo config moved.
LOADING_KEYS = (
    "merger.train",
    "lora.target_regex",
    "lora.r",
    "lora.alpha",
    "lora.bias",
    "processor.min_pixels",
    "processor.max_pixels",
)
SCHEDULES = {"cosine": "cosine", "constant": "constant_with_warmup"}
# Every config key a training job reads (its keys_read.json on the A1/Bt pilot runs at 2e-4, plus
# seeds.main). A non-pilot job checks them up front (D-262), so a refusal comes in seconds.
TRAIN_KEYS = (
    "adapter.family",
    "data.source.local_dir",
    "data.source.shard_sha256",
    "data.views",
    "frozen.split",
    "lora.alpha",
    "lora.bias",
    "lora.dropout",
    "lora.r",
    "lora.target_regex",
    "lora.use_dora",
    "merger.lr",
    "merger.train",
    "optim.lr",
    "optim.max_grad_norm",
    "optim.name",
    "optim.weight_decay",
    "paths.server_root",
    "processor.max_pixels",
    "processor.min_pixels",
    "run.stage",
    "sched.type",
    "sched.warmup_steps",
    "seeds.main",
    "seeds.pilot",
    "tracking.naming",
    "tracking.report_to",
    "tracking.wandb_log_model",
    "tracking.wandb_mode",
    "tracking.wandb_project",
    "train.epochs",
    "train.eval_batch",
    "train.grad_accum",
    "train.gradient_checkpointing",
    "train.num_workers",
    "train.per_device_batch",
    "train.save_only_model",
)
# Phase -> config stage (runs.check_phase_matches_stage); x<tag> extra runs stay pilot-stage.
PHASE_STAGE = {"pilot": "pilot", "fixes": "fixes", "main": "main", "run2": "run2"}


def require_train_keys(cfg: Config, step: str) -> None:
    """Up-front D-262 check: every key a training job reads exists, and each research key among
    them is decided (plain coding keys have no status)."""
    for key in TRAIN_KEYS:
        cfg.peek(key)  # KeyError / MissingValueError now, not hours into training
    requires_decided(cfg, step, [k for k in TRAIN_KEYS if cfg.leaf(k) is not None])


def stage_for(phase: str) -> str:
    if phase.startswith("abl") or re.fullmatch(r"a\d+[a-z]?", phase):
        return "ablation"
    if phase.startswith("x"):
        return "pilot"
    if phase not in PHASE_STAGE:
        raise SystemExit(f"unknown phase {phase!r}")
    return PHASE_STAGE[phase]


log = logging.getLogger("train")


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


def require_one_gpu() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=0 (or 1)")


def load_cfg(arm: str, stage: str = "pilot", pilot: bool = True) -> Config:
    if arm == "A27":
        from vlsft.data import cohort

        if stage != "ablation" or pilot:
            raise SystemExit("arm A27 is ablation-only (D-052, D-252): use stage='ablation'")
        cfg = load_config(
            CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="ablation", pilot=False
        )
        override(cfg, "arm.label", "A27", "ablation A27 two-view arm (D-252)")
        override(
            cfg,
            "data.views",
            cohort.VIEWS_TWO_VIEW,
            "ablation A27 frontal+lateral where available (D-252)",
        )
        override(cfg, "passes.medoid", False, "ablation A27: real and no_image only (D-252)")
        return cfg
    return load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / f"{arm}.yaml", stage=stage, pilot=pilot
    )


def lr_tag(lr: float) -> str:
    """1e-4 -> 'lr1e-4'; 2.5e-5 -> 'lr2p5e-5' (run-ID variants allow [A-Za-z0-9-] only)."""
    mant, exp = f"{lr:.1e}".split("e")
    mant = mant.rstrip("0").rstrip(".").replace(".", "p")
    return f"lr{mant}e{int(exp)}"


def _value(entry: Any) -> Any:
    return entry["value"] if isinstance(entry, Mapping) and "value" in entry else entry


def job_config(train_folder: Path) -> tuple[Config, Path, str, int, dict[str, Any]]:
    """Config for a job that reads a training run (M4, F5): the repo config for that arm, refused
    if a key that rebuilds the model differs from what the run trained with."""
    meta = json.loads((train_folder / "train_meta.json").read_text(encoding="utf-8"))
    cfg = load_cfg(meta["arm"], meta["stage"], meta["pilot"])
    resolved = manifest.load_resolved(train_folder)
    for key in LOADING_KEYS:
        if _value(resolved[key]) != cfg.peek(key):
            raise SystemExit(f"{key} differs between the repo config and {train_folder.name}")
    if "data.views" in resolved:
        if _value(resolved["data.views"]) != cfg.peek("data.views"):
            raise SystemExit(f"data.views differs between the repo config and {train_folder.name}")
    elif meta["arm"] == "A27":
        raise SystemExit(
            f"data.views missing from A27 run {train_folder.name}/config.resolved.yaml"
        )
    return cfg, train_folder.parent.parent, meta["arm"], int(meta["seed"]), meta


def init_wandb(wandb_mod: Any, report: Any, **kw: Any) -> Any:
    """``wandb.init``, falling back to offline mode when the online start fails.

    2026-11-25, Bt P5 on the container: the online start timed out after 90 s ("communicating run
    to backend") while both W&B hosts answered ``curl`` in < 0.5 s; an offline run with ``dir`` on
    ``/data`` is known to work (``research/server_nfs_file_locks_playbook.md`` l.43). A run must
    never die on its dashboard: ``metrics.jsonl`` is our record (D-060). Offline files stay in the
    run folder and can be uploaded later with ``wandb sync``.
    """
    if os.environ.get("WANDB_MODE") == "offline":
        return wandb_mod.init(**kw)
    try:
        return wandb_mod.init(**kw)
    except Exception as e:  # any failure to start W&B online
        report(f"W&B online start failed ({type(e).__name__}: {e}); continuing with W&B offline")
        return wandb_mod.init(**kw, mode="offline")


def steps_plan(n_train: int, cfg: Any) -> dict[str, int]:
    """Integer half-epoch checkpoints over the whole schedule (guide §5.4; build note §2.3)."""
    batch = cfg.get("train.per_device_batch") * cfg.get("train.grad_accum")
    per_epoch = math.ceil(n_train / batch)
    if per_epoch % 2:
        raise SystemExit(
            f"{per_epoch} steps per epoch is odd: a half epoch is not a whole step; "
            "no rule is decided for this (build plan, 'Choices')"
        )
    save = per_epoch // 2
    max_steps = per_epoch * cfg.get("train.epochs")
    if max_steps % save:
        raise SystemExit(f"max_steps {max_steps} is not a multiple of save_steps {save}")
    return {"steps_per_epoch": per_epoch, "save_steps": save, "max_steps": max_steps}


def pre_clip_group_norms(
    post_sq: Mapping[str, float], grad_norm: float, max_norm: float | None
) -> dict[str, float]:
    """Each parameter group's pre-clip gradient norm (D-213), from post-clip squared norms.

    The Trainer clips once over all trainable parameters (one global norm) and only then calls
    ``on_pre_optimizer_step``, so a callback sees clipped gradients. torch's ``clip_grad_norm_``
    multiplies every gradient by the same ``c = min(1, max_norm / (total + 1e-6))``, where
    ``total`` is the pre-clip global norm the Trainer logs as ``grad_norm``. So each group's
    pre-clip norm is its post-clip norm divided by ``c``. Report-only: nothing trained reads it.
    """
    if max_norm is None or max_norm <= 0 or not math.isfinite(grad_norm):
        c = 1.0
    else:
        c = min(1.0, max_norm / (grad_norm + 1e-6))
    return {k: math.sqrt(max(v, 0.0)) / c for k, v in post_sq.items()}


def trainer_class() -> Any:
    import torch
    from transformers import TrainerCallback
    from trl import SFTTrainer

    class VLSFTTrainer(SFTTrainer):
        """Two optimizer groups [LoRA, merger], both LRs logged, target tokens counted, Bt guard."""

        def __init__(
            self, *args: Any, merger_lr: float | None, has_image: bool, image_pad_id: int, **kw: Any
        ) -> None:
            self.merger_lr = merger_lr
            self.has_image = has_image
            self.image_pad_id = image_pad_id
            self._last_lrs: list[float] | None = None
            self._target_tokens = 0
            super().__init__(*args, **kw)

        def create_optimizer(self) -> Any:
            if self.optimizer is not None:
                return self.optimizer
            lora, merger = [], []
            for n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                if ".merger.modules_to_save." in n:
                    merger.append(p)
                elif "lora_A" in n or "lora_B" in n:
                    lora.append(p)
                else:
                    raise M.ModelCheckError(f"trainable parameter in no optimizer group: {n}")
            if not lora or bool(merger) != (self.merger_lr is not None):
                raise M.ModelCheckError(
                    f"groups: {len(lora)} LoRA, {len(merger)} merger; merger.lr {self.merger_lr}"
                )
            dtypes = {p.dtype for p in lora + merger}
            if dtypes != {torch.float32}:
                raise M.ModelCheckError(f"every trained parameter must be fp32, got {dtypes}")
            opt_cls, opt_kw = self.get_optimizer_cls_and_kwargs(self.args, self.model)
            opt_kw = {k: v for k, v in opt_kw.items() if k != "lr"}
            wd = self.args.weight_decay
            groups = [{"params": lora, "lr": self.args.learning_rate, "weight_decay": wd}]
            if merger:
                groups.append({"params": merger, "lr": self.merger_lr, "weight_decay": wd})
            self.optimizer = opt_cls(groups, **opt_kw)
            for g, want in zip(self.optimizer.param_groups, groups, strict=True):
                if g["weight_decay"] != wd or g["lr"] != want["lr"]:
                    raise M.ModelCheckError(
                        f"optimizer group drifted: {g['lr']}, {g['weight_decay']}"
                    )
            return self.optimizer

        def _get_learning_rate(self) -> float:
            self._last_lrs = [float(x) for x in self.lr_scheduler.get_last_lr()]
            return self._last_lrs[0]

        def compute_loss(
            self,
            model: Any,
            inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if not self.has_image:  # D-054: no image reaches Bt
                if (
                    inputs.get("pixel_values") is not None
                    or inputs.get("image_grid_thw") is not None
                ):
                    raise M.ModelCheckError("an image reached the text-only arm (pixel_values)")
                if bool((inputs["input_ids"] == self.image_pad_id).any()):
                    raise M.ModelCheckError("an image pad token reached the text-only arm")
            if model.training:  # D-044; TRL gates its own counts the same way
                self._target_tokens += int((inputs["labels"] != -100).sum())
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
            if "learning_rate" in logs and self._last_lrs and len(self._last_lrs) > 1:
                logs["learning_rate_merger"] = self._last_lrs[1]
            if "loss" in logs:
                logs["target_tokens"] = self._target_tokens
                self._target_tokens = 0
            if "grad_norm" in logs:  # D-213: per-group pre-clip norms, same step as grad_norm
                for cb in self.callback_handler.callbacks:
                    sq = getattr(cb, "group_sq", None)
                    if sq:
                        pre = pre_clip_group_norms(
                            sq, float(logs["grad_norm"]), self.args.max_grad_norm
                        )
                        logs.update({f"grad_norm_{k}": v for k, v in pre.items()})
            super().log(logs, start_time)

    class JsonlCallback(TrainerCallback):
        """Our own record behind every number (D-060): one JSON line per log event."""

        def __init__(self, path: Path) -> None:
            self.path = path

        def on_log(
            self, _args: Any, state: Any, _control: Any, logs: Any = None, **_kw: Any
        ) -> None:
            rec = {"step": state.global_step, "epoch": state.epoch, **(logs or {})}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    class StepCallback(TrainerCallback):
        """Seconds per step, and the first step's gradient check (guide P6)."""

        def __init__(self, cuda: bool) -> None:
            self.cuda = cuda
            self.times: list[float] = []
            self.grads: dict[str, Any] = {}
            self.group_sq: dict[str, float] = {}

        def on_step_begin(self, *_a: Any, **_kw: Any) -> None:
            if self.cuda:
                torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_step_end(self, *_a: Any, **_kw: Any) -> None:
            if self.cuda:
                torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

        def on_pre_optimizer_step(self, _args: Any, _state: Any, _control: Any, **kw: Any) -> None:
            model = kw["model"]
            # D-213: squared post-clip gradient norm per optimizer group, every step (report-only;
            # reads gradients, changes nothing). The trainer's log() turns them into pre-clip norms.
            sq: dict[str, Any] = {}
            for n, p in model.named_parameters():
                if p.grad is None or not p.requires_grad:
                    continue
                if ".merger.modules_to_save." in n:
                    g = "merger"
                elif "lora_" in n:
                    g = "lora"
                else:
                    continue
                sq[g] = sq.get(g, 0.0) + p.grad.detach().float().pow(2).sum()
            self.group_sq = {k: float(v) for k, v in sq.items()}
            if self.grads:
                return
            lora = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
            merger = [p for n, p in model.named_parameters() if ".merger.modules_to_save." in n]
            vision = [
                p
                for n, p in model.named_parameters()
                if ".visual." in n and ".merger.modules_to_save." not in n
            ]
            # At step 1 lora_A's gradient is exactly 0 (B starts at 0), so count "has a grad"
            # and, separately, "non-zero" (lora_B).
            self.grads = {
                "lora_grad_not_none": sum(p.grad is not None for p in lora),
                "lora_grad_nonzero": sum(
                    p.grad is not None and bool(p.grad.abs().sum() > 0) for p in lora
                ),
                "lora_total": len(lora),
                "merger_with_grad": sum(p.grad is not None for p in merger),
                "merger_total": len(merger),
                "vision_with_grad": sum(p.grad is not None for p in vision),
            }

    return VLSFTTrainer, JsonlCallback, StepCallback


def sft_args(
    cfg: Any,
    folder: Path,
    *,
    run_id: str,
    seed: int,
    plan: Mapping[str, int],
    has_eval: bool,
    report_to: Sequence[str],
    cuda: bool,
) -> Any:
    from trl import SFTConfig

    warmup = int(cfg.get("sched.warmup_steps"))
    sched = SCHEDULES[cfg.get("sched.type")]
    if sched == "constant_with_warmup" and warmup == 0:
        sched = "constant"
    return SFTConfig(
        output_dir=str(folder / "checkpoints"),
        max_steps=plan["max_steps"],
        per_device_train_batch_size=cfg.get("train.per_device_batch"),
        gradient_accumulation_steps=cfg.get("train.grad_accum"),
        per_device_eval_batch_size=cfg.get("train.eval_batch"),
        learning_rate=cfg.get("optim.lr"),
        optim=cfg.get("optim.name"),
        weight_decay=cfg.get("optim.weight_decay"),
        max_grad_norm=cfg.get("optim.max_grad_norm"),
        lr_scheduler_type=sched,
        warmup_steps=warmup,
        warmup_ratio=0.0,
        max_length=None,
        completion_only_loss=True,
        neftune_noise_alpha=None,  # D-042 D4
        label_smoothing_factor=0.0,  # D-042 D4
        bf16=cuda,
        gradient_checkpointing=cfg.get("train.gradient_checkpointing"),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_first_step=True,
        # D-067's NaN/inf veto reads the logged loss; the default (True) logs an average of earlier
        # losses instead of a NaN step (transformers 4.57.6 trainer.py l.2677). Logging only.
        logging_nan_inf_filter=False,
        save_strategy="steps",
        save_steps=plan["save_steps"],
        save_total_limit=None,  # D-031: keep every checkpoint
        save_only_model=cfg.get("train.save_only_model"),
        eval_strategy="steps" if has_eval else "no",
        eval_steps=plan["save_steps"] if has_eval else None,
        eval_on_start=has_eval,
        prediction_loss_only=True,
        load_best_model_at_end=False,
        report_to=list(report_to) or "none",
        run_name=run_id,
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=cfg.get("train.num_workers"),
        disable_tqdm=True,
    )


def train_job(
    cfg: Any,
    server_root: Path,
    arm: str,
    seed: int,
    *,
    phase: str,
    stage: str,
    variant: str,
    model_dir: Path,
    train_cases: Sequence[Any],
    eval_cases: Sequence[Any] | None,
    inputs: Mapping[str, str],
    plan: Mapping[str, int] | None = None,
    report_to: Sequence[str] = ("wandb",),
    device: str = "cuda",
    dtype: Any = None,
    determinism: str = "set_seed only (D-071)",
    keep_trainer: bool = False,
    run_kind: str | None = None,
    trainer_mixin: type | None = None,
    extra_callbacks: Sequence[Any] = (),
) -> tuple[Path, dict[str, Any], Any]:
    """One training job in its own run folder. Returns (folder, summary, trainer or None).

    ``trainer_mixin`` and ``extra_callbacks`` are off by default (every main, pilot and P-check
    run); an ablation's own training rule plugs in through them (A26: ``vlsft.aft``)."""
    import torch
    import transformers

    cuda = device == "cuda"
    dtype = dtype or torch.bfloat16
    runs.check_phase_matches_stage(phase, cfg.get("run.stage"))
    run_id = runs.build_run_id(
        phase=phase, stage=stage, arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
    )
    folder = runs.create_job_folder(server_root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    manifest.write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=REPO,
        run_seed=seed,
        inputs_sha256=inputs,
        determinism=determinism,
    )
    plan = dict(plan or steps_plan(len(train_cases), cfg))
    views = cfg.get("data.views") if "data.views" in cfg.entries else M.views_for(arm)
    meta = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "phase": phase,
        "variant": variant,
        "stage": cfg.get("run.stage"),
        "pilot": cfg.pilot,
        "views": views,
        "lr": cfg.get("optim.lr"),
        "merger_lr": cfg.get("merger.lr"),
        "sched": cfg.get("sched.type"),
        "n_train": len(train_cases),
        "n_train_two_view": sum(bool(getattr(c, "has_lateral", False)) for c in train_cases),
        "n_eval": len(eval_cases or []),
        "n_eval_two_view": sum(bool(getattr(c, "has_lateral", False)) for c in (eval_cases or [])),
        "train_case_ids": [c.uid for c in train_cases],
        **plan,
    }
    if run_kind:
        meta["run_kind"] = run_kind  # e.g. D-055's "pre-registered sensitivity"
    (folder / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {"run_id": run_id, "arm": arm, **plan}
    trainer = None
    wandb_run = None
    try:
        if cfg.pilot:
            print(pilot_banner(cfg), flush=True)
        else:
            say(
                f"{cfg.get('run.stage').upper()}-STAGE run (not pilot): every key it reads is "
                f"decided; {len(cfg.placeholders())} unread non-final key(s) listed in "
                "placeholders.md (D-262)"
            )
        has_image = M.arm_has_image(arm)
        train_ds = M.CaseDataset(train_cases, arm, views=views)  # rows built per fetch (memory)
        eval_ds = M.CaseDataset(eval_cases, arm, views=views) if eval_cases else None
        proc = M.load_processor(model_dir, cfg)
        model = M.load_model(model_dir, dtype, device)
        if cfg.get("merger.train"):
            M.cast_merger_fp32(model)  # Fix 1: PEFT's copy is then fp32 (D-055)
        expected = M.expected_trainable(model, cfg)
        report_to = list(report_to)
        if "wandb" in report_to:
            import wandb

            os.environ["WANDB_LOG_MODEL"] = str(cfg.get("tracking.wandb_log_model"))
            # D-189: offline on the container by default; an explicit WANDB_MODE still wins.
            os.environ.setdefault("WANDB_MODE", str(cfg.get("tracking.wandb_mode")))
            say(f"W&B mode: {os.environ['WANDB_MODE']} (live view: wandb leet {folder}/wandb)")
            names = cfg.get("tracking.naming")
            wandb_run = init_wandb(
                wandb,
                say,
                project=cfg.get("tracking.wandb_project"),
                dir=str(folder),
                name=run_id if names["run_name"] == "run_id" else None,
                group=phase,
                job_type=stage,
                tags=[arm],
                config={"run_id": run_id, "cfg_sha256": cfg.cfg_hash(), **meta},
            )
        args = sft_args(
            cfg,
            folder,
            run_id=run_id,
            seed=seed,
            plan=plan,
            has_eval=eval_ds is not None,
            report_to=report_to,
            cuda=cuda,
        )
        Trainer, Jsonl, Steps = trainer_class()
        if trainer_mixin is not None:
            Trainer = type(f"{trainer_mixin.__name__}Trainer", (trainer_mixin, Trainer), {})
        steps_cb = Steps(cuda)
        transformers.set_seed(seed)  # D-087: seeds the LoRA init, which TRL runs before Trainer
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=proc,
            peft_config=M.lora_config(cfg),
            callbacks=[Jsonl(folder / "metrics.jsonl"), steps_cb, *extra_callbacks],
            merger_lr=cfg.get("merger.lr") if cfg.get("merger.train") else None,
            has_image=has_image,
            image_pad_id=proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD),
        )
        rep = M.startup_asserts(trainer.model, cfg, expected)
        summary |= {
            "trainable": rep.trainable_count,
            "expected_trainable": rep.expected_count,
            "n_merger_wrappers": rep.n_wrappers,
            "merger_dtype": rep.merger_dtype,
        }
        if model_dir.name == M.MODEL_NAME and rep.trainable_count != M.EXPECTED_3B[arm]:
            raise M.ModelCheckError(
                f"3B trainable {rep.trainable_count:,} != {M.EXPECTED_3B[arm]:,}"
            )
        say(f"[{arm}] trainable {rep.trainable_count:,} (formula {expected:,}); {plan}")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        trainer.train()
        wall = time.perf_counter() - t0
        hist = trainer.state.log_history
        train_logs = [h for h in hist if "loss" in h]
        losses = [h["loss"] for h in train_logs]
        grad_norms = sorted(h["grad_norm"] for h in train_logs if "grad_norm" in h)
        per_epoch = plan["steps_per_epoch"]
        first_epoch = [h for h in train_logs if h["step"] <= per_epoch]
        after = steps_cb.times[3:] or steps_cb.times
        summary |= {
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_finite": all(math.isfinite(x) for x in losses),
            "eval_loss": {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h},
            "grad_norm_p90": grad_norms[int(0.9 * (len(grad_norms) - 1))] if grad_norms else None,
            "clipped_share": (
                sum(g > cfg.get("optim.max_grad_norm") for g in grad_norms) / len(grad_norms)
                if grad_norms
                else None
            ),
            # D-044 (b): summed first-epoch training loss = sum(step loss x target tokens), nats
            "first_epoch_loss_sum_nats": sum(h["loss"] * h["target_tokens"] for h in first_epoch),
            "first_epoch_target_tokens": sum(h["target_tokens"] for h in first_epoch),
            "sec_per_step_median_after_3": round(statistics.median(after), 3) if after else None,
            "sec_per_step_wall": round(wall / max(1, len(steps_cb.times)), 3),
            "first_step_grads": steps_cb.grads,
            "checkpoints": sorted(p.name for p in (folder / "checkpoints").glob("checkpoint-*")),
        }
        if cfg.get("merger.train"):
            copy_ = M.merger_copy(trainer.model)
            wrapper = next(m for _, m in M.merger_wrappers(trainer.model))
            moved = [
                (a.detach().float() - b.detach().float())
                for a, b in zip(
                    copy_.parameters(), wrapper.original_module.parameters(), strict=True
                )
            ]
            summary["merger_max_change"] = max(float(d.abs().max()) for d in moved)
            summary["merger_frac_changed"] = sum(int((d != 0).sum()) for d in moved) / sum(
                d.numel() for d in moved
            )
        if cuda:
            summary["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            summary["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        (folder / "train_summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
        )
        if wandb_run is not None:
            wandb_run.finish()
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
        if trainer is not None and not keep_trainer:
            del trainer
            trainer = None
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
    say(json.dumps(summary, indent=2, default=str))
    return folder, summary, trainer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.train", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1", "A27"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, default=None, help="LoRA LR (default: optim.lr)")
    p.add_argument("--sched", choices=sorted(SCHEDULES), default=None)
    p.add_argument("--merger-lr", type=float, default=None, help="A1 only: D-055's 1e-4 run")
    p.add_argument("--phase", default="pilot")
    p.add_argument("--variant", default=None, help="run-ID variant (default: the LR tag)")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-file", type=Path, default=None, help="write the run folder path here")
    a = p.parse_args(argv)
    require_one_gpu()
    stage = stage_for(a.phase)
    pilot = stage in PILOT_STAGES
    if a.arm == "A27" and stage != "ablation":
        raise SystemExit(
            f"arm A27 requires an ablation phase (e.g. --phase a27), got --phase {a.phase!r}"
        )
    cfg = load_cfg(a.arm, stage, pilot)
    if not pilot:  # D-262: refuse in seconds, not hours into training
        require_train_keys(cfg, f"{a.phase} training")
    if a.lr is not None:
        override(cfg, "optim.lr", a.lr, "--lr")
    if a.sched is not None:
        override(cfg, "sched.type", a.sched, "--sched")
    if a.merger_lr is not None:
        if a.arm != "A1":
            raise SystemExit("--merger-lr is for A1 only")
        override(cfg, "merger.lr", a.merger_lr, "--merger-lr (D-055 sensitivity run)")
    if cfg.get("seeds.pilot").count(a.seed) == 0 and a.phase == "pilot":
        raise SystemExit(f"pilot runs use seeds.pilot {cfg.get('seeds.pilot')} (D-087)")
    if cfg.get("seeds.main").count(a.seed) == 0 and (a.phase == "main" or a.arm == "A27"):
        raise SystemExit(f"{a.phase} runs use seeds.main {cfg.get('seeds.main')} (D-087, D-088)")
    variant = a.variant or lr_tag(cfg.get("optim.lr")) + (
        "-const" if cfg.get("sched.type") == "constant" else ""
    )
    if a.merger_lr is not None and not a.variant:  # D-055 run: never the headline run's ID
        variant += "-m" + lr_tag(a.merger_lr)
    from vlsft import frozen, paths

    root = paths.resolve_server_root(cfg, a.server_root)
    model_dir = root / "models" / M.MODEL_NAME

    frozen.verify_model(model_dir, M.sha_file_of(model_dir))
    cases, inputs = M.load_cases(cfg, root, ["R", "V"])
    inputs = {**inputs, M.sha_file_of(model_dir).name: frozen.sha256_file(M.sha_file_of(model_dir))}
    run_kind: str | None = None
    if a.merger_lr is not None:
        run_kind = "pre-registered sensitivity (D-055)"
    elif a.arm == "A27":
        run_kind = "ablation A27: frontal+lateral two-view (D-252)"
    folder, _, _ = train_job(
        cfg,
        root,
        a.arm,
        a.seed,
        phase=a.phase,
        stage="train",
        variant=variant,
        model_dir=model_dir,
        train_cases=cases["R"],
        eval_cases=cases["V"],
        inputs=inputs,
        report_to=[] if a.no_wandb else list(cfg.get("tracking.report_to")),
        run_kind=run_kind,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
