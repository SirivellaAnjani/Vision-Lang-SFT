"""A26: adaptive fine-tuning (Stollenwerk et al. 2022) as an ablation of the main recipe.

Track a26-adaptive-ft, 2026-11-30. Spec: DLProject ``planning/ablations.md`` A26; decisions D-229
(design, 7-epoch cool-down, 20-epoch cap, 5 seeds x both arms), D-230 (highest-priority ablation,
built while the main run trains), D-232 (runs regardless of "Useful when"). Research:
``research/adaptive_finetuning_stollenwerk.md`` v1.1 and
``research/adaptive_ft_reception_and_code.md`` Q3 (the paper-era nerblackbox v0.0.12 code).

The method (paper p. 3 section 3.1; nerblackbox ``custom_early_stopping.py`` with Lightning patience
0 + 7 + 1 = 8, ``min_delta`` 0):
- a constant LR after the warm-up (ours: 25 updates, D-064, as every run);
- the val loss after every epoch; the first epoch that is **not a new best** (val >= best so far)
  starts a linear cool-down of the LR to 0 over 7 epochs, counted in optimizer updates;
- a new best during the cool-down resumes the constant LR at its peak, with no warm-up; a later
  non-best epoch starts a fresh 7-epoch cool-down from the peak;
- otherwise training stops at the end of the cool-down (7 more non-best epochs), and the **final
  weights** are the method's output (the paper-era code tested the last checkpoint).
Ours, not the paper's (D-229 item 3): a 20-epoch cap; every half-epoch checkpoint kept and a
val-loss eval every half epoch, exactly as the main recipe; the trigger reads whole epochs only.

**Val loss** is the project's one val-loss quantity, sum NLL / sum target tokens over V (guide
section 4 item 1, ``planning/text_arm_pilot_run_guide.md`` l.376; ``vlsft.nll``), which the A26
research also used (synthesis l.48). It is
summed inside the Trainer's own eval pass (rule 27: the only evaluation inside training is its val
loss; no extra pass) and logged as ``eval_token_loss`` beside the Trainer's ``eval_loss`` (a mean of
per-batch means). The F5 job afterwards scores every checkpoint with the per-case code.

Everything else is the main recipe: ``vlsft.train.train_job`` with the arm's own config at stage
``ablation``. Only ``sched.type`` (constant) and ``train.epochs`` (the cap) are overridden, both
recorded in ``config.resolved.yaml`` and the config hash. The main run's code path is unchanged:
``train_job``'s two hooks default to off.

    python -m vlsft.aft queue Bt:1000 A1:1000 --log-file F   # train + F5 per item, stall-watched
    python -m vlsft.aft queue A1:1000:lr=1e-4 ...            # an item's own LoRA LR (A23, C-3)
``python -m vlsft.aft train`` is the queue's child job; run alone it refuses (rule 36: only the
queue watches it for stalls, and only the queue checks that no main-run job is running).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PHASE = "ablA26"
PATIENCE_EPOCHS = 7  # N_patience (Stollenwerk 2022 eq. 1; nerblackbox lr_cooldown_epochs = 7)
CAP_EPOCHS = 20  # ours (D-229 item 3; the paper states none, its code default is 250)
MIN_DELTA = 0.0  # nerblackbox default: a new best is val < best
VAL_KEY = "eval_token_loss"  # sum NLL / sum target tokens over V (guide section 4 item 1)
TRACE_JSONL = "aft_trace.jsonl"  # one line per eval: the controller's reading
TRACE_JSON = "aft_summary.json"  # A26's report-only readouts (entry "Readouts, fixed in advance")
RUN_KIND = "ablation A26: adaptive fine-tuning (Stollenwerk 2022; D-229, D-230, D-232)"
# Disk left before each queue item: an A1 run at the cap keeps 40 checkpoints at ~0.7 GB each
# (configs/base.yaml train.save_only_model) = ~28 GB; two queues (two GPUs) can write at once.
MIN_FREE_GB = 60.0
ITEM_RE = re.compile(r"^(A1|Bt):(\d+)(?::lr=([0-9.eE+-]+))?$")
WATCHED_ENV = "VLSFT_AFT_QUEUE"  # set by the queue for its child jobs


class AFTError(RuntimeError):
    """The adaptive schedule met a state it must never be in (a bug, never a result)."""


@dataclass
class Event:
    step: int
    epoch: float
    val: float
    kind: str  # start | half | best | trigger | cooldown | resume | stop
    best: float
    wait: int
    factor_next: float  # the LR multiplier of the next update
    trainer_eval_loss: float | None = None


@dataclass
class Controller:
    """The adaptive schedule as a pure state machine (no torch): feed it ``(step, val)`` at every
    eval; ``factor(step)`` is the LR multiplier for update ``step + 1`` (a LambdaLR lambda: the
    Trainer calls ``scheduler.step()`` once per update, so ``last_epoch`` = updates done)."""

    steps_per_epoch: int
    warmup_steps: int
    patience_epochs: int = PATIENCE_EPOCHS
    cap_epochs: int = CAP_EPOCHS
    min_delta: float = MIN_DELTA
    best: float = math.inf
    best_step: int | None = None
    wait: int = 0
    cool_start: int | None = None
    stopped: str | None = None  # "cooldown_end" | "cap"
    trigger_epochs: list[int] = field(default_factory=list)
    resume_epochs: list[int] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.steps_per_epoch < 1 or self.patience_epochs < 1 or self.cap_epochs < 1:
            raise AFTError(f"bad controller sizes: {self}")
        if not 0 <= self.warmup_steps < self.steps_per_epoch:
            # The first trigger can come at the end of epoch 2 at the earliest; a warm-up longer
            # than an epoch would need a rule for a trigger inside it, which the paper doesn't give.
            raise AFTError(
                f"warm-up {self.warmup_steps} must be shorter than an epoch "
                f"({self.steps_per_epoch})"
            )

    @property
    def cool_steps(self) -> int:
        return self.patience_epochs * self.steps_per_epoch

    @property
    def max_steps(self) -> int:
        return self.cap_epochs * self.steps_per_epoch

    def factor(self, step: int) -> float:
        if step < self.warmup_steps:  # = transformers' _get_constant_schedule_with_warmup_lr_lambda
            return float(step) / float(max(1, self.warmup_steps))
        if self.cool_start is None:
            return 1.0
        # = transformers' linear schedule with 0 warm-up over cool_steps, started at cool_start
        return max(0.0, float(self.cool_steps - (step - self.cool_start)) / float(self.cool_steps))

    def observe(self, step: int, val: float, trainer_eval_loss: float | None = None) -> str:
        """Record one eval at ``step`` updates. Only whole-epoch evals (step > 0) move the state."""
        if self.stopped:
            raise AFTError(f"eval at step {step} after the stop ({self.stopped})")
        epoch = step / self.steps_per_epoch
        if step == 0 or step % self.steps_per_epoch:
            kind = "start" if step == 0 else "half"
        else:
            if not math.isfinite(val):
                raise AFTError(f"non-finite val loss {val} at epoch {epoch:g}")
            if step > self.max_steps:
                raise AFTError(f"step {step} is past the cap ({self.max_steps})")
            e = step // self.steps_per_epoch
            if val - self.min_delta < self.best:  # Lightning EarlyStopping, mode "min"
                self.best, self.best_step, self.wait = val, step, 0
                if self.cool_start is not None:
                    self.cool_start = None
                    self.resume_epochs.append(e)
                    kind = "resume"
                else:
                    kind = "best"
            else:
                self.wait += 1
                if self.wait == 1:
                    self.cool_start = step
                    self.trigger_epochs.append(e)
                    kind = "trigger"
                elif self.wait >= 1 + self.patience_epochs:
                    self.stopped = "cooldown_end"
                    kind = "stop"
                else:
                    kind = "cooldown"
            if not self.stopped and step >= self.max_steps:
                self.stopped = "cap"
        self.events.append(
            Event(
                step,
                epoch,
                float(val),
                kind,
                self.best,
                self.wait,
                self.factor(step),
                trainer_eval_loss,
            )
        )
        return kind

    def summary(self, final_step: int) -> dict[str, Any]:
        """A26's report-only readouts: trigger epochs, resumptions, run length, stop reason."""
        if self.stopped is None:
            raise AFTError(f"training ended at step {final_step} with no stop decision")
        epoch_vals = {e.step: e.val for e in self.events if e.kind not in ("start", "half")}
        all_vals = {e.step: e.val for e in self.events if e.kind != "start"}
        low = min(all_vals, key=lambda s: (all_vals[s], s)) if all_vals else None
        return {
            "method": "adaptive fine-tuning (Stollenwerk 2022), A26",
            "stop_reason": self.stopped,
            "final_step": final_step,
            "final_epoch": final_step / self.steps_per_epoch,
            "final_checkpoint": f"checkpoint-{final_step}",
            "final_lr_factor": self.factor(final_step),
            "trigger_epochs": self.trigger_epochs,
            "resume_epochs": self.resume_epochs,
            "n_resumptions": len(self.resume_epochs),
            "best_epoch_val": self.best,
            "best_epoch_step": self.best_step,
            # the in-run view of the secondary readout; the binding one comes from F5 (vlsft.nll)
            "lowest_val_checkpoint_in_run": f"checkpoint-{low}" if low is not None else None,
            "val_by_epoch": {str(s): v for s, v in sorted(epoch_vals.items())},
            "params": {
                "steps_per_epoch": self.steps_per_epoch,
                "warmup_steps": self.warmup_steps,
                "patience_epochs": self.patience_epochs,
                "cap_epochs": self.cap_epochs,
                "min_delta": self.min_delta,
                "val_key": VAL_KEY,
            },
        }


def trainer_hooks(
    ctl: Controller, val_of: Callable[[dict[str, float], int], float] | None = None
) -> tuple[type, Any]:
    """(mixin, callback) for ``train_job(trainer_mixin=..., extra_callbacks=[...])``.

    ``val_of(metrics, step)`` picks the controller's val loss (default: ``eval_token_loss``); the
    tiny-model test passes a script to force trigger, resumption and stop."""
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import TrainerCallback

    pick = val_of or (lambda metrics, _step: float(metrics[VAL_KEY]))

    def lr_lambda(step: int) -> float:  # a plain function: LambdaLR.state_dict() stores None
        return ctl.factor(step)

    class AFTMixin:
        """Put before ``VLSFTTrainer`` in the MRO: the adaptive LR and the token-level val loss."""

        _aft_sum = 0.0
        _aft_tok = 0

        def create_scheduler(self, num_training_steps: int, optimizer: Any = None) -> Any:
            if self.lr_scheduler is None:
                kind = getattr(self.args.lr_scheduler_type, "value", self.args.lr_scheduler_type)
                warm = self.args.get_warmup_steps(num_training_steps)
                if kind != "constant_with_warmup" or warm != ctl.warmup_steps:
                    raise AFTError(
                        f"A26 needs constant_with_warmup + {ctl.warmup_steps}: {kind} {warm}"
                    )
                if num_training_steps != ctl.max_steps:
                    raise AFTError(f"max_steps {num_training_steps} != the cap {ctl.max_steps}")
                self.lr_scheduler = LambdaLR(
                    self.optimizer if optimizer is None else optimizer, lr_lambda
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def evaluation_loop(self, *args: Any, **kw: Any) -> Any:
            self._aft_sum, self._aft_tok = 0.0, 0
            out = super().evaluation_loop(*args, **kw)
            prefix = kw.get("metric_key_prefix", "eval")
            if self._aft_tok:
                out.metrics[f"{prefix}_token_loss"] = self._aft_sum / self._aft_tok
            return out

        def compute_loss(
            self,
            model: Any,
            inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs["labels"]
            out = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            if not model.training:
                loss = out[0] if return_outputs else out
                # the model's loss is (summed NLL over the batch's target tokens) / n, where n is
                # num_items_in_batch when given (eval passes it) or the shifted target count
                n = (
                    int(num_items_in_batch)
                    if num_items_in_batch is not None
                    else int((labels[..., 1:] != -100).sum())
                )
                self._aft_sum += float(loss.detach().float()) * n
                self._aft_tok += n
            return out

    class AFTCallback(TrainerCallback):
        def __init__(self) -> None:
            self.folder: Path | None = None

        def on_train_begin(self, args: Any, state: Any, _control: Any, **kw: Any) -> None:
            sched = kw["lr_scheduler"]
            if not isinstance(sched, LambdaLR) or any(f is not lr_lambda for f in sched.lr_lambdas):
                raise AFTError("the adaptive LR schedule is not in place (trainer_mixin missing?)")
            half = ctl.steps_per_epoch // 2
            if (
                state.max_steps != ctl.max_steps
                or args.eval_steps != half
                or args.save_steps != half
            ):
                raise AFTError(
                    f"plan mismatch: max_steps {state.max_steps}, eval {args.eval_steps}, "
                    f"save {args.save_steps}; want {ctl.max_steps}, {half}, {half}"
                )
            self.folder = Path(args.output_dir).parent  # train_job: <run folder>/checkpoints

        def on_evaluate(
            self, _args: Any, state: Any, control: Any, metrics: Any = None, **kw: Any
        ) -> Any:
            sched, opt = kw["lr_scheduler"], kw["optimizer"]
            step = state.global_step
            if sched.last_epoch != step:
                raise AFTError(f"scheduler at {sched.last_epoch} updates, trainer at {step}")
            before = ctl.factor(step)
            ctl.observe(step, pick(metrics, step), metrics.get("eval_loss"))
            after = ctl.factor(step)
            if after != before:
                # the scheduler already set the next update's LR before this eval ran (HF steps
                # it before evaluating), so a resumption is written into the groups now
                for g, base in zip(opt.param_groups, sched.base_lrs, strict=True):
                    g["lr"] = base * after
                sched._last_lr = [g["lr"] for g in opt.param_groups]
            assert self.folder is not None
            with (self.folder / TRACE_JSONL).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(ctl.events[-1])) + "\n")
            if ctl.stopped:
                control.should_training_stop = True  # this step's checkpoint is still saved
            return control

        def on_train_end(self, _args: Any, state: Any, _control: Any, **_kw: Any) -> None:
            assert self.folder is not None
            out = ctl.summary(state.global_step)
            (self.folder / TRACE_JSON).write_text(
                json.dumps(out, indent=2) + "\n", encoding="utf-8"
            )

    return AFTMixin, AFTCallback()


# ----- the training job -----


def variant_for(lr: float) -> str:
    from vlsft.train import lr_tag

    return f"aft-{lr_tag(lr)}"


def a26_config(arm: str, lr: float | None = None) -> Any:
    """The arm's main-recipe config at stage ``ablation``, with A26's two overrides."""
    from vlsft.config import override
    from vlsft.train import load_cfg, require_train_keys

    cfg = load_cfg(arm, "ablation", False)
    require_train_keys(cfg, f"{PHASE} training ({arm})")
    override(
        cfg, "sched.type", "constant", "A26 (D-229): constant after warm-up; vlsft.aft cools down"
    )
    override(cfg, "train.epochs", CAP_EPOCHS, "A26 cap (D-229 item 3)")
    if lr is not None:
        override(cfg, "optim.lr", lr, "A26 item lr= (e.g. A1's constant-phase LR if A23 ran, C-3)")
    return cfg


def train_a26(argv: list[str] | None = None) -> int:
    from vlsft import frozen
    from vlsft import model as M
    from vlsft.train import require_one_gpu, steps_plan, train_job

    p = argparse.ArgumentParser(prog="python -m vlsft.aft train", description="one A26 run")
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, default=None, help="LoRA LR (default: the arm's main LR)")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-file", type=Path, default=None, help="write the run folder path here")
    a = p.parse_args(argv)
    if os.environ.get(WATCHED_ENV) != "1":
        raise SystemExit(
            "run A26 through its queue: python -m vlsft.aft queue ARM:SEED --log-file F "
            "(rule 36 stall watch; D-052 main-run check)"
        )
    require_one_gpu()
    cfg = a26_config(a.arm, a.lr)
    if a.seed not in cfg.get("seeds.main"):
        raise SystemExit(
            f"A26 uses seeds.main {cfg.get('seeds.main')}, paired with the main run (D-229)"
        )
    root = a.server_root or Path(cfg.get("paths.server_root"))
    model_dir = root / "models" / M.MODEL_NAME
    frozen.verify_model(model_dir, M.sha_file_of(model_dir))
    cases, inputs = M.load_cases(cfg, root, ["R", "V"])
    inputs = {**inputs, M.sha_file_of(model_dir).name: frozen.sha256_file(M.sha_file_of(model_dir))}
    plan = steps_plan(len(cases["R"]), cfg)
    ctl = Controller(plan["steps_per_epoch"], int(cfg.get("sched.warmup_steps")))
    mixin, callback = trainer_hooks(ctl)
    folder, _, _ = train_job(
        cfg,
        root,
        a.arm,
        a.seed,
        phase=PHASE,
        stage="train",
        variant=variant_for(cfg.get("optim.lr")),
        model_dir=model_dir,
        train_cases=cases["R"],
        eval_cases=cases["V"],
        inputs=inputs,
        plan=plan,
        report_to=[] if a.no_wandb else list(cfg.get("tracking.report_to")),
        run_kind=RUN_KIND,
        trainer_mixin=mixin,
        extra_callbacks=[callback],
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


# ----- the queue (one per GPU) -----


@dataclass(frozen=True)
class Item:
    arm: str
    seed: int
    lr: float | None = None  # None: the arm's main LR

    @property
    def label(self) -> str:
        return f"{self.arm} s{self.seed}" + (f" lr {self.lr:g}" if self.lr is not None else "")


def parse_item(text: str) -> Item:
    m = ITEM_RE.match(text)
    if not m:
        raise SystemExit(f"bad queue item {text!r}: use ARM:SEED or ARM:SEED:lr=X (A1 or Bt)")
    lr = None
    if m.group(3):
        try:
            lr = float(m.group(3))
        except ValueError:
            lr = math.nan
        if not (math.isfinite(lr) and 0 < lr < 1):
            raise SystemExit(f"bad queue item {text!r}: lr must be a number with 0 < lr < 1")
    return Item(m.group(1), int(m.group(2)), lr)


def running_main_jobs(runs_dir: Path) -> list[str]:
    """Main-run TRAINING folders still at STATUS ``running``: A26 never trains alongside the main
    run's training (D-052, D-230). Main-run evaluation jobs (F5, generation, scoring) may use the
    other GPU meanwhile (track `coding`, 2026-11-30: A26 on one GPU once main training ends)."""
    out = []
    for d in sorted(runs_dir.glob("main-train-*")):
        status = d / "STATUS"
        if status.is_file() and status.read_text(encoding="utf-8").strip() == "running":
            out.append(d.name)
    return out


def main_training_processes(proc: Path = Path("/proc")) -> list[str]:
    """Live main-run training drivers: ``vlsft.main_queue`` (alive between its items too, e.g.
    during an F5 job, when no ``main-train-*`` folder is ``running``) or ``vlsft.train --phase
    main``. Linux ``/proc`` only; elsewhere none are found. Review: the post-merge check M1
    (``research/fact_checks/2026-11-30-a26-postmerge-check-opus.md``)."""
    out = []
    for cmdline in sorted(proc.glob("[0-9]*/cmdline")):
        try:
            args = cmdline.read_bytes().split(b"\0")
        except OSError:  # the process ended meanwhile
            continue
        words = [a.decode("utf-8", errors="replace") for a in args if a]
        main_train = "vlsft.train" in words and "main" in words and "--phase" in words
        if "vlsft.main_queue" in words or main_train:
            out.append(f"pid {cmdline.parent.name}: {' '.join(words)[:160]}")
    return out


def check_queue(
    items: Sequence[Item], root: Path, min_free_gb: float, proc: Path = Path("/proc")
) -> None:
    """Up-front checks (seconds, CPU only): config, seeds, no main job running, disk."""
    for arm in sorted({i.arm for i in items} or {"A1", "Bt"}):
        cfg = a26_config(arm)
        seeds = cfg.get("seeds.main")
        bad = [i.seed for i in items if i.arm == arm and i.seed not in seeds]
        if bad:
            raise SystemExit(f"{arm}: seeds {bad} are not seeds.main {seeds} (D-229)")
        print(
            f"A26 config OK for {arm}: stage {cfg.get('run.stage')}, "
            f"optim.lr {cfg.get('optim.lr')}, "
            f"merger.lr {cfg.get('merger.lr')}, sched {cfg.get('sched.type')} + adaptive cool-down "
            f"({PATIENCE_EPOCHS} epochs), warm-up {cfg.get('sched.warmup_steps')}, cap "
            f"{cfg.get('train.epochs')} epochs, batch {cfg.get('train.per_device_batch')}x"
            f"{cfg.get('train.grad_accum')}, seeds.main {seeds}",
            flush=True,
        )
        for i in items:
            if i.arm == arm and i.lr is not None:
                a26_config(arm, i.lr)  # the override itself must load
                print(
                    f"  {i.label}: LoRA LR overridden to {i.lr:g} (main LR {cfg.get('optim.lr')}), "
                    f"variant {variant_for(i.lr)}",
                    flush=True,
                )
    busy = running_main_jobs(root / "runs") + main_training_processes(proc)
    if busy:
        raise SystemExit(f"STOP: main-run training still running (D-052): {', '.join(busy)}")
    free = shutil.disk_usage(root / "runs").free / 2**30
    print(f"free disk under {root / 'runs'}: {free:.0f} GiB (need >= {min_free_gb:g})", flush=True)
    if free < min_free_gb:
        raise SystemExit(f"STOP: only {free:.0f} GiB free; an A1 run at the cap keeps ~28 GB")


def run_job(cmd: list[str], what: str, log_file: Path) -> Path | None:
    """One job in its own process under the stall watchdog (rule 36: training warns only, never
    stopped); its run folder path comes back through a private temp file on container-local /tmp."""
    from vlsft import watchdog

    fd, tmp = tempfile.mkstemp(prefix="a26q-", suffix=".txt")
    os.close(fd)
    out = Path(tmp)
    try:
        print(f"=== {time.strftime('%H:%M:%S')} {what}", flush=True)
        rc, _secs = watchdog.run_watched(
            [*cmd, "--out-file", str(out)],
            env=os.environ,
            log_file=log_file,
            cwd=Path.cwd(),
            label=what,
            say=lambda m: print(m, flush=True),
            kill_s=math.inf,  # warn only: stopping would leave a run folder at `running`
        )
        if rc:
            return None
        text = out.read_text(encoding="utf-8").strip()
        return Path(text) if text else None
    finally:
        out.unlink(missing_ok=True)


def train_cmd(item: Item, no_wandb: bool, root: Path | None) -> list[str]:
    cmd = [sys.executable, "-m", "vlsft.aft", "train", "--arm", item.arm, "--seed", str(item.seed)]
    if item.lr is not None:
        cmd += ["--lr", repr(item.lr)]
    if root is not None:
        cmd += ["--server-root", str(root)]
    return cmd + (["--no-wandb"] if no_wandb else [])


def nll_cmd(train: Path) -> list[str]:
    return [sys.executable, "-m", "vlsft.nll", "--train-run", str(train), "--slice", "V"]


def run_queue(
    items: Sequence[Item],
    *,
    root: Path,
    log_file: Path,
    no_wandb: bool = False,
    pass_root: bool = False,
    min_free_gb: float = MIN_FREE_GB,
    job: Callable[[list[str], str, Path], Path | None] = run_job,
) -> list[dict[str, object]]:
    """Train then F5 per item; a failure is recorded and the queue goes on (as vlsft.main_queue).
    Disk is re-checked before each training; a shortfall stops the queue, not the item."""
    done: list[dict[str, object]] = []
    for item in items:
        rec: dict[str, object] = {"item": item.label, "train_run": None, "nll_run": None}
        free = shutil.disk_usage(root / "runs").free / 2**30
        if free < min_free_gb:
            rec["result"] = f"not started: {free:.0f} GiB free < {min_free_gb:g}"
            print(f"{time.strftime('%H:%M:%S')} {json.dumps(rec)}", flush=True)
            done.append(rec)
            break
        cmd = train_cmd(item, no_wandb, root if pass_root else None)
        train = job(cmd, f"A26 train {item.label}", log_file)
        if train is None:
            rec["result"] = "train failed"
        else:
            rec["train_run"] = train.name
            nll_run = job(nll_cmd(train), f"A26 F5 {item.label}", log_file)
            rec["nll_run"] = nll_run.name if nll_run else None
            rec["result"] = "ok" if nll_run else "F5 failed (re-run it alone)"
            summ = train / TRACE_JSON
            if summ.is_file():
                s = json.loads(summ.read_text(encoding="utf-8"))
                rec["aft"] = {
                    k: s[k]
                    for k in ("stop_reason", "final_epoch", "trigger_epochs", "n_resumptions")
                }
        print(f"{time.strftime('%H:%M:%S')} {json.dumps(rec)}", flush=True)
        done.append(rec)
    return done


def queue_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.aft queue", description="A26 queue, one GPU")
    p.add_argument("items", nargs="*", help="ARM:SEED or ARM:SEED:lr=X, run in this order")
    p.add_argument("--log-file", type=Path, help="the stall watchdog's log (outside code/)")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument(
        "--check-only", action="store_true", help="up-front checks only (CPU), then exit"
    )
    a = p.parse_args(argv)
    from vlsft import runs

    items = [parse_item(t) for t in a.items]
    root = a.server_root or Path(a26_config("Bt").get("paths.server_root"))
    check_queue(items, root, a.min_free_gb)
    if a.check_only:
        return 0
    if not items:
        raise SystemExit("no queue items")
    if a.log_file is None:
        raise SystemExit("--log-file is required")
    print(f"code pinned to {runs.pin_code()[:12]} (every job refuses other code)", flush=True)
    os.environ[WATCHED_ENV] = "1"  # the child training jobs run only under this queue
    done = run_queue(
        items,
        root=root,
        log_file=a.log_file,
        no_wandb=a.no_wandb,
        pass_root=a.server_root is not None,
        min_free_gb=a.min_free_gb,
    )
    bad = [d for d in done if d["result"] != "ok"]
    print(f"A26 queue done: {len(done) - len(bad)}/{len(items)} ok\n" + json.dumps(done, indent=2))
    return 1 if bad or len(done) < len(items) else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "queue"):
        raise SystemExit("usage: python -m vlsft.aft {train,queue} ...")
    return train_a26(argv[1:]) if argv[0] == "train" else queue_main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
