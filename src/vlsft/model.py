"""F3: the shared model, data and adapter pieces for M3 (training) and M4 (generation).

Track m3m4, 2026-11-23. Reuses the S-run's working path (``scripts/smoke_e2e.py``): bf16 + sdpa,
the slow image processor (D-083, D-084), TRL prompt-completion rows (D-116, D-162).

The A1 merger (D-055): it trains in fp32 as PEFT's ``modules_to_save`` copy. PEFT deep-copies the
*base* merger into the wrapper, and ``PeftModel.from_pretrained`` loads saved weights with
``param.copy_``, so the destination dtype wins (``research/merger_fp32_risk_status.md``). Fix 1:
cast the base ``visual.merger`` to fp32 *before* PEFT wraps it, both in training and at reload.
:func:`load_trained` checks the reloaded copy bit for bit against ``adapter_model.safetensors`` and
falls back to Fix 2 (cast the copy, load the saved weights again) if Fix 1 ever stops holding.
"""

from __future__ import annotations

import copy
import csv
import io
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vlsft import frozen, prompts
from vlsft.data import cohort, source

MODEL_NAME = "Qwen2.5-VL-3B-Instruct"
MERGER_SUFFIX = "visual.merger"
IMAGE_PAD = "<|image_pad|>"
# P4a for the 3B (D-093; guide P4): LoRA r16 on the 7 LM linears, plus A1/A27's merger copy.
EXPECTED_3B = {"Bt": 29_933_568, "A1": 66_642_176, "A27": 66_642_176}


class ModelCheckError(RuntimeError):
    """A start-up or reload assert failed (plan l.913-935; D-054, D-055, D-063)."""


# ----- data -----


def sha_file_of(model_dir: Path) -> Path:
    return model_dir.parent / f"{model_dir.name}.sha256"  # not with_suffix: the name has dots


def split_slices(split_folder: Path) -> dict[int, str]:
    """uid -> slice from a frozen ``split-v<N>/split.csv`` (already hash-checked by the caller)."""
    with (split_folder / "split.csv").open(encoding="utf-8") as fh:
        return {int(r["uid"]): r["slice"] for r in csv.DictReader(fh)}


def frozen_split(cfg: Any, server_root: Path) -> Path:
    pin = cfg.get("frozen.split")
    return frozen.load_frozen(
        server_root / "data" / "processed", pin["name"], pin["version"], pin["sha256"]
    )


def load_cases(
    cfg: Any, server_root: Path, slices: Sequence[str]
) -> tuple[dict[str, list[cohort.Case]], dict[str, str]]:
    """Cases of the given slices, sorted by uid; also the input hashes for the manifest."""
    split_folder = frozen_split(cfg, server_root)
    where = split_slices(split_folder)
    shard_sha = cfg.get("data.source.shard_sha256")
    local = server_root / cfg.get("data.source.local_dir")
    source.check_shards(local, shard_sha)
    cases = cohort.build_cohort(source.load_rows(local, shard_sha)).cases
    out: dict[str, list[cohort.Case]] = {s: [] for s in slices}
    for c in sorted(cases, key=lambda c: c.uid):
        s = where.get(c.uid)
        if s in out:
            out[s].append(c)
    missing = [s for s, v in out.items() if not v]
    if missing:
        raise ModelCheckError(f"no cases in slice(s) {missing} of {split_folder}")
    inputs = dict(shard_sha)
    inputs["split/SHA256SUMS"] = cfg.get("frozen.split")["sha256"]
    return out, inputs


def arm_has_image(arm: str) -> bool:
    return arm in ("A1", "A27")


def views_for(arm: str, views: str | None = None) -> str:
    """Resolve ``data.views`` for an arm: ``frontal_plus_lateral_optional`` for A27 (D-252)."""
    if views is not None:
        if views not in cohort.VALID_VIEWS:
            raise ModelCheckError(f"unknown data.views {views!r}; allowed {cohort.VALID_VIEWS}")
        return views
    return cohort.VIEWS_TWO_VIEW if arm == "A27" else cohort.VIEWS


def _case_images(c: cohort.Case, *, views: str, medoid: cohort.Case | None) -> list[Any]:
    from PIL import Image

    if medoid is not None:
        return [Image.open(io.BytesIO(medoid.frontal))]
    imgs = [Image.open(io.BytesIO(c.frontal))]
    if views == cohort.VIEWS_TWO_VIEW:
        if c.lateral is not None:
            imgs.append(Image.open(io.BytesIO(c.lateral)))
        elif c.lateral_bytes_sha256 is not None:
            raise cohort.CohortError(
                f"uid {c.uid}: lateral image present in parquet but failed decode"
            )
    return imgs


def make_rows(
    cases: Sequence[cohort.Case],
    arm: str,
    condition: str | None = None,
    *,
    medoid: cohort.Case | None = None,
    views: str | None = None,
) -> list[dict[str, Any]]:
    """M1's row builder; the only arm difference is the image (D-116). ``medoid`` condition
    (D-149, D-185): every case gets the medoid case's frontal and ``medoid_id`` = its uid.
    Under ``frontal_plus_lateral_optional`` (A27, D-252), ``real`` rows carry
    ``[frontal, lateral]`` when lateral exists and ``[frontal]`` otherwise."""
    has_image = arm_has_image(arm)
    resolved_views = views_for(arm, views)
    condition = condition or ("real" if has_image else "no_image")
    if (condition == "medoid") != (medoid is not None):
        raise ModelCheckError("the medoid case is given exactly for the medoid condition")
    if resolved_views == cohort.VIEWS_TWO_VIEW and condition == "medoid":
        raise ModelCheckError("medoid condition is out of scope for two-view A27 (D-252)")
    with_image = condition in ("real", "medoid")

    rows = [
        prompts.build_row(
            case_id=c.uid,
            findings=c.findings,
            impression=c.impression,
            condition=condition,
            images=_case_images(c, views=resolved_views, medoid=medoid) if with_image else None,
            arm_has_image=has_image,
            medoid_id=None if medoid is None else medoid.uid,
        )
        for c in cases
    ]
    prompts.check_rows(rows, views=resolved_views)
    return rows


def iter_rows(
    cases: Sequence[cohort.Case],
    arm: str,
    condition: str | None = None,
    *,
    medoid: cohort.Case | None = None,
    views: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Rows one case at a time, so at most one decoded X-ray study is held (a full-size frontal is
    ~5 MB once PIL decodes it; ~2,000 kept rows would hold ~10 GB) [inferred arithmetic]."""
    for c in cases:
        yield make_rows([c], arm, condition, medoid=medoid, views=views)[0]


class CaseDataset:
    """The training/eval dataset: each fetch builds a fresh row from the case (image opened from
    bytes then), so neither the main process nor a loader worker keeps decoded images."""

    def __init__(
        self,
        cases: Sequence[cohort.Case],
        arm: str,
        condition: str | None = None,
        *,
        views: str | None = None,
    ):
        self.cases = list(cases)
        self.arm = arm
        self.condition = condition
        self.views = views_for(arm, views)
        sample: list[cohort.Case] = []
        if self.cases:
            if self.views == cohort.VIEWS_TWO_VIEW:
                bad_lat = [
                    c.uid
                    for c in self.cases
                    if c.lateral is None and c.lateral_bytes_sha256 is not None
                ]
                if bad_lat:
                    raise cohort.CohortError(
                        f"lateral image present in parquet but failed decode for uid(s) "
                        f"{bad_lat[:5]}; refusing silent 1-view fallback (D-252)"
                    )
            sample.append(self.cases[0])
            if self.views == cohort.VIEWS_TWO_VIEW:
                first_has = self.cases[0].has_lateral
                other = next((c for c in self.cases[1:] if c.has_lateral != first_has), None)
                if other is not None:
                    sample.append(other)
        make_rows(sample, arm, condition, views=self.views)  # fail early on a prompt-rule break

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = make_rows([self.cases[i]], self.arm, self.condition, views=self.views)[0]
        return {"prompt": r["prompt"], "completion": r["completion"], "images": r["images"]}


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


# ----- model -----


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
    )  # D-083; the slow class (D-084)
    return proc


def collator(proc: Any) -> Any:
    """TRL 0.25.0's own vision collator, as the trainer builds it (M1 F13 golden test)."""
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    return DataCollatorForVisionLanguageModeling(
        processor=proc, max_length=None, completion_only_loss=True
    )


def base_merger(model: Any) -> Any:
    """The base model's ``visual.merger`` (not a PEFT copy)."""
    found = [
        m
        for n, m in model.named_modules()
        if n.endswith(MERGER_SUFFIX) and "modules_to_save" not in n and "original_module" not in n
    ]
    if len(found) != 1:
        raise ModelCheckError(f"expected one {MERGER_SUFFIX}, found {len(found)}")
    return found[0]


def cast_merger_fp32(model: Any) -> None:
    """Fix 1 (D-055; checklist A25/B45): the base merger in fp32 before PEFT copies it."""
    base_merger(model).float()


def merger_wrappers(model: Any) -> list[tuple[str, Any]]:
    from peft.utils.other import ModulesToSaveWrapper

    return [(n, m) for n, m in model.named_modules() if isinstance(m, ModulesToSaveWrapper)]


def merger_copy(model: Any) -> Any:
    (name, wrapper), *rest = merger_wrappers(model) or [(None, None)]
    if wrapper is None or rest or not name.endswith(MERGER_SUFFIX):
        raise ModelCheckError(f"expected one wrapper on {MERGER_SUFFIX}: {merger_wrappers(model)}")
    return wrapper.modules_to_save["default"]


def lora_config(cfg: Any) -> Any:
    from peft import LoraConfig

    if cfg.get("lora.use_dora") or cfg.get("adapter.family") != "lora":
        raise ModelCheckError("DoRA / non-LoRA adapters are ablation-only (D-051, D-052)")
    return LoraConfig(
        r=cfg.get("lora.r"),
        lora_alpha=cfg.get("lora.alpha"),
        lora_dropout=cfg.get("lora.dropout"),
        target_modules=cfg.get("lora.target_regex"),
        bias=cfg.get("lora.bias"),
        task_type="CAUSAL_LM",
        use_dora=False,
        modules_to_save=["merger"] if cfg.get("merger.train") else None,  # D-054 option b1
    )


def expected_trainable(base_model: Any, cfg: Any) -> int:
    """P4a's formula value: sum of r*(in+out) over the targeted linears, plus the merger copy."""
    import torch

    pattern = re.compile(cfg.get("lora.target_regex"))
    r = cfg.get("lora.r")
    n = sum(
        r * (m.in_features + m.out_features)
        for name, m in base_model.named_modules()
        if isinstance(m, torch.nn.Linear) and pattern.fullmatch(name)
    )
    if cfg.get("merger.train"):
        n += sum(p.numel() for p in base_merger(base_model).parameters())
    return n


def trainable(model: Any) -> list[tuple[str, Any]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


@dataclass
class StartupReport:
    trainable_count: int
    expected_count: int
    n_wrappers: int
    merger_dtype: str | None


def lora_init_sha256(peft_model: Any) -> dict[str, Any]:
    """D-087: a read-only fingerprint of the LoRA tensors (name, dtype, shape, raw bytes, in name
    order). Taken right after the trainer wraps the model, before any step, it is the step-0
    LoRA init the seed set. Reads ``detach().cpu()`` copies only: no RNG, no change to any
    parameter."""
    import hashlib

    import torch

    h = hashlib.sha256()
    n = 0
    for name, p in sorted(peft_model.named_parameters(), key=lambda kv: kv[0]):
        if "lora_A" not in name and "lora_B" not in name:
            continue
        t = p.detach().to("cpu").contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        n += 1
    if not n:
        raise ModelCheckError("no LoRA tensors to hash (D-087)")
    return {"sha256": h.hexdigest(), "n_tensors": n}


def check_distinct_lora_inits(by_seed: Mapping[int, str]) -> None:
    """D-087: runs with different seeds must start from different LoRA inits."""
    seen: dict[str, int] = {}
    for seed, sha in sorted(by_seed.items()):
        if sha in seen:
            raise ModelCheckError(
                f"seeds {seen[sha]} and {seed} share the step-0 LoRA hash {sha[:12]} (D-087)"
            )
        seen[sha] = seed


def startup_asserts(peft_model: Any, cfg: Any, expected_count: int) -> StartupReport:
    """Plan l.913-935 + v3 box: bias none, no vision-tower trainable, wrappers per arm, count."""
    import torch

    if cfg.get("lora.bias") != "none":
        raise ModelCheckError("lora.bias must be 'none' (plan §8 item 1)")
    params = trainable(peft_model)
    on_vision = [
        n
        for n, _ in params
        if ".visual." in n and not (".merger.modules_to_save." in n and cfg.get("merger.train"))
    ]
    if on_vision:
        raise ModelCheckError(f"trainable vision-tower params: {on_vision[:5]}")
    wrappers = merger_wrappers(peft_model)
    merger_dtype = None
    if cfg.get("merger.train"):
        copy_ = merger_copy(peft_model)
        dtypes = {p.dtype for p in copy_.parameters()}
        if dtypes != {torch.float32}:
            raise ModelCheckError(f"A1 merger copy must be fp32 (D-055), got {dtypes}")
        if not all(p.requires_grad for p in copy_.parameters()):
            raise ModelCheckError("A1 merger copy is not trainable")
        merger_dtype = "float32"
    elif wrappers:
        raise ModelCheckError(f"Bt must have no modules_to_save wrapper (D-054): {wrappers}")
    count = sum(p.numel() for _, p in params)
    if count != expected_count:
        raise ModelCheckError(f"trainable {count:,} != formula {expected_count:,} (P4a)")
    return StartupReport(count, expected_count, len(wrappers), merger_dtype)


# ----- reload (M4, P6) -----


def saved_merger_tensors(ckpt_dir: Path) -> dict[str, Any]:
    """The merger tensors in ``adapter_model.safetensors``, keyed relative to the merger."""
    from safetensors.torch import load_file

    out = {}
    for k, v in load_file(str(ckpt_dir / "adapter_model.safetensors")).items():
        if f"{MERGER_SUFFIX}." in k:
            out[k.split(f"{MERGER_SUFFIX}.", 1)[1]] = v
    return out


def merger_matches_saved(model: Any, saved: Mapping[str, Any]) -> list[str]:
    """Problems between the live merger copy and the saved tensors ([] = fp32 and bitwise equal)."""
    import torch

    live = merger_copy(model).state_dict()
    problems = []
    if set(live) != set(saved):
        problems.append(f"keys differ: live {sorted(live)[:3]} vs saved {sorted(saved)[:3]}")
    for k in sorted(set(live) & set(saved)):
        a, b = live[k], saved[k]
        if a.dtype != torch.float32 or b.dtype != torch.float32:
            problems.append(f"{k}: dtype live {a.dtype}, saved {b.dtype}")
        elif not torch.equal(a.detach().cpu(), b):
            problems.append(f"{k}: values differ")
    return problems


def load_trained(
    model_dir: Path, ckpt_dir: Path, cfg: Any, dtype: Any, device: str
) -> tuple[Any, dict[str, Any]]:
    """Base + adapter from a checkpoint, eval mode; A1's merger restored in fp32 and checked."""
    from peft import PeftModel

    base = load_model(model_dir, dtype, device)
    info: dict[str, Any] = {"merger_fix": None}
    if cfg.get("merger.train"):
        cast_merger_fp32(base)  # Fix 1
    model = PeftModel.from_pretrained(base, ckpt_dir).eval()
    if cfg.get("merger.train"):
        saved = saved_merger_tensors(ckpt_dir)
        if not saved:
            raise ModelCheckError(f"{ckpt_dir}: no merger tensors saved for an arm that trains it")
        problems = merger_matches_saved(model, saved)
        info["merger_fix"] = "fix1"
        if problems:  # Fix 2: cast the copy, load the saved weights once more
            from peft.utils import load_peft_weights, set_peft_model_state_dict

            info["fix1_problems"] = problems[:5]
            merger_copy(model).float()
            set_peft_model_state_dict(model, load_peft_weights(str(ckpt_dir)), "default")
            problems = merger_matches_saved(model, saved)
            info["merger_fix"] = "fix2"
        if problems:
            raise ModelCheckError(f"A1 merger reload not exact: {problems[:5]}")
    elif merger_wrappers(model):
        raise ModelCheckError("Bt checkpoint holds a merger wrapper (D-054)")
    return model, info
