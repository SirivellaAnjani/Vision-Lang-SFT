"""F2: prompt constants and the row builder (M1 spec §2.9; D-041, D-081, D-104, D-116, D-162).

Rows use TRL 0.25.0's conversational prompt-completion layout with an ``images`` list
(``research/trl_025_row_format_source_read.md``). Content is always a plain string: TRL inserts
the image block itself. The completion is the bare impression; Qwen's template appends
``<|im_end|>\\n``, so the supervised target as rendered is ``<impression><|im_end|>\\n`` (D-162).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vlsft.data import cohort
from vlsft.data.text import model_input_text

# D-116: Van Veen et al. 2024, clin-summ @16648c7, byte for byte.
SYSTEM_TEXT = (
    "you are a knowledgeable medical professional. summarize the radiology report findings "
    "into an impression with minimal text"
)
USER_TEMPLATE = "finding: {findings}\nimpression:"
IMAGE_ONLY_USER_TEXT = "impression:"  # D-081 as amended by D-116; candidate; plumbing only (D-168)
IM_END = "<|im_end|>"
TARGET_SUFFIX = "<|im_end|>\n"  # D-162: what the template adds after the completion

CONDITIONS = ("real", "no_image", "donor", "flipped", "medoid", "zero_shot", "image_only")
_WITH_IMAGE = {"real", "donor", "flipped", "medoid", "image_only"}
ID_COLUMNS = ("case_id", "input_condition", "donor_case_id", "donor_pass", "medoid_id")
ROW_COLUMNS = {"prompt", "completion", "images", *ID_COLUMNS}


class PromptError(ValueError):
    """A row breaks a prompt rule (allowlist, layout, arm)."""


@dataclass
class Flags:
    """Counted, not raised (B16): reference inside its own prompt; embedded impression header."""

    impression_in_prompt: int = 0
    impression_header_in_findings: int = 0


def user_text(findings: str | None, condition: str) -> str:
    if condition == "image_only":
        return IMAGE_ONLY_USER_TEXT
    if findings is None:
        raise PromptError(f"condition {condition!r} needs findings")
    return USER_TEMPLATE.format(findings=model_input_text(findings))


def build_row(
    *,
    case_id: int,
    findings: str | None,
    impression: str,
    condition: str,
    image: Any | None = None,
    images: Sequence[Any] | None = None,
    arm_has_image: bool,
    donor_case_id: int | None = None,
    donor_pass: str | None = None,
    medoid_id: int | None = None,
    system_override: str | None = None,
    include_indication: bool = False,
    flags: Flags | None = None,
) -> dict[str, Any]:
    """One row for training or generation. The only arm difference is the image (D-116).

    Single-view callers pass ``image=...``; two-view callers (A27, D-252) pass
    ``images=[frontal, lateral]`` or ``images=[frontal]`` in fixed ``[frontal, lateral]`` order.
    """
    if system_override is not None:
        raise PromptError("prompt.system_override is not null; no N7 path exists in M1 (F3)")
    if include_indication:
        raise PromptError("prompt.include_indication is ablation-only (D-041, D-046)")
    if condition not in CONDITIONS:
        raise PromptError(f"unknown input_condition {condition!r}")
    if image is not None and images is not None:
        raise PromptError("pass image or images, not both")
    if images is not None:
        img_list = list(images)
    elif image is not None:
        img_list = [image]
    else:
        img_list = []
    if any(x is None for x in img_list):
        raise PromptError(f"case {case_id}: images list contains None")
    wants_image = condition in _WITH_IMAGE or (condition == "zero_shot" and arm_has_image)
    if not arm_has_image and wants_image:
        raise PromptError(f"arm without image input can't build condition {condition!r} (D-054)")
    if wants_image and not img_list:
        raise PromptError(f"condition {condition!r} needs an image")
    if not wants_image and img_list:
        raise PromptError(f"condition {condition!r} must not carry an image")
    max_allowed = 2 if condition == "real" else 1
    if len(img_list) > max_allowed:
        raise PromptError(
            f"case {case_id}: condition {condition!r} allows at most {max_allowed} image(s), "
            f"got {len(img_list)}"
        )
    if condition == "donor" and (donor_case_id is None or donor_pass is None):
        raise PromptError("a donor row needs donor_case_id and donor_pass")
    if condition == "medoid" and medoid_id is None:
        raise PromptError("a medoid row needs medoid_id")
    text = user_text(findings, condition)
    if "indication:" in text.lower():
        raise PromptError(f"case {case_id}: an Indication line reached the prompt (D-041)")
    target = model_input_text(impression)
    if IM_END in target:
        raise PromptError(f"case {case_id}: the target already contains {IM_END}")
    if flags is not None and findings is not None:
        if target and target in model_input_text(findings):  # exact, as F8 words it
            flags.impression_in_prompt += 1
        if "impression:" in findings.lower():
            flags.impression_header_in_findings += 1
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_TEXT},
            {"role": "user", "content": text},
        ],
        "completion": [{"role": "assistant", "content": target}],
        "images": img_list if wants_image else [],
        "case_id": case_id,
        "input_condition": condition,
        "donor_case_id": donor_case_id,
        "donor_pass": donor_pass,
        "medoid_id": medoid_id,
    }


def check_rows(rows: Sequence[Mapping[str, Any]], *, views: str = cohort.VIEWS) -> None:
    """The dataset-schema assert before the trainer (TRL read, guard 3; spec F10, F11).

    Under ``frontal_only`` (D-251), every row has 0 or 1 image and all rows in a run share the
    same count. Under ``frontal_plus_lateral_optional`` (A27, D-252), an image run may mix 1-image
    (frontal-only) and 2-image (frontal + lateral) rows, while still forbidding mixing 0-image
    rows with image rows.
    """
    if views not in cohort.VALID_VIEWS:
        raise PromptError(f"unknown data.views {views!r}; allowed {cohort.VALID_VIEWS}")
    two_view = views == cohort.VIEWS_TWO_VIEW
    allowed_k = (0, 1, 2) if two_view else (0, 1)
    n_images: int | None = None
    has_images: bool | None = None
    for r in rows:
        extra = set(r) - ROW_COLUMNS
        if extra:
            raise PromptError(f"unexpected columns {sorted(extra)} (no messages/text/image)")
        prompt, completion = r["prompt"], r["completion"]
        if prompt[-1]["role"] != "user" or prompt[0]["role"] != "system":
            raise PromptError("prompt must be [system, user]")
        for m in [*prompt, *completion]:
            if not isinstance(m["content"], str):
                raise PromptError("every content must be a plain string")
            if any(k not in ("role", "content") for k in m):
                raise PromptError(f"message has extra keys {sorted(m)}")
        if IM_END in completion[0]["content"]:
            raise PromptError(f"the completion contains {IM_END}")
        k = len(r["images"])
        if k not in allowed_k:
            raise PromptError(f"{k} images in one row (views={views!r})")
        if two_view:
            row_has = k > 0
            if has_images is None:
                has_images = row_has
            elif row_has != has_images:
                raise PromptError("rows of one run mix image and no-image rows")
        else:
            if n_images is None:
                n_images = k
            elif k != n_images:
                raise PromptError("rows of one run mix image and no-image rows")
        if prompt[0]["content"] != SYSTEM_TEXT:
            raise PromptError("system text differs from D-116's constant")
