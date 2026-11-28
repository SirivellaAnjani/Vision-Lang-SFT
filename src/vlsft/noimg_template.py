"""C-1 (D-240 item 3): the frozen no-image input template and its per-row check.

D-240 makes "a bug in the image-withheld input" mechanical: the input of every ``no_image`` row
must equal a golden token-ID template with that case's findings in the slot, and equal Bt's input
for the same case. This module holds the golden file's loader, the check, and the builder that
froze it (``configs/noimg_template-v1.json``) from the code at GitHub ``main`` ``1eb037e``
(``vlsft.prompts``, D-116; the Qwen chat template of the pinned processor, revision ``66285546``).

The template, as text: ``PREFIX + model_input_text(findings) + SUFFIX``, where PREFIX ends with
``finding: `` and SUFFIX starts with ``\\nimpression:``. As token IDs: the fixed start
(``prefix_ids``, through ``finding:``) and the fixed end (``suffix_ids``, from ``impression:``).
The space before the findings and the newline after them are part of the slot, not fixed tokens:
Qwen2's pre-tokenizer joins the space to the first findings word and can merge a final ``.`` with
the newline (``.Ċ``). Measured on 11 varied findings with the 3B and the tiny CI tokenizer
(DLProject ``planning/memory/short_term/tracks/noimg-template.md``).

A mismatch raises :class:`TemplateMismatch`, which stops the job (D-240: a bug is only a mismatch
with this template or a D-209 input-check failure, never judged from output quality).

Freezing again (a deliberate change only, a new ``-v<N+1>`` file): ``python -m vlsft.noimg_template
--write configs/noimg_template-v2.json --assets <U4a assets folder>`` with the laptop ``hf_light``
stack, then set ``GOLDEN_FILE`` / ``GOLDEN_SHA256`` here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from vlsft import prompts
from vlsft.data.text import model_input_text

REPO = Path(__file__).resolve().parents[2]
GOLDEN_NAME = "configs/noimg_template-v1.json"
GOLDEN_FILE = REPO / GOLDEN_NAME
# sha256 of the canonical JSON (sorted keys, no spaces, UTF-8), so line endings never matter.
GOLDEN_SHA256 = "87f60b00d64d0867f874d617e9ee483e9427eeb707449dbcea8490ad4f43ab3b"

PROCESSOR_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
PROCESSOR_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
PROCESSOR_FILES = (
    "chat_template.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
VISION_TOKENS = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
SENTINEL = "\x00FINDINGS\x00"
# Raw findings that model_input_text changes (spaces, a newline), so a change to it fails a test.
EXAMPLE_FINDINGS = "  Heart size normal.\n Lungs   clear. XXXX are intact. "


class TemplateMismatch(RuntimeError):
    """A no-image row's input differs from the frozen template (D-240 item 3)."""


@dataclass(frozen=True)
class Template:
    prefix_text: str
    suffix_text: str
    prefix_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]
    vision_ids: frozenset[int]


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def template_of(golden: Mapping[str, Any]) -> Template:
    return Template(
        prefix_text=golden["text"]["prefix"],
        suffix_text=golden["text"]["suffix"],
        prefix_ids=tuple(golden["prefix_ids"]),
        suffix_ids=tuple(golden["suffix_ids"]),
        vision_ids=frozenset(golden["vision_ids"].values()),
    )


def read_golden(path: Path | None = None, sha256: str | None = None) -> dict[str, Any]:
    """The golden file's content, after its hash check (a mismatch stops: a frozen input)."""
    path, sha256 = path or GOLDEN_FILE, sha256 or GOLDEN_SHA256
    golden = json.loads(Path(path).read_text(encoding="utf-8"))
    got = canonical_sha256(golden)
    if got != sha256:
        raise TemplateMismatch(f"{path}: canonical sha256 {got} != pinned {sha256}")
    return golden


@cache
def load() -> Template:
    return template_of(read_golden())


def golden_input_hash() -> dict[str, str]:
    """The manifest entry for a no-image job's ``inputs.sha256``."""
    read_golden()
    return {GOLDEN_NAME: GOLDEN_SHA256}


def expected_ids(tok: Any, tmpl: Template, findings: str) -> list[int]:
    text = tmpl.prefix_text + model_input_text(findings) + tmpl.suffix_text
    return list(tok(text, add_special_tokens=False)["input_ids"])


def check_ids(
    ids: Sequence[int],
    *,
    findings: str,
    tok: Any,
    tmpl: Template,
    bt_ids: Sequence[int] | None,
    case_id: Any,
) -> None:
    """Stop unless ``ids`` is the template with this case's findings, and equals Bt's input."""
    ids = [int(i) for i in ids]
    p, s = list(tmpl.prefix_ids), list(tmpl.suffix_ids)
    problems = []
    if len(ids) <= len(p) + len(s):
        problems.append(f"only {len(ids)} ids (fixed start + end alone are {len(p) + len(s)})")
    if ids[: len(p)] != p:
        problems.append("the fixed start differs (system text, chat markers or 'finding:')")
    if ids[-len(s) :] != s:
        problems.append("the fixed end differs ('impression:' or the chat markers)")
    stray = sorted(tmpl.vision_ids & set(ids))
    if stray:
        problems.append(f"vision token ids {stray} in a no-image input")
    if ids != expected_ids(tok, tmpl, findings):
        problems.append("ids differ from the template with this case's findings in the slot")
    if bt_ids is not None and ids != [int(i) for i in bt_ids]:
        problems.append("ids differ from Bt's input for the same case")
    if problems:
        raise TemplateMismatch(f"case {case_id}: " + "; ".join(problems) + f" ({GOLDEN_NAME})")


# ----- freezing (laptop, hf_light stack; not used by jobs) -----


def trl_messages(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What TRL 0.25's ``prepare_multimodal_messages`` makes of a no-image string prompt."""
    return [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in row["prompt"]
    ]


def render_no_image(tok: Any, chat_template: str, findings: str) -> str:
    row = prompts.build_row(
        case_id=0,
        findings=findings,
        impression="x",
        condition="no_image",
        arm_has_image=False,
    )
    return tok.apply_chat_template(
        trl_messages(row), tokenize=False, add_generation_prompt=True, chat_template=chat_template
    )


def build_golden(tok: Any, chat_template: str, files_sha256: Mapping[str, str]) -> dict[str, Any]:
    """The golden content from the pinned tokenizer and today's ``vlsft.prompts``."""
    whole = render_no_image(tok, chat_template, "SLOT")
    head, tail = whole.split("SLOT")
    if not head.endswith(" ") or not tail.startswith("\n"):
        raise TemplateMismatch(f"unexpected slot edges {head[-3:]!r} / {tail[:3]!r}")
    enc = tok(head[:-1], add_special_tokens=False)["input_ids"]
    end = tok(tail[1:], add_special_tokens=False)["input_ids"]
    vision = {t: tok.convert_tokens_to_ids(t) for t in VISION_TOKENS}
    example_text = render_no_image(tok, chat_template, EXAMPLE_FINDINGS)
    return {
        "name": "noimg_template",
        "version": 1,
        "decision": "D-240 item 3 (C-1): the frozen no-image input",
        "frozen_from": (
            "vlsft.prompts (D-116) at GitHub main 1eb037e; the processor's chat template"
        ),
        "processor": {
            "repo": PROCESSOR_REPO,
            "revision": PROCESSOR_REVISION,
            "files_sha256": dict(sorted(files_sha256.items())),
        },
        "slot": "' ' + model_input_text(findings) + '\\n' (not fixed tokens; see the module doc)",
        "text": {"prefix": head, "suffix": tail},
        "prefix_ids": enc,
        "suffix_ids": end,
        "vision_ids": vision,
        "example": {
            "findings_raw": EXAMPLE_FINDINGS,
            "rendered": example_text,
            "input_ids": tok(example_text, add_special_tokens=False)["input_ids"],
        },
    }


def asset_golden(assets: Path) -> dict[str, Any]:
    """Build from the U4a asset folder of the pinned revision (hashes from its manifest)."""
    from transformers import AutoTokenizer

    manifest = json.loads((REPO / "tests" / "assets" / "hf_test_assets.json").read_text("utf-8"))
    (repo,) = [r for r in manifest["repos"] if r["revision"] == PROCESSOR_REVISION]
    folder = assets / repo["folder"]
    sha = {f["path"]: f["sha256"] for f in repo["files"] if f["path"] in PROCESSOR_FILES}
    for name, want in sha.items():
        got = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if got != want:
            raise TemplateMismatch(f"{folder / name}: sha256 {got} != {want}")
    ct = json.loads((folder / "chat_template.json").read_text("utf-8"))["chat_template"]
    return build_golden(AutoTokenizer.from_pretrained(str(folder)), ct, sha)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.noimg_template", description=__doc__)
    p.add_argument("--write", type=Path, required=True, help="the new golden file (must not exist)")
    p.add_argument("--assets", type=Path, required=True, help="the U4a test-assets folder")
    a = p.parse_args(argv)
    golden = asset_golden(a.assets)
    with a.write.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.write}: canonical sha256 {canonical_sha256(golden)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
