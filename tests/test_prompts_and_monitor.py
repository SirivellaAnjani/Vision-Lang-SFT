"""M1 spec §2.8 (monitor IDs) and §2.9 (F2 prompts and rows); D-041, D-113, D-116, D-162."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft import prompts as P
from vlsft.data import monitor as M

IMG = object()  # a stand-in for a PIL image; the builder never inspects it


def build(condition: str, arm_has_image: bool = True, **kw):
    args = {
        "case_id": 1,
        "findings": " Heart size normal.\n Lungs clear. ",
        "impression": "No acute disease.",
        "condition": condition,
        "arm_has_image": arm_has_image,
    }
    args.update(kw)
    return P.build_row(**args)


def test_constants_are_van_veen_byte_for_byte() -> None:
    assert P.SYSTEM_TEXT == (
        "you are a knowledgeable medical professional. summarize the radiology report "
        "findings into an impression with minimal text"
    )
    assert P.USER_TEMPLATE == "finding: {findings}\nimpression:"


@pytest.mark.parametrize(
    ("condition", "kw", "n_images", "text"),
    [
        ("real", {"image": IMG}, 1, "finding: Heart size normal. Lungs clear.\nimpression:"),
        ("no_image", {}, 0, "finding: Heart size normal. Lungs clear.\nimpression:"),
        ("donor", {"image": IMG, "donor_case_id": 9, "donor_pass": "opposite_label"}, 1, None),
        ("flipped", {"image": IMG}, 1, None),
        ("medoid", {"image": IMG, "medoid_id": 5}, 1, None),
        ("zero_shot", {"image": IMG}, 1, None),
        ("image_only", {"image": IMG}, 1, "impression:"),
    ],
)
def test_each_condition(condition, kw, n_images, text) -> None:
    r = build(condition, **kw)
    assert len(r["images"]) == n_images
    if text is not None:
        assert r["prompt"][1]["content"] == text
    assert r["completion"] == [{"role": "assistant", "content": "No acute disease."}]
    assert r["input_condition"] == condition


def test_arms_differ_only_by_the_image() -> None:
    a = build("real", image=IMG)
    b = build("no_image", arm_has_image=False)
    assert a["prompt"] == b["prompt"] and a["completion"] == b["completion"]
    assert a["images"] == [IMG] and b["images"] == []


def test_bt_never_carries_an_image() -> None:
    with pytest.raises(P.PromptError, match="D-054"):
        build("real", arm_has_image=False, image=IMG)
    with pytest.raises(P.PromptError):
        build("no_image", arm_has_image=False, image=IMG)


def test_guards() -> None:
    with pytest.raises(P.PromptError, match="system_override"):
        build("no_image", system_override="be brief")
    with pytest.raises(P.PromptError, match="include_indication"):
        build("no_image", include_indication=True)
    with pytest.raises(P.PromptError, match="Indication"):
        build("no_image", findings="Indication: chest pain. Lungs clear.")
    with pytest.raises(P.PromptError, match="im_end"):
        build("no_image", impression="No acute disease.<|im_end|>")
    with pytest.raises(P.PromptError, match="donor"):
        build("donor", image=IMG)
    with pytest.raises(P.PromptError, match="unknown"):
        build("blank")


def test_flags_are_counted_not_raised() -> None:
    f = P.Flags()
    build("no_image", findings="IMPRESSION: No acute disease. Lungs clear.", flags=f)
    assert f.impression_in_prompt == 1 and f.impression_header_in_findings == 1
    build("no_image", findings="no acute disease. Lungs clear.", flags=f)  # case differs
    assert f.impression_in_prompt == 1


def test_xxxx_and_case_are_kept() -> None:
    r = build("no_image", findings="No XXXX of effusion.", impression="Normal chest x-XXXX.")
    assert "No XXXX of effusion." in r["prompt"][1]["content"]
    assert r["completion"][0]["content"] == "Normal chest x-XXXX."


def test_check_rows() -> None:
    rows = [build("no_image", arm_has_image=False) for _ in range(3)]
    P.check_rows(rows)
    with pytest.raises(P.PromptError, match="mix"):
        P.check_rows([*rows, build("real", image=IMG)])
    bad = build("no_image") | {"messages": []}
    with pytest.raises(P.PromptError, match="unexpected"):
        P.check_rows([bad])
    struct = build("no_image")
    struct["prompt"][1]["content"] = [{"type": "text", "text": "x"}]
    with pytest.raises(P.PromptError, match="plain string"):
        P.check_rows([struct])


# ----- monitor (§2.8) -----


def test_monitor_draw_is_proportional_sorted_and_reproducible() -> None:
    v = list(range(300, 619))  # 319 V cases
    label = {u: (u % 3 != 0) for u in v}  # about 2/3 normal
    a = M.draw_monitor(v, label, np.random.default_rng(7002))
    b = M.draw_monitor(v, label, np.random.default_rng(7002))
    assert a == b == sorted(a) and len(a) == 64 and set(a) <= set(v)
    share = sum(label[u] for u in v) / len(v)
    assert sum(label[u] for u in a) == round(64 * share)


def test_monitor_errors_and_text() -> None:
    with pytest.raises(M.MonitorError):
        M.draw_monitor([1, 2], {1: True, 2: False}, np.random.default_rng(0))
    assert M.ids_text([3, 1]) == "uid\n1\n3\n"


# ----- golden render, laptop level (hf_light; spec F12) -----


@pytest.mark.hf_light
def test_golden_render_with_the_3b_tokenizer(hf_assets) -> None:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    import conftest

    tok = transformers.AutoTokenizer.from_pretrained(str(hf_assets(conftest.QWEN_3B)))
    row = build("real", image=IMG)
    # What TRL's prepare_multimodal_messages makes of a string prompt with one image:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": row["prompt"][0]["content"]}]},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": row["prompt"][1]["content"]}],
        },
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert prompt == (
        "<|im_start|>system\n" + P.SYSTEM_TEXT + "<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "finding: Heart size normal. Lungs clear.\nimpression:<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert "You are a helpful assistant." not in prompt
    full = tok.apply_chat_template(
        [*msgs, {"role": "assistant", "content": [{"type": "text", "text": "No acute disease."}]}],
        tokenize=False,
    )
    completion = full[len(prompt) :]
    assert completion == "No acute disease." + P.TARGET_SUFFIX  # D-162
    ids = tok(completion, add_special_tokens=False)["input_ids"]
    assert ids[-2:] == [151645, 198]
