"""F13: the golden collate test through TRL 0.25.0's own collator (M1 spec §2.9; D-084, D-162).

CI and server only (needs torch). Uses the pinned tiny Qwen2.5-VL's processor with the slow image
processor forced (D-084; the tiny repo saves a fast one, u4a §2.4).
"""

from __future__ import annotations

import copy

import pytest

from vlsft import prompts as P

pytestmark = pytest.mark.train_env

PAD_ID = 151655  # <|image_pad|>
IM_END_ID = 151645
NEWLINE_ID = 198


@pytest.fixture
def processor(request):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import conftest
    from vlsft.config import load_config

    cfg = load_config(
        conftest.CONFIGS / "base.yaml",
        conftest.CONFIGS / "arms" / "A1.yaml",
        stage="pilot",
        pilot=True,
    )
    path = str(request.getfixturevalue("hf_assets")(conftest.TINY))
    proc = transformers.AutoProcessor.from_pretrained(path)
    proc.image_processor = transformers.Qwen2VLImageProcessor.from_pretrained(
        path, min_pixels=cfg.get("processor.min_pixels"), max_pixels=cfg.get("processor.max_pixels")
    )  # D-083; the slow class (D-084)
    assert type(proc.image_processor).__name__ == "Qwen2VLImageProcessor"  # slow (D-084)
    assert type(proc.tokenizer).__name__ == "Qwen2TokenizerFast"
    return proc


@pytest.fixture
def collator(processor):
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    c = DataCollatorForVisionLanguageModeling(
        processor=processor, max_length=None, completion_only_loss=True
    )
    assert c.max_length is None and c.completion_only_loss is True
    return c


def image():
    from PIL import Image

    from fixtures import synth

    return Image.fromarray(synth.picture(3, (112, 84)), mode="L")


def rows(with_image: bool):
    kw = {"image": image()} if with_image else {}
    r = P.build_row(
        case_id=1,
        findings="Heart size normal. Lungs clear.",
        impression="No acute disease.",
        condition="real" if with_image else "no_image",
        arm_has_image=with_image,
        **kw,
    )
    return [{k: r[k] for k in ("prompt", "completion", "images")}]


@pytest.mark.parametrize("with_image", [True, False])
def test_supervised_tokens_are_the_bare_impression_im_end_newline(collator, processor, with_image):
    batch = collator(copy.deepcopy(rows(with_image)))
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    sup = ids[labels != -100].tolist()
    assert processor.tokenizer.decode(sup) == "No acute disease." + P.TARGET_SUFFIX  # D-162
    assert sup[-2:] == [IM_END_ID, NEWLINE_ID]
    assert PAD_ID not in sup
    if with_image:
        n_pads = int((ids == PAD_ID).sum())
        assert n_pads == int(batch["image_grid_thw"].prod(-1).sum()) // 4
    else:
        assert "pixel_values" not in batch or batch["pixel_values"] is None
        assert PAD_ID not in ids.tolist()


def test_processor_and_tokenizer_render_the_same_prompt(processor) -> None:
    r = rows(True)[0]
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": r["prompt"][0]["content"]}]},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": r["prompt"][1]["content"]}],
        },
    ]
    a = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    b = processor.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert a == b
    assert "<|vision_end|>finding: Heart size normal. Lungs clear.\nimpression:" in a


def test_pixel_limits_take_effect_on_a_full_size_frontal(processor) -> None:
    """Plan §7.3 P1 (D-083): a 2496 x 2048 frontal gives image_grid_thw [[1, 40, 48]]."""
    from PIL import Image

    img = Image.new("L", (2496, 2048), 128)
    out = processor.image_processor(images=[img], return_tensors="pt")
    assert out["image_grid_thw"].tolist() == [[1, 40, 48]]
