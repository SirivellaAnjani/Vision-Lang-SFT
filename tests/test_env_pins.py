"""The training environment has the decided pins (D-036, D-074, plan v6.9). CI and server."""

from importlib.metadata import version

import pytest

pytestmark = pytest.mark.train_env

PINS = {
    "transformers": "4.57.6",
    "trl": "0.25.0",
    "peft": "0.17.1",
    "accelerate": "1.10.1",
}


@pytest.mark.parametrize(("dist", "expected"), sorted(PINS.items()))
def test_library_pins(dist: str, expected: str) -> None:
    assert version(dist) == expected


def test_torch_is_cu126_build() -> None:
    import torch
    import torchvision

    assert torch.__version__ == "2.8.0+cu126"
    assert torch.version.cuda == "12.6"
    assert torchvision.__version__ == "0.23.0+cu126"


def test_wandb_new_enough_for_86_char_key() -> None:
    major, minor, patch = (int(p) for p in version("wandb").split(".")[:3])
    assert (major, minor, patch) >= (0, 22, 3)
