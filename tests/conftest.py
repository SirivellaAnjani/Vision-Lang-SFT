"""Shared test helpers: small config files written to a temporary folder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs"


def leaf(value: Any, status: str = "decided", decision: str | None = "D-001") -> dict[str, Any]:
    node: dict[str, Any] = {
        "value": value,
        "status": status,
        "source": "test",
        "proposed_by": "ours",
        "decides": "user",
        "needed_by": "P0",
    }
    if status == "decided" and decision is not None:
        node["decision"] = decision
    return node


def minimal_base() -> dict[str, Any]:
    """The smallest base config the loader accepts, with every seed set."""
    return {
        "run": {"stage": leaf("pilot")},
        "arm": {"label": leaf("???", "open"), "input_conditions": leaf("???", "open")},
        "adapter": {"family": leaf("lora", "spec")},
        "lora": {"use_dora": leaf(False)},
        "prompt": {"include_indication": leaf(False)},
        "passes": {"medoid": leaf(False)},
        "seeds": {
            "split": leaf(42),
            "main": leaf([1000, 2000, 3000, 4000, 5000]),
            "pilot": leaf([8000, 9000]),
            "donor_map": leaf(7001),
            "monitor_subset": leaf(7002),
            "bootstrap": leaf(7003),
            "permutation": leaf(7004),
            "positive_control": leaf(7005),
            "power_grid": leaf(7006),
            "n5_control": leaf(7007),
            "batchcheck": leaf(7008),
            "reading_set": leaf(7009),
            "ir_analysis": leaf(7010),
        },
        "thresholds": {"p4_max": leaf(0.5, "candidate")},
        "plain": 3,
    }


def minimal_arm(label: str = "Bt") -> dict[str, Any]:
    return {"arm": {"label": leaf(label), "input_conditions": leaf(["no_image"])}}


@pytest.fixture
def write_cfg(tmp_path: Path):
    """Write base and arm dicts to YAML files; return their paths."""

    def _write(base: dict[str, Any], arm: dict[str, Any]) -> tuple[Path, Path]:
        b, a = tmp_path / "base.yaml", tmp_path / "arm.yaml"
        b.write_text(yaml.safe_dump(base), encoding="utf-8")
        a.write_text(yaml.safe_dump(arm), encoding="utf-8")
        return b, a

    return _write


# ----- U4a test assets (track small-downloads P3; M1 spec §2.13 T3) -----
ASSETS_ENV = "VLSFT_TEST_ASSETS"
REQUIRE_ENV = "VLSFT_REQUIRE_TEST_ASSETS"
QWEN_3B = "Qwen2.5-VL-3B-Instruct-66285546"
TINY = "tiny-Qwen2_5_VLForConditionalGeneration-a2ae4f40"


@pytest.fixture
def hf_assets():
    """Return a function folder -> Path under $VLSFT_TEST_ASSETS.

    Skips when the variable is unset or the folder is missing; fails instead when
    VLSFT_REQUIRE_TEST_ASSETS=1 (CI), so a broken cache can't become a silent skip.
    """
    import os

    def _get(folder: str) -> Path:
        root = os.environ.get(ASSETS_ENV)
        required = os.environ.get(REQUIRE_ENV) == "1"
        path = Path(root) / folder if root else None
        if path is None or not path.is_dir():
            msg = f"test assets {folder!r} not found (set {ASSETS_ENV})"
            if required:
                pytest.fail(msg)
            pytest.skip(msg)
        return path

    return _get
