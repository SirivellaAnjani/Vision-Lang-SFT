"""Placeholder lists (spec §2.5) and the P-check summary (spec §2.9, C12)."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import CONFIGS, REPO, leaf, minimal_arm, minimal_base
from vlsft.config import MissingValueError, load_config
from vlsft.placeholders import render, repo_placeholders, union, write_run_placeholders
from vlsft.summary import (
    FAIL,
    PASS,
    PROVISIONAL,
    CheckResult,
    exit_code,
    render_summary,
    threshold_verdict,
)


def test_committed_placeholders_file_is_up_to_date() -> None:
    committed = (REPO / "PLACEHOLDERS.md").read_text(encoding="utf-8")
    assert committed == repo_placeholders(CONFIGS), (
        "run: python -m vlsft.placeholders --write PLACEHOLDERS.md"
    )


def test_missing_values_are_listed_as_missing(write_cfg) -> None:
    base = minimal_base()
    base["thresholds"]["grid"] = leaf("???", "open")
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    text = render(cfg, "t")
    assert "`thresholds.grid` | '???' | **missing** | P0" in text


def test_union_of_run_lists(write_cfg, tmp_path: Path) -> None:
    base = minimal_base()
    cfg_a = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    base["thresholds"]["other"] = leaf(1, "pending")
    cfg_b = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    texts = [
        write_run_placeholders(cfg_a, tmp_path / "a", "A").read_text(encoding="utf-8"),
        write_run_placeholders(cfg_b, tmp_path / "b", "B").read_text(encoding="utf-8"),
    ]
    assert union(texts) == ["thresholds.other", "thresholds.p4_max"]


def test_threshold_verdicts(write_cfg) -> None:
    base = minimal_base()
    base["thresholds"]["final"] = leaf(1.0)
    base["thresholds"]["gone"] = leaf("???", "open")
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    assert threshold_verdict(cfg, "thresholds.final", passed=True) == PASS
    assert threshold_verdict(cfg, "thresholds.p4_max", passed=True) == PROVISIONAL
    assert threshold_verdict(cfg, "thresholds.p4_max", passed=False) == FAIL
    with pytest.raises(MissingValueError):
        threshold_verdict(cfg, "thresholds.gone", passed=True)


def test_summary_block_and_exit_code() -> None:
    results = [CheckResult("P4", "Bt", PASS), CheckResult("P5", "Bt", PROVISIONAL, "loss 0.02")]
    text = render_summary("pilot-p4-Bt-s9000-x-20261123-141502-aaaaaa", results)
    assert text.splitlines() == [
        "=== P-check summary ===",
        "P4 Bt PASS",
        "P5 Bt PASS (provisional threshold) | loss 0.02",
        "run: pilot-p4-Bt-s9000-x-20261123-141502-aaaaaa",
    ]
    assert exit_code(results) == 0
    assert exit_code([*results, CheckResult("P6", "Bt", FAIL)]) == 1
    assert exit_code([]) == 1
