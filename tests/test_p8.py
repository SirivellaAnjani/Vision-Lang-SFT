"""P8 driver pieces that can't run on the laptop end to end (vlsft.p8; track m6). Light."""

from __future__ import annotations

from pathlib import Path

import pytest

from vlsft import p8


def test_checkpoint_is_the_best_half_epoch_and_must_exist() -> None:
    saved = ["checkpoint-60", "checkpoint-120", "checkpoint-180"]
    assert p8.checkpoint_name(1.0, 120, saved) == "checkpoint-120"
    assert p8.checkpoint_name(1.5, 120, saved) == "checkpoint-180"
    with pytest.raises(p8.P8Error, match="not among"):
        p8.checkpoint_name(2.0, 120, saved)
    with pytest.raises(p8.P8Error, match="whole step"):
        p8.checkpoint_name(0.3, 7, saved)


def test_four_v_passes_two_seeds_two_conditions() -> None:
    models = [
        {"seed": 9000, "train_run": "t9", "checkpoint": "checkpoint-120"},
        {"seed": 8000, "train_run": "t8", "checkpoint": "checkpoint-60"},
    ]
    cmds = p8.gen_cmds(models, Path("/srv"))
    assert [(s, w) for s, _, w in cmds] == [
        (9000, "gen s9000 real"),
        (9000, "gen s9000 no_image"),
        (8000, "gen s8000 real"),
        (8000, "gen s8000 no_image"),
    ]
    assert all("--slice" in c and "V" in c for _, c, _ in cmds)
    assert "checkpoint-60" in cmds[2][1]


def test_report_shows_the_split_and_a_stop() -> None:
    rec = {
        "p7": "p7x",
        "models": [
            {"seed": 9000, "train_run": "t9", "checkpoint": "checkpoint-120", "best_epoch": 1.0}
        ],
        "gens": ["g1", "g2"],
        "s1_result": {
            "split": "70/10/20",
            "final": False,
            "counted": {"rougeL_f1": True},
            "per_metric": {
                "rougeL_f1": {
                    "n70": {"M": {"power_p10": 0.9}, "K": {"reachable": True}},
                    "n60": {"M": {"power_p10": 0.95}, "K": {"reachable": True}},
                }
            },
        },
    }
    text = p8.report(rec)
    assert "Split by rule S-1: 70/10/20" in text and "`g1`, `g2`" in text
    assert "STOPPED" in p8.report({"p7": "x", "error": "P8Error: boom"})
