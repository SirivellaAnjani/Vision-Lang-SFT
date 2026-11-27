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
        (9000, "gen A1 s9000 real"),
        (9000, "gen A1 s9000 no_image"),
        (8000, "gen A1 s8000 real"),
        (8000, "gen A1 s8000 no_image"),
    ]
    assert all("--slice" in c and "V" in c for _, c, _ in cmds)
    assert "checkpoint-60" in cmds[2][1]


def test_report_shows_the_gates_and_the_fixed_split_and_a_stop() -> None:
    rec = {
        "p7": "p7x",
        "models": [
            {"seed": 9000, "train_run": "t9", "checkpoint": "checkpoint-120", "best_epoch": 1.0}
        ],
        "gens": ["g1", "g2"],
        "gates_result": {"empty_pass": True, "s4_fires": True, "cap_inspect": False},
    }
    text = p8.report(rec)
    assert "60/10/30, fixed by D-196" in text and "`g1`, `g2`" in text
    assert "S4 FIRES" in text and "rule S-1" not in text.replace("no S-1", "")
    assert "STOPPED" in p8.report({"p7": "x", "error": "P8Error: boom"})


def test_cli_no_longer_takes_s1_inputs() -> None:
    import contextlib
    import io

    with pytest.raises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
        p8.main(["--p7", "x", "--grid", "g"])


def test_bt_adds_one_pass_in_its_trained_condition() -> None:
    models = [
        {
            "arm": "A1",
            "conditions": ("real", "no_image"),
            "seed": 9000,
            "train_run": "a9",
            "checkpoint": "checkpoint-120",
        },
        {
            "arm": "Bt",
            "conditions": ("no_image",),
            "seed": 9000,
            "train_run": "b9",
            "checkpoint": "checkpoint-240",
        },
    ]
    cmds = p8.gen_cmds(models, Path("/srv"))
    assert [w for _, _, w in cmds] == [
        "gen A1 s9000 real",
        "gen A1 s9000 no_image",
        "gen Bt s9000 no_image",
    ]
    assert "checkpoint-240" in cmds[2][1]


def test_report_names_the_gated_arms() -> None:
    gates = {"empty_pass": True, "s4_fires": False, "cap_inspect": False}
    with_bt = p8.report(
        {
            "p7": "x",
            "gates_result": {**gates, "gated_arms": ["A1", "Bt"]},
            "bt_models": [
                {"seed": 9000, "train_run": "b9", "checkpoint": "checkpoint-240", "best_epoch": 2.0}
            ],
        }
    )
    assert "Gated arms: A1, Bt" in with_bt and "Bt (gate only) seed 9000" in with_bt
    without = p8.report({"p7": "x", "gates_result": {**gates, "gated_arms": ["A1"]}})
    assert "Bt's gate NOT read" in without


def test_cli_takes_bt_p7() -> None:
    import argparse

    seen = {}

    def fake_job(_cfg, _root, a: argparse.Namespace) -> int:
        seen["bt"] = a.bt_p7
        return 0

    import unittest.mock as um

    with um.patch.object(p8, "p8_job", fake_job):
        assert p8.main(["--p7", "x", "--bt-p7", "y", "--server-root", "/srv"]) == 0
    assert seen["bt"] == "y"
