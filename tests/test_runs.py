"""Run and analysis IDs, job folders, STATUS (M0 spec §2.2, R1-R8; D-144)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import leaf, minimal_arm, minimal_base
from vlsft.config import load_config
from vlsft.runs import (
    RunIdError,
    build_analysis_id,
    build_run_id,
    create_job_folder,
    read_status,
    set_status,
    write_sources,
)

NOW = datetime(2026, 11, 23, 14, 15, 2, tzinfo=UTC)


def _id(**kw) -> str:
    args = {"phase": "pilot", "stage": "train", "arm": "Bt", "seed": 9000, "variant": "lr2e-4"}
    args.update(kw)
    return build_run_id(cfg6=args.pop("cfg6", "a3f91c"), now=NOW, **args)


def test_example_id_from_the_guide() -> None:
    assert _id() == "pilot-train-Bt-s9000-lr2e-4-20261123-141502-a3f91c"


def test_timestamps_are_utc() -> None:
    toronto = timezone(timedelta(hours=-5))
    local = datetime(2026, 11, 23, 9, 15, 2, tzinfo=toronto)
    assert build_run_id(
        phase="pilot", stage="train", arm="Bt", seed=9000, variant="x", cfg6="abcdef", now=local
    ).endswith("-20261123-141502-abcdef")
    naive = datetime(2026, 1, 1)
    with pytest.raises(RunIdError, match="timezone-aware"):
        build_run_id(
            phase="pilot", stage="train", arm="Bt", seed=1, variant="x", cfg6="abcdef", now=naive
        )


def test_too_long_id_raises() -> None:
    with pytest.raises(RunIdError, match="max 64"):
        _id(variant="a-very-long-variant-name-that-goes-on-and-on")


@pytest.mark.parametrize(
    "kw",
    [{"phase": "test"}, {"variant": "lr_2e-4"}, {"arm": "B t"}, {"cfg6": "ABCDEF"}, {"seed": -1}],
)
def test_bad_pieces_raise(kw) -> None:
    with pytest.raises(RunIdError):
        _id(**kw)


@pytest.mark.parametrize("phase", ["pilot", "fixes", "main", "run2", "ablA2", "ablA4a", "xprobe"])
def test_allowed_phases(phase: str) -> None:
    assert _id(phase=phase).startswith(phase + "-")


def test_same_second_launches_differing_only_in_lr_get_two_folders(
    write_cfg, tmp_path: Path
) -> None:
    base = minimal_base()
    base["optim"] = {"lr": leaf(2e-4, "candidate")}
    cfg_a = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    base["optim"]["lr"] = leaf(1e-4, "candidate")
    cfg_b = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    id_a = _id(variant="lr2e-4", cfg6=cfg_a.cfg6())
    id_b = _id(variant="lr1e-4", cfg6=cfg_b.cfg6())
    # Even with the same variant text, the config hash separates them.
    id_c = _id(variant="lr", cfg6=cfg_a.cfg6())
    id_d = _id(variant="lr", cfg6=cfg_b.cfg6())
    runs = tmp_path / "runs"
    runs.mkdir()
    for run_id in (id_a, id_b, id_c, id_d):
        create_job_folder(runs, run_id)
    assert len(list(runs.iterdir())) == 4


def test_repeats_r1_r2_get_two_folders(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    create_job_folder(runs, _id(variant="lr2e-4-r1"))
    create_job_folder(runs, _id(variant="lr2e-4-r2"))
    assert len(list(runs.iterdir())) == 2


def test_existing_folder_raises(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    create_job_folder(runs, _id())
    with pytest.raises(FileExistsError):
        create_job_folder(runs, _id())


def test_parent_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        create_job_folder(tmp_path / "runs", _id())


def test_status_transitions(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    folder = create_job_folder(runs, _id())
    assert read_status(folder) == "running"
    set_status(folder, "failed: out of memory at step 12")
    assert read_status(folder).startswith("failed: ")
    set_status(folder, "done")
    assert read_status(folder) == "done"
    with pytest.raises(ValueError, match="bad STATUS"):
        set_status(folder, "finished")


def test_analysis_id_and_sources(tmp_path: Path) -> None:
    analysis_id = build_analysis_id(phase="pilot", what="p7cmp", now=NOW)
    assert analysis_id == "pilot-p7cmp-20261123-141502"
    write_sources(tmp_path, ["b", "a", "a"])
    assert (tmp_path / "SOURCES").read_text(encoding="utf-8") == "a\nb\n"
    with pytest.raises(ValueError):
        write_sources(tmp_path, [])
