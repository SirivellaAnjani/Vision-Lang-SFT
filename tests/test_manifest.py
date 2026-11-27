"""Manifest: written first, no secrets, diff and re-run detection (M0 spec §2.3, M1-M6; D-094)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from conftest import REPO, leaf, minimal_arm, minimal_base
from vlsft.config import load_config
from vlsft.manifest import (
    MANIFEST_FILES,
    diff_manifests,
    finalize_manifest,
    runs_to_rerun,
    setup_job_logging,
    write_manifest,
)
from vlsft.runs import create_job_folder

FAKE_KEY = "wandb_v1_" + "Zq9" * 26  # an 86-character fake, never a real key


def _job(tmp_path: Path, name: str, cfg) -> Path:
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    folder = create_job_folder(runs, name)
    write_manifest(
        folder,
        cfg,
        run_id=name,
        repo=REPO,
        run_seed=9000,
        inputs_sha256={"data/x.parquet": "0" * 64},
        determinism="set_seed",
    )
    return folder


def test_manifest_files_written(write_cfg, tmp_path: Path) -> None:
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    folder = _job(tmp_path, "pilot-train-Bt-s9000-x-20261123-141502-aaaaaa", cfg)
    for name in MANIFEST_FILES:
        assert (folder / name).is_file(), name
    assert "thresholds.p4_max" in (folder / "placeholders.md").read_text(encoding="utf-8")
    assert "commit:" in (folder / "code.txt").read_text(encoding="utf-8")


def test_extra_meta_lands_in_run_meta_and_never_replaces_a_key(write_cfg, tmp_path: Path) -> None:
    import json

    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    runs = tmp_path / "runs"
    runs.mkdir()
    kw = {"repo": REPO, "run_seed": 9000, "inputs_sha256": {}, "determinism": "set_seed"}
    name = "pilot-nll-A1-s9000-V-noimg-x-20261127-141502-aaaaaa"
    folder = create_job_folder(runs, name)
    write_manifest(folder, cfg, run_id=name, extra_meta={"input_condition": "no_image"}, **kw)
    meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["input_condition"] == "no_image" and meta["run_id"] == name
    other = create_job_folder(runs, name.replace("141502", "141503"))
    with pytest.raises(ValueError, match="parent_run"):
        write_manifest(other, cfg, run_id=other.name, extra_meta={"parent_run": "x"}, **kw)


def test_no_secret_reaches_the_job_folder(
    write_cfg, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", FAKE_KEY)
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    folder = _job(tmp_path, "pilot-train-Bt-s9000-x-20261123-141502-bbbbbb", cfg)
    handler = setup_job_logging(folder)
    try:
        logging.getLogger("vlsft.test").warning("a careless line: key=%s", FAKE_KEY)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    finalize_manifest(folder, cfg)
    for path in folder.iterdir():
        assert FAKE_KEY not in path.read_text(encoding="utf-8"), path.name
    assert "[REDACTED]" in (folder / "log.txt").read_text(encoding="utf-8")


def test_diff_and_rerun(write_cfg, tmp_path: Path) -> None:
    base = minimal_base()
    cfg_a = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    cfg_a.get("thresholds.p4_max")
    a = _job(tmp_path, "pilot-p4-Bt-s9000-x-20261123-141502-aaaaaa", cfg_a)
    finalize_manifest(a, cfg_a)

    base["thresholds"]["p4_max"] = leaf(0.4, "candidate")
    cfg_b = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    b = _job(tmp_path, "pilot-p4-Bt-s9000-x-20261123-141503-bbbbbb", cfg_b)
    finalize_manifest(b, cfg_b)

    cfg_c = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    cfg_c.get("plain")
    c = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141504-cccccc", cfg_c)
    finalize_manifest(c, cfg_c)

    changed = diff_manifests(a, b)
    assert changed == ["thresholds.p4_max"]
    assert runs_to_rerun(changed, [a, c]) == [a]
