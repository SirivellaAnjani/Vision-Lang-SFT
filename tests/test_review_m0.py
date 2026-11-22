"""Regression tests for the S4 review of M0 (research/code_reviews/M0.md, findings M-1 to m-14)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from conftest import REPO, leaf, minimal_arm, minimal_base
from vlsft.config import ConfigError, load_config
from vlsft.frozen import freeze
from vlsft.manifest import (
    diff_manifests,
    finalize_manifest,
    redact,
    runs_to_rerun,
    setup_job_logging,
    write_manifest,
)
from vlsft.paths import parse_tree_block
from vlsft.runs import RunIdError, check_phase_matches_stage, create_job_folder, set_status
from vlsft.schema import SchemaError, write_generations
from vlsft.seeds import stream

FAKE_KEY = "wandb_v1_" + "Qx7" * 26


def _cfg(write_cfg, base=None):
    return load_config(*write_cfg(base or minimal_base(), minimal_arm()), stage="pilot", pilot=True)


def _job(tmp_path: Path, name: str, cfg) -> Path:
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    folder = create_job_folder(runs, name)
    write_manifest(
        folder, cfg, run_id=name, repo=REPO, run_seed=9000, inputs_sha256={}, determinism="set_seed"
    )
    return folder


# M-1: tracebacks, and a key set after logging starts, are redacted.
def test_traceback_and_late_key_are_redacted(
    write_cfg, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa", _cfg(write_cfg))
    handler = setup_job_logging(folder)
    try:
        monkeypatch.setenv("WANDB_API_KEY", FAKE_KEY)  # set after the handler exists
        try:
            raise RuntimeError(f"login failed for {FAKE_KEY}")
        except RuntimeError:
            logging.getLogger("vlsft.test").exception("wandb error")
        # A bad format string must not raise into the caller (m-4). Call our handler directly:
        # pytest's own capture handler re-raises logging errors on purpose.
        bad = logging.LogRecord("vlsft.test", logging.WARNING, __file__, 1, "x %s %s", (1,), None)
        handler.handle(bad)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    text = (folder / "log.txt").read_text(encoding="utf-8")
    assert FAKE_KEY not in text
    assert "Traceback" in text and "[REDACTED]" in text


def test_key_assignment_pattern_is_redacted_without_the_env_var() -> None:
    assert redact("WANDB_API_KEY=abc123def") == "WANDB_API_KEY=[REDACTED]"
    sha = "0" * 64
    assert redact(f"sha256 {sha}") == f"sha256 {sha}"  # hashes stay readable


# M-3: no commit hash, no manifest.
def test_manifest_needs_a_commit(write_cfg, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    folder = create_job_folder(runs, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa")
    with pytest.raises(RuntimeError, match="git"):
        write_manifest(
            folder,
            _cfg(write_cfg),
            run_id=folder.name,
            repo=tmp_path,  # not a git repo
            run_seed=9000,
            inputs_sha256={},
            determinism="set_seed",
        )


def test_committed_manifest_records_a_40_hex_commit(write_cfg, tmp_path: Path) -> None:
    folder = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa", _cfg(write_cfg))
    first = (folder / "code.txt").read_text(encoding="utf-8").splitlines()[0]
    assert len(first.removeprefix("commit: ")) == 40


# M-4: duplicate keys raise; 2e-4 is a float.
def test_duplicate_yaml_key_raises(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(minimal_base()) + "plain: 4\n", encoding="utf-8")
    arm = tmp_path / "arm.yaml"
    arm.write_text(yaml.safe_dump(minimal_arm()), encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key 'plain'"):
        load_config(base, arm, stage="pilot", pilot=True)


def test_exponent_without_dot_is_a_float(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    text = yaml.safe_dump(minimal_base()).replace("plain: 3", "plain: 2e-4")
    base.write_text(text, encoding="utf-8")
    arm = tmp_path / "arm.yaml"
    arm.write_text(yaml.safe_dump(minimal_arm()), encoding="utf-8")
    cfg = load_config(base, arm, stage="pilot", pilot=True)
    assert cfg.get("plain") == pytest.approx(2e-4)


# M-5: seeds read by the manifest aren't "read" by the job; failed and unfinished runs.
def test_manifest_does_not_mark_every_seed_read(write_cfg, tmp_path: Path) -> None:
    cfg = _cfg(write_cfg)
    folder = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa", cfg)
    assert not any(k.startswith("seeds.") for k in cfg.keys_read)
    stream(cfg, "donor_map", "same_label")
    finalize_manifest(folder, cfg)
    assert "seeds.donor_map" in cfg.keys_read
    assert '"same_label"' in (folder / "seed_uses.json").read_text(encoding="utf-8")


def test_rerun_skips_failed_and_lists_unfinished(write_cfg, tmp_path: Path) -> None:
    cfg = _cfg(write_cfg)
    cfg.get("plain")
    done = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa", cfg)
    finalize_manifest(done, cfg)
    set_status(done, "done")
    failed = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141503-bbbbbb", cfg)
    set_status(failed, "failed: oom")
    unfinished = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141504-cccccc", cfg)
    (unfinished / "keys_read.json").unlink()
    assert runs_to_rerun(["plain"], [done, failed, unfinished]) == [done, unfinished]


def test_label_only_change_is_not_a_value_change(write_cfg, tmp_path: Path) -> None:
    a = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141502-aaaaaa", _cfg(write_cfg))
    base = minimal_base()
    base["thresholds"]["p4_max"]["source"] = "a better citation"
    b = _job(tmp_path, "pilot-p1-Bt-s9000-x-20261123-141503-bbbbbb", _cfg(write_cfg, base))
    assert diff_manifests(a, b) == []


# m-6: callers get copies.
def test_get_returns_a_copy(write_cfg) -> None:
    cfg = _cfg(write_cfg)
    before = cfg.cfg6()
    cfg.get("seeds.main").pop()
    assert cfg.cfg6() == before


# m-8: a bad row leaves no partial file.
def test_bad_row_leaves_no_file(tmp_path: Path) -> None:
    path = tmp_path / "generations.jsonl"
    with pytest.raises(SchemaError, match="row 0"):
        write_generations(path, [{"schema_version": 1}])
    assert not path.exists()


# m-9: freeze checks its inputs before the version folder exists.
def test_freeze_checks_before_creating(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    processed = tmp_path / "processed"
    processed.mkdir()
    with pytest.raises(FileNotFoundError):
        freeze(
            run_folder=run, files=["nope.csv"], processed_root=processed, name="split", version=1
        )
    with pytest.raises(ValueError, match="relative path"):
        freeze(run_folder=run, files=["../x"], processed_root=processed, name="split", version=1)
    assert not (processed / "split-v1").exists()


# m-10: phase vs stage.
@pytest.mark.parametrize(
    ("phase", "stage", "ok"),
    [
        ("pilot", "pilot", True),
        ("main", "pilot", False),
        ("ablA2", "ablation", True),
        ("ablA2", "main", False),
        ("xprobe", "main", True),
    ],
)
def test_phase_matches_stage(phase: str, stage: str, ok: bool) -> None:
    if ok:
        check_phase_matches_stage(phase, stage)
    else:
        with pytest.raises(RunIdError):
            check_phase_matches_stage(phase, stage)


# m-12: values stored twice must agree.
def test_derived_values_must_agree(write_cfg) -> None:
    base = minimal_base()
    base["lrcheck"] = {
        "ceiling_hit_deadline": leaf("2026-12-18"),
        "deadline_instant": leaf("2026-12-19T23:59:59-05:00"),
    }
    with pytest.raises(ConfigError, match="deadline_instant"):
        _cfg(write_cfg, base)


# m-13: a braced entry with children is refused, not mis-parsed.
def test_tree_parser_refuses_children_under_braces() -> None:
    text = "TREE-START\n├── envs/{train,score}/\n│   └── bin/\nTREE-END\n"
    with pytest.raises(ValueError, match="children"):
        parse_tree_block(text)
