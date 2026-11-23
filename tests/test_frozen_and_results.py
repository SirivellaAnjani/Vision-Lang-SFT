"""Frozen inputs, model hashes (spec §2.10), the laptop results check and push_results.sh (§2.8)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO
from vlsft.check_results import check_folder
from vlsft.frozen import (
    HashMismatchError,
    freeze,
    load_frozen,
    sha256_file,
    verify_model,
    write_model_sha256,
)
from vlsft.manifest import FINAL_FILES, MANIFEST_FILES


def _run_folder(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "pilot-prep-Bt-s42-split-20261123-141502-aaaaaa"
    run.mkdir(parents=True)
    (run / "split.csv").write_text("case_id,slice\nCXR1,R\n", encoding="utf-8")
    (run / "notes.txt").write_text("not frozen\n", encoding="utf-8")
    return run


def test_freeze_and_load(tmp_path: Path) -> None:
    run = _run_folder(tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    folder, pin = freeze(
        run_folder=run, files=["split.csv"], processed_root=processed, name="split", version=1
    )
    assert (folder / "SOURCE").read_text(encoding="utf-8").strip() == run.name
    assert load_frozen(processed, "split", 1, pin) == folder
    with pytest.raises(FileExistsError):
        freeze(
            run_folder=run, files=["split.csv"], processed_root=processed, name="split", version=1
        )
    (folder / "split.csv").write_text("case_id,slice\nCXR1,T\n", encoding="utf-8")
    with pytest.raises(HashMismatchError):
        load_frozen(processed, "split", 1, pin)


def test_model_hashes(tmp_path: Path) -> None:
    model = tmp_path / "models" / "tiny"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"\x00" * 128)
    sha = tmp_path / "models" / "tiny.sha256"
    with pytest.raises(HashMismatchError):
        write_model_sha256(model, sha, expected={"model.safetensors": "f" * 64})
    write_model_sha256(model, sha, expected={"model.safetensors": sha256_file(weights)})
    verify_model(model, sha)
    weights.write_bytes(b"\x01" * 128)
    with pytest.raises(HashMismatchError):
        verify_model(model, sha)


def _pushed_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "results" / "runs" / "r1"
    folder.mkdir(parents=True)
    for name in (*MANIFEST_FILES, *FINAL_FILES, "STATUS"):
        (folder / name).write_text(name + "\n", encoding="utf-8")
    lines = "".join(
        f"{sha256_file(folder / n)}  {n}\n" for n in sorted(p.name for p in folder.iterdir())
    )
    (folder / "SHA256SUMS").write_text(lines, encoding="utf-8")
    return folder


def test_laptop_check_clean_and_tampered(tmp_path: Path) -> None:
    folder = _pushed_folder(tmp_path)
    assert check_folder(folder) == []
    (folder / "env.txt").write_text("changed\n", encoding="utf-8")
    assert any("mismatch" in p for p in check_folder(folder))


# --- push_results.sh (needs bash, GNU stat and sha256sum: Linux CI and the server) ---

needs_linux = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bash") is None, reason="push_results.sh runs on Linux"
)
SCRIPT = REPO / "scripts" / "push_results.sh"
IGNORES = "checkpoints/\nsecrets/\nid_ecdsa*\n*_deploy\n.netrc\ndata/\n"
RUN_ID = "pilot-p4-Bt-s9000-x-20261123-141502-aaaaaa"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _server(tmp_path: Path, ignores: str = IGNORES, attributes: bool = True) -> Path:
    root = tmp_path / "server"
    run = root / "runs" / RUN_ID
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "adapter.safetensors").write_bytes(b"x")
    for name in ("config.resolved.yaml", "STATUS", "metrics.jsonl", "p4_summary.txt", "secret.env"):
        (run / name).write_text("done\n" if name == "STATUS" else name + "\n", encoding="utf-8")
    results = root / "results"
    results.mkdir()
    _git(results, "init", "-q")
    _git(results, "config", "user.email", "test@example.invalid")
    _git(results, "config", "user.name", "test")
    (results / ".gitignore").write_text(ignores, encoding="utf-8")
    if attributes:
        (results / ".gitattributes").write_text("* -text\n", encoding="utf-8")
    _git(results, "add", ".")
    _git(results, "commit", "-q", "-m", "init")
    return root


def _push(root: Path) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "DLPROJECT_ROOT": str(root), "PUSH_RESULTS_SKIP_PUSH": "1"}
    return subprocess.run(["bash", str(SCRIPT), RUN_ID], env=env, capture_output=True, text=True)


@needs_linux
def test_push_copies_only_the_allow_list(tmp_path: Path) -> None:
    root = _server(tmp_path)
    out = _push(root)
    assert out.returncode == 0, out.stderr
    dest = root / "results" / "runs" / RUN_ID
    assert sorted(p.name for p in dest.iterdir()) == [
        "SHA256SUMS",
        "STATUS",
        "config.resolved.yaml",
        "metrics.jsonl",
        "p4_summary.txt",
    ]
    expected = [*MANIFEST_FILES, *FINAL_FILES]
    assert check_folder(dest) == [f"missing {n}" for n in expected if n != "config.resolved.yaml"]
    again = _push(root)
    assert again.returncode != 0 and "already pushed" in again.stderr


@needs_linux
def test_push_takes_p0_files_but_never_text_or_images(tmp_path: Path) -> None:
    """P0's counts and pair list travel; references, sheet and thumbnails never do (D-143 P-5)."""
    root = _server(tmp_path)
    run = root / "runs" / RUN_ID
    travel = ("near_dup_pairs.csv", "funnel.json", "stop_check.json", "P0A_SHA256SUMS")
    stay = ("references.jsonl", "near_dup_sheet.html", "thumbs64.npy", "split.csv")
    for name in (*travel, *stay):
        (run / name).write_text(name + "\n", encoding="utf-8")
    out = _push(root)
    assert out.returncode == 0, out.stderr
    names = {p.name for p in (root / "results" / "runs" / RUN_ID).iterdir()}
    assert set(travel) <= names
    assert names.isdisjoint(stay)


@needs_linux
def test_push_takes_m3m4_and_pcheck_files_but_not_the_rendered_prompt(tmp_path: Path) -> None:
    """Track m3m4: summaries, per-case NLL and P-check results travel; prompt text never does."""
    root = _server(tmp_path)
    run = root / "runs" / RUN_ID
    travel = (
        "train_meta.json",
        "train_summary.json",
        "gen_summary.json",
        "nll.csv",
        "nll_summary.json",
        "p4_result.json",
        "p5judge_result.json",
        "generations.jsonl",
    )
    stay = ("p1_rendered_prompt.txt", "train_cases.csv")
    for name in (*travel, *stay):
        (run / name).write_text(name + "\n", encoding="utf-8")
    out = _push(root)
    assert out.returncode == 0, out.stderr
    names = {p.name for p in (root / "results" / "runs" / RUN_ID).iterdir()}
    assert set(travel) <= names
    assert names.isdisjoint(stay)


@needs_linux
def test_push_refuses_big_files_and_missing_ignores(tmp_path: Path) -> None:
    root = _server(tmp_path, ignores="checkpoints/\nsecrets/\n")
    out = _push(root)
    assert out.returncode != 0 and "lacks" in out.stderr
    root2 = _server(tmp_path / "two")
    with (root2 / "runs" / RUN_ID / "metrics.jsonl").open("wb") as fh:
        fh.truncate(51 * 1024 * 1024)
    out2 = _push(root2)
    assert out2.returncode != 0 and "over 50 MiB" in out2.stderr


@needs_linux
def test_push_refuses_a_running_job(tmp_path: Path) -> None:
    root = _server(tmp_path)
    (root / "runs" / RUN_ID / "STATUS").write_text("running\n", encoding="utf-8")
    out = _push(root)
    assert out.returncode != 0 and "still running" in out.stderr


@needs_linux
def test_push_refuses_without_gitattributes(tmp_path: Path) -> None:
    out = _push(_server(tmp_path, attributes=False))
    assert out.returncode != 0 and "gitattributes" in out.stderr


@needs_linux
def test_failed_commit_leaves_no_half_made_folder(tmp_path: Path) -> None:
    root = _server(tmp_path)
    hook = root / "results" / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    out = _push(root)
    assert out.returncode != 0
    assert not (root / "results" / "runs" / RUN_ID).exists()
    hook.unlink()
    assert _push(root).returncode == 0


def test_freeze_command_line(tmp_path, capsys) -> None:
    """M1 spec §1.2: ``python -m vlsft.frozen freeze …`` prints the folder and its pin."""
    from vlsft import frozen as F

    run = tmp_path / "runs" / "pilot-prep-A1-s42-p0b-20261123-000000-abcdef"
    run.mkdir(parents=True)
    (run / "split.csv").write_text("uid\n1\n", encoding="utf-8")
    (run / "STATUS").write_text("done\n", encoding="utf-8")
    processed = tmp_path / "processed"
    processed.mkdir()
    args = ["freeze", "--run", str(run), "--name", "split", "--version", "1"]
    assert F.main([*args, "--processed", str(processed), "split.csv"]) == 0
    pin = capsys.readouterr().out.strip().splitlines()[-1].split()[-1]
    chk = ["check", "--processed", str(processed), "--name", "split", "--version", "1"]
    assert F.main([*chk, "--sha256", pin]) == 0
