"""Code pin (track p7-glue, 2026-11-25): a `git pull` in the middle of a chain must never make a
later step run new code. Every job folder is created through ``runs.create_job_folder``, which
refuses when ``VLSFT_CODE_PIN`` is set and the checked-out commit differs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlsft import runs

GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false"]


def _commit(repo: Path, text: str) -> str:
    (repo / "f.txt").write_text(text, encoding="utf-8")
    subprocess.run([*GIT, "-C", str(repo), "add", "f.txt"], check=True)
    subprocess.run([*GIT, "-C", str(repo), "commit", "-q", "-m", text], check=True)
    return runs.code_head(repo)


@pytest.fixture(autouse=True)
def _restore_pin():
    """Leave VLSFT_CODE_PIN exactly as found (pin_code writes os.environ directly)."""
    old = os.environ.pop(runs.CODE_PIN_ENV, None)
    yield
    os.environ.pop(runs.CODE_PIN_ENV, None)
    if old is not None:
        os.environ[runs.CODE_PIN_ENV] = old


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "code"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "one")
    return r


def test_no_pin_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    (tmp_path / "runs").mkdir()
    assert runs.create_job_folder(tmp_path / "runs", "a").is_dir()


def test_pull_mid_chain_is_refused_before_any_folder(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    pin = runs.pin_code(repo)  # the chain starts on commit "one"
    runs.check_code_pin(repo)  # step 1: same code, fine
    _commit(repo, "two")  # a pull lands between two steps
    with pytest.raises(runs.CodePinError, match="a git pull happened mid-chain"):
        runs.check_code_pin(repo)
    monkeypatch.setattr(runs, "REPO", repo)
    monkeypatch.setattr(runs.check_code_pin, "__defaults__", (repo,))
    (tmp_path / "runs").mkdir()
    with pytest.raises(runs.CodePinError):
        runs.create_job_folder(tmp_path / "runs", "step2")
    assert not (tmp_path / "runs" / "step2").exists()  # refused: nothing left behind
    assert os.environ[runs.CODE_PIN_ENV] == pin


def test_short_pin_matches_and_bad_pin_is_refused(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = runs.code_head(repo)
    monkeypatch.setenv(runs.CODE_PIN_ENV, head[:12])
    runs.check_code_pin(repo)
    monkeypatch.setenv(runs.CODE_PIN_ENV, "zzzz")
    with pytest.raises(runs.CodePinError, match="not a commit hash"):
        runs.check_code_pin(repo)


def test_pin_code_keeps_an_existing_pin_and_refuses_if_it_moved(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = runs.code_head(repo)
    monkeypatch.setenv(runs.CODE_PIN_ENV, first)
    _commit(repo, "two")
    with pytest.raises(runs.CodePinError):
        runs.pin_code(repo)  # a launcher started inside a pinned chain after a pull
    monkeypatch.delenv(runs.CODE_PIN_ENV)
    assert runs.pin_code(repo) == runs.code_head(repo) != first


def test_child_processes_inherit_the_pin(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(runs.CODE_PIN_ENV, raising=False)
    pin = runs.pin_code(repo)
    out = subprocess.run(
        [sys.executable, "-c", f"import os; print(os.environ[{runs.CODE_PIN_ENV!r}])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == pin
