"""Every source and test file is tracked by git: none is hidden by .gitignore (M1 S4 review C-1)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def test_no_python_source_is_ignored() -> None:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        [
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "src",
            "tests",
            "scripts",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    hidden = sorted(f for f in out if f.endswith((".py", ".json", ".yaml", ".sh")))
    assert hidden == [], f"ignored source files: {hidden}"
