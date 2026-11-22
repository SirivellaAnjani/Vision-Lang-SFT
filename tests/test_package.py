"""S0 smoke tests: the package imports without pulling in the training stack."""

import os
import subprocess
import sys
from pathlib import Path

import vlsft


def test_version_set() -> None:
    assert vlsft.__version__


def test_top_level_import_does_not_load_torch() -> None:
    # A fresh interpreter, so other tests' imports don't leak into sys.modules.
    code = "import sys, vlsft; print('torch' in sys.modules, 'transformers' in sys.modules)"
    src = str(Path(vlsft.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.split() == ["False", "False"]


def test_python_is_311() -> None:
    # Considerations B6: hashlib.file_digest needs >= 3.11; the lock pins 3.11.*.
    assert sys.version_info[:2] == (3, 11)
