"""T-ENV-1 (M5 spec §6, §2.2-2.3): torch-free imports, checked in a subprocess that blocks them."""

from __future__ import annotations

import subprocess
import sys
import textwrap

from _score_helpers import REPO

BLOCKED = ("torch", "transformers", "radeval", "sklearn", "pandas", "scipy")
VLSFT = ("schema", "runs", "frozen", "config", "manifest", "placeholders", "seeds")
CORE = (
    "text",
    "load",
    "green_parse",
    "radgraph_f1",
    "chexbert_f1",
    "corpus",
    "columns",
    "cache",
    "table",
    "pipeline",
    "models",
    "job",
    "modes",
)
SHELL = ("green_run", "radeval_run", "radgraph_run", "chexbert_run", "scorers")


def _run(code: str) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(
        f"""
        import importlib, importlib.abc, sys
        sys.path[:0] = [{str(REPO / "src")!r}, {str(REPO / "score")!r}]
        BLOCKED = {BLOCKED!r}

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCKED:
                    raise ImportError("blocked by T-ENV-1: " + name)
                return None

        sys.meta_path.insert(0, Block())
        """
    ) + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, check=False
    )


def test_vlsft_modules_import_without_torch() -> None:
    names = ", ".join(repr(f"vlsft.{m}") for m in VLSFT)
    res = _run(f"for m in [{names}]:\n    importlib.import_module(m)\nprint('ok')\n")
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


def test_score_core_and_shell_modules_import_lazily() -> None:
    names = ", ".join(repr(f"vlsft_score.{m}") for m in CORE + SHELL)
    code = (
        f"for m in [{names}]:\n    importlib.import_module(m)\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)\n"
        "print('loaded', bad)\n"
    )
    res = _run(code)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "loaded []"


def test_score_entry_script_imports_without_torch() -> None:
    entry = REPO / "score" / "score.py"
    code = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('score_entry', {str(entry)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print('main' in dir(mod))\n"
    )
    res = _run(code)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "True"
