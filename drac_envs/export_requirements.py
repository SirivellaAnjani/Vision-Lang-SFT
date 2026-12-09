"""Export exact Linux x86_64 Python 3.11 requirements from uv.lock for DRAC offline wheelhouses.

Parses ``uv.lock`` (training env) and ``score/uv.lock`` (RadEval scoring env) directly via Python
3.11's stdlib ``tomllib`` — 100% offline, zero ``uv`` required — and writes two pairs of files:

- ``requirements-{train,score}-download.txt``: for the Fir **login node** (``pip download`` +
  building the ``radeval`` wheel from its pinned GitHub commit into ``wheelhouse_{train,score}/``).
- ``requirements-{train,score}-offline.txt``: pure ``name==version`` pins (no URLs or git specs)
  for air-gapped Fir **compute nodes** (``pip install --no-index --no-deps --find-links=...``).
  Because every transitive dependency from ``uv.lock`` is listed explicitly, ``--no-deps`` installs
  the exact locked graph in seconds and preserves D-249's ``spacy>=3.8,<3.9`` override for
  RaTEScore without pip resolver conflicts.

Usage (Python 3.11+):
    python drac_envs/export_requirements.py
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


def _parse_lock(lock_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (download_lines, git_wheel_lines, offline_lines) from a Linux x86_64 uv.lock."""
    data: dict[str, Any] = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages: list[dict[str, Any]] = data.get("package", [])

    extra_indexes: list[str] = []
    download_lines: list[str] = []
    git_lines: list[str] = []
    offline_lines: list[str] = []

    for pkg in packages:
        src = pkg.get("source", {})
        if "virtual" in src or "editable" in src:
            continue
        name = str(pkg["name"])
        version = str(pkg["version"])
        offline_lines.append(f"{name}=={version}")

        if "registry" in src:
            reg = str(src["registry"])
            if reg != "https://pypi.org/simple" and reg not in extra_indexes:
                extra_indexes.append(reg)
            download_lines.append(f"{name}=={version}")
        elif "url" in src:
            download_lines.append(f"{name} @ {src['url']}")
        elif "git" in src:
            # Strip uv's `?rev=...` query if present; keep `#<commit>` pinned hash.
            raw_git = str(src["git"])
            if "?" in raw_git and "#" in raw_git:
                base, rest = raw_git.split("?", 1)
                commit = rest.split("#", 1)[1]
                git_spec = f"git+{base}@{commit}"
            elif "#" in raw_git:
                base, commit = raw_git.split("#", 1)
                git_spec = f"git+{base}@{commit}"
            else:
                git_spec = f"git+{raw_git}"
            git_lines.append(git_spec)
        else:
            download_lines.append(f"{name}=={version}")

    header_dl = [
        f"# Auto-exported from {lock_path.relative_to(REPO).as_posix()} (Linux x86_64 Py3.11).",
        "# Run on Fir login node: pip download --no-deps --dest <wheelhouse> -r <this file>",
    ]
    for idx in sorted(extra_indexes):
        header_dl.append(f"--extra-index-url {idx}")

    header_off = [
        f"# Auto-exported from {lock_path.relative_to(REPO).as_posix()} (Linux x86_64 Py3.11).",
        "# Compute node: pip install --no-index --no-deps --find-links=<whl> -r <this file>",
    ]

    return (
        header_dl + sorted(download_lines, key=str.lower),
        sorted(git_lines),
        header_off + sorted(offline_lines, key=str.lower),
    )


def export_env(name: str, lock_path: Path) -> None:
    dl_lines, git_lines, off_lines = _parse_lock(lock_path)
    (OUT_DIR / f"requirements-{name}-download.txt").write_text(
        "\n".join(dl_lines) + "\n", encoding="utf-8", newline="\n"
    )
    (OUT_DIR / f"requirements-{name}-offline.txt").write_text(
        "\n".join(off_lines) + "\n", encoding="utf-8", newline="\n"
    )
    if git_lines:
        git_header = [
            f"# Git packages from {lock_path.relative_to(REPO).as_posix()} (build on Fir login):",
            "# pip wheel --no-deps --wheel-dir <wheelhouse> -r <this file>",
        ]
        (OUT_DIR / f"requirements-{name}-git.txt").write_text(
            "\n".join(git_header + git_lines) + "\n", encoding="utf-8", newline="\n"
        )
    print(
        f"exported {name}: {len(off_lines) - 2} locked packages ({len(git_lines)} git package(s))"
    )


def main() -> int:
    export_env("train", REPO / "uv.lock")
    export_env("score", REPO / "score" / "uv.lock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
