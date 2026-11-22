"""Placeholder lists (M0 spec §2.5; plan §7.1; D-030).

- ``placeholders.md`` per run: every research key that isn't final, with who decides and when
  it's needed. Missing values (``???``) are listed as "missing".
- ``PLACEHOLDERS.md`` in the repo: the same for every arm config, regenerated with
  ``python -m vlsft.placeholders --write PLACEHOLDERS.md``; a test fails if it is stale.
- :func:`union` merges several runs' lists for a report header.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

from vlsft.config import Config, Leaf, load_config

HEADER = "| Key | Value | Status | Needed by | Decides | Source |\n|---|---|---|---|---|---|\n"
ROW_RE = re.compile(r"^\| `(?P<key>[^`]+)` \|")


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _row(leaf: Leaf) -> str:
    status = "**missing**" if leaf.is_missing else leaf.status
    return (
        f"| `{leaf.key}` | {_cell(repr(leaf.value))} | {status} | {_cell(leaf.needed_by)} | "
        f"{_cell(leaf.decides)} | {_cell(leaf.source)} |\n"
    )


def render(cfg: Config, title: str) -> str:
    leaves = cfg.placeholders()
    body = "".join(_row(leaf) for leaf in leaves) if leaves else "| (none) | | | | | |\n"
    return f"## {title}\n\n{len(leaves)} value(s) not final.\n\n{HEADER}{body}"


def write_run_placeholders(cfg: Config, folder: Path, run_id: str) -> Path:
    path = folder / "placeholders.md"
    path.write_text(f"# Placeholders: {run_id}\n\n" + render(cfg, run_id), encoding="utf-8")
    return path


def union(texts: Iterable[str]) -> list[str]:
    """Keys listed in any of several ``placeholders.md`` files, sorted (for report headers)."""
    keys: set[str] = set()
    for text in texts:
        for line in text.splitlines():
            match = ROW_RE.match(line)
            if match:
                keys.add(match.group("key"))
    return sorted(keys)


def repo_placeholders(configs_dir: Path) -> str:
    """The repo-level list, one section per arm, as a pilot run would see it."""
    base = configs_dir / "base.yaml"
    parts = [
        "# PLACEHOLDERS (generated; do not edit)\n\n"
        "Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.\n"
        "Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).\n"
    ]
    for arm_file in sorted((configs_dir / "arms").glob("*.yaml")):
        cfg = load_config(base, arm_file, stage="pilot", pilot=True)
        parts.append("\n" + render(cfg, f"Arm {arm_file.stem}"))
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--write", type=Path, help="write the list here (else print it)")
    args = parser.parse_args()
    text = repo_placeholders(args.configs)
    if args.write:
        args.write.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
