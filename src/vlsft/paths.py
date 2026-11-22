"""The server folder constant and its drift check (M0 spec §2.7; D-144).

``SERVER_TREE`` must equal the tree between ``TREE-START`` and ``TREE-END`` in ``CLAUDE.md``
(a CI test checks it). Paths are relative to the root key ``paths.server_root``; never ``~``.

Run ``python -m vlsft.paths --make-skeleton <root>`` to create the skeleton's folders (CI uses it).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path, PurePosixPath

# Relative to the server root. Directories end in "/". "<...>" marks a name pattern.
SERVER_TREE: tuple[str, ...] = (
    "README.md",
    "env.sh",
    "secrets/",
    "code/",
    "results/",
    "data/",
    "data/open-i-790f3151/",
    "data/open-i-790f3151.sha256",
    "data/processed/<name>-v<N>/",
    "models/",
    "models/Qwen2.5-VL-3B-Instruct/",
    "models/Qwen2.5-VL-3B-Instruct.sha256",
    "models/<name>-<rev8>/",
    "envs/train/",
    "envs/score/",
    "tools/",
    "cache/hf/",
    "cache/uv/",
    "cache/xdg/",
    "cache/torch/",
    "cache/pip/",
    "cache/triton/",
    "cache/wandb/",
    "runs/<run ID>/",
    "analysis/<analysis ID>/",
    "scratch/<ID>/",
)

# What the skeleton line creates (CLAUDE.md "Who creates what"). Never secrets/, results/, code/.
SKELETON_DIRS: tuple[str, ...] = (
    "runs/",
    "analysis/",
    "scratch/",
    "data/processed/",
    "models/",
    "envs/",
    "tools/",
    "cache/hf/",
    "cache/uv/",
    "cache/xdg/",
    "cache/torch/",
    "cache/pip/",
    "cache/triton/",
    "cache/wandb/",
)

_ENTRY_RE = re.compile(r"^(?P<indent>(?:│   |    )*)(?:├── |└── )(?P<name>\S+)")
_BRACES_RE = re.compile(r"\{([^{}]+)\}")


def _expand_braces(name: str) -> list[str]:
    match = _BRACES_RE.search(name)
    if not match:
        return [name]
    head, tail = name[: match.start()], name[match.end() :]
    return [
        expanded
        for option in match.group(1).split(",")
        for expanded in _expand_braces(head + option + tail)
    ]


def parse_tree_block(text: str) -> tuple[str, ...]:
    """Parse the tree between TREE-START and TREE-END into relative paths."""
    try:
        block = text.split("TREE-START", 1)[1].split("TREE-END", 1)[0]
    except IndexError as exc:
        raise ValueError("no TREE-START ... TREE-END block") from exc
    stack: list[str | None] = []
    out: list[str] = []
    for line in block.splitlines():
        match = _ENTRY_RE.match(line)
        if not match:
            continue
        depth = len(match.group("indent")) // 4
        name = match.group("name")
        # "runs/<run ID>/" has a space inside the pattern: rejoin it from the line.
        if "<" in name and ">" not in name:
            rest = line[match.end("name") :]
            name = name + rest[: rest.index(">") + 1] + rest[rest.index(">") + 1 :].split()[0]
        del stack[depth:]
        if stack and stack[-1] is None:
            raise ValueError(f"a {{a,b}} entry can't have children in this parser: {line!r}")
        parent = "".join(s for s in stack if s)
        expanded_names = _expand_braces(name)
        out.extend(parent + expanded for expanded in expanded_names)
        stack.append(name if len(expanded_names) == 1 else None)
    return tuple(out)


def make_skeleton(root: Path) -> list[Path]:
    """Create the skeleton's folders under ``root`` (existing ones are left alone)."""
    if str(root).startswith("~"):
        raise ValueError("never use ~ for the server root (it means /root in the container)")
    made = []
    for rel in SKELETON_DIRS:
        path = root / PurePosixPath(rel)
        path.mkdir(parents=True, exist_ok=True)
        made.append(path)
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-skeleton", metavar="ROOT", type=Path, required=True)
    args = parser.parse_args()
    for path in make_skeleton(args.make_skeleton):
        print(path)


if __name__ == "__main__":
    main()
