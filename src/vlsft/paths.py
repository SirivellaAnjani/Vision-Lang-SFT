"""The server folder constant and its drift check (M0 spec §2.7; D-144).

``SERVER_TREE`` must equal the tree between ``TREE-START`` and ``TREE-END`` in ``CLAUDE.md``
(a CI test checks it). Paths are relative to the root key ``paths.server_root``; never ``~``.

Run ``python -m vlsft.paths --make-skeleton <root>`` to create the skeleton's folders (CI uses it).

D-173 adds a second root on the container's local disk, ``/opt/dlproject``. ``LOCAL_TREE`` must
equal the block between ``LOCAL-TREE-START`` and ``LOCAL-TREE-END``; ``--make-local <root>``
creates its folders.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any

# Relative to the server root. Directories end in "/". "<...>" marks a name pattern.
SERVER_TREE: tuple[str, ...] = (
    "README.md",
    "env.sh",
    "env.local.sh",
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
    "models/scorers-v1/",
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
)

LOCAL_ROOT = "/opt/dlproject"  # D-173: the container-local root for everything that locks
SERVER_ROOT_ENV = "VLSFT_SERVER_ROOT"  # DRAC / cluster override for paths.server_root
LOCAL_ROOT_ENV = "VLSFT_LOCAL_ROOT"  # DRAC / cluster override for LOCAL_ROOT


def resolve_server_root(cfg: Any, cli_root: Path | None = None) -> Path:
    """Resolve the active server root: explicit CLI flag > ``VLSFT_SERVER_ROOT`` > config key.

    Refuses ``~`` paths (CLAUDE.md rule: ``~`` means ``/root`` in the container and 50 GB
    ``/home`` on DRAC).
    """
    if cli_root is not None:
        raw = str(cli_root)
        root = Path(cli_root)
    else:
        env_val = os.environ.get(SERVER_ROOT_ENV, "").strip()
        if env_val:
            raw = env_val
            root = Path(env_val)
        else:
            raw = str(cfg.get("paths.server_root"))
            root = Path(raw)
    if raw.startswith("~"):
        raise ValueError("never use ~ for the server root (use an explicit path)")
    return root


def resolve_local_root() -> Path:
    """Resolve node-local scratch root: ``VLSFT_LOCAL_ROOT`` > ``$SLURM_TMPDIR/dlproject`` >
    ``LOCAL_ROOT`` (``/opt/dlproject``)."""
    env_val = os.environ.get(LOCAL_ROOT_ENV, "").strip()
    if env_val:
        if env_val.startswith("~"):
            raise ValueError("never use ~ for the local root")
        return Path(env_val)
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm_tmp:
        return Path(slurm_tmp) / "dlproject"
    return Path(LOCAL_ROOT)


LOCAL_TREE: tuple[str, ...] = (
    "envs/train/",
    "envs/score/",
    "tools/",
    "tools/python/",
    "cache/uv/",
    "cache/hf/",
    "cache/xdg/",
    "cache/nv/",
    "cache/torch/",
    "cache/pip/",
    "cache/triton/",
    "cache/wandb/",
    "wandb/",
    "models/",
    "test-assets/",
)
LOCAL_DIRS: tuple[str, ...] = tuple(p for p in LOCAL_TREE if p != "tools/")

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


def parse_tree_block(text: str, marker: str = "TREE") -> tuple[str, ...]:
    """Parse the tree between ``<marker>-START`` and ``<marker>-END`` into relative paths."""
    # The marker must not be the tail of a longer one (TREE inside LOCAL-TREE).
    start = re.compile(rf"(?<![A-Za-z-]){re.escape(marker)}-START")
    end = re.compile(rf"(?<![A-Za-z-]){re.escape(marker)}-END")
    try:
        block = end.split(start.split(text, maxsplit=1)[1], maxsplit=1)[0]
    except IndexError as exc:
        raise ValueError(f"no {marker}-START ... {marker}-END block") from exc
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


def make_local(root: Path) -> list[Path]:
    """Create the local-disk folders under ``root`` (D-173; existing ones are left alone)."""
    if str(root).startswith("~"):
        raise ValueError("never use ~ for the local root")
    made = []
    for rel in LOCAL_DIRS:
        path = root / PurePosixPath(rel)
        path.mkdir(parents=True, exist_ok=True)
        made.append(path)
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--make-skeleton", metavar="ROOT", type=Path)
    group.add_argument("--make-local", metavar="LOCAL_ROOT", type=Path)
    args = parser.parse_args()
    made = make_skeleton(args.make_skeleton) if args.make_skeleton else make_local(args.make_local)
    for path in made:
        print(path)


if __name__ == "__main__":
    main()
