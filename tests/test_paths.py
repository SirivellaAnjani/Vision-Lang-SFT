"""The folder constant matches the CLAUDE.md tree (M0 spec §2.7; D-144)."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO
from vlsft.paths import (
    LOCAL_TREE,
    SERVER_TREE,
    SKELETON_DIRS,
    make_local,
    make_skeleton,
    parse_tree_block,
)


def test_folder_constant_matches_claude_md_tree() -> None:
    text = (REPO / "CLAUDE.md").read_text(encoding="utf-8")
    assert parse_tree_block(text) == SERVER_TREE


def test_skeleton_dirs_are_in_the_tree_and_skip_secrets() -> None:
    tree_dirs = {p.split("<")[0] for p in SERVER_TREE}
    for rel in SKELETON_DIRS:
        assert any(t.startswith(rel) for t in tree_dirs), rel
    assert not {"secrets/", "results/", "code/"} & set(SKELETON_DIRS)


def test_make_skeleton(tmp_path: Path) -> None:
    make_skeleton(tmp_path)
    make_skeleton(tmp_path)  # idempotent
    assert (tmp_path / "runs").is_dir() and (tmp_path / "models").is_dir()
    assert not (tmp_path / "secrets").exists()


def test_tilde_root_refused() -> None:
    with pytest.raises(ValueError, match="~"):
        make_skeleton(Path("~/DLproject"))


def test_local_tree_matches_claude_md() -> None:
    """D-173's local-disk tree in CLAUDE.md equals LOCAL_TREE."""
    text = (REPO / "CLAUDE.md").read_text(encoding="utf-8")
    assert parse_tree_block(text, "LOCAL-TREE") == LOCAL_TREE


def test_make_local(tmp_path: Path) -> None:
    make_local(tmp_path)
    make_local(tmp_path)  # idempotent
    for rel in ("envs/train", "tools/python", "cache/uv", "cache/nv", "test-assets"):
        assert (tmp_path / rel).is_dir(), rel


def test_tree_marker_is_not_matched_inside_a_longer_marker() -> None:
    text = "LOCAL-TREE-START\n├── a/\nLOCAL-TREE-END\nTREE-START\n├── b/\nTREE-END\n"
    assert parse_tree_block(text) == ("b/",)
    assert parse_tree_block(text, "LOCAL-TREE") == ("a/",)
