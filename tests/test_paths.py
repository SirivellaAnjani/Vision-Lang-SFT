"""The folder constant matches the CLAUDE.md tree (M0 spec §2.7; D-144)."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO
from vlsft.paths import SERVER_TREE, SKELETON_DIRS, make_skeleton, parse_tree_block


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
    assert (tmp_path / "cache" / "wandb").is_dir()
    assert not (tmp_path / "secrets").exists()


def test_tilde_root_refused() -> None:
    with pytest.raises(ValueError, match="~"):
        make_skeleton(Path("~/DLproject"))
