"""Scorer model checks and the offline environment (M5 spec §2.4; T-MODELS-1, T-RE-5).

Before scoring: both ``.sha256`` files (GREEN's snapshot, ``models/scorers-v1``) are verified, and
the job stops on a mismatch. After scoring: nothing under the scorer folders may have been added,
removed or changed (offline HF loads might write lock files there; [unknown], T-RE-5).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from vlsft.frozen import sha256_file, verify_model

DEAD_PROXY = "http://127.0.0.1:9"  # "network off" for T-RE-5: a closed local port, no root needed


class ModelsChangedError(RuntimeError):
    """A file under a model folder appeared, vanished or changed during scoring."""


def verify_before(pairs: Sequence[tuple[Path, Path]]) -> dict[str, str]:
    """Verify each (model folder, .sha256 file); return {sha file name: its SHA-256}."""
    out = {}
    for folder, sha_file in pairs:
        verify_model(Path(folder), Path(sha_file))
        out[Path(sha_file).name] = sha256_file(Path(sha_file))
    return out


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    folder = Path(folder)
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def check_unchanged(folder: Path, before: Mapping[str, tuple[int, int]]) -> None:
    after = snapshot(folder)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(after) & set(before) if after[k] != before[k])
    if added or removed or changed:
        raise ModelsChangedError(
            f"{folder}: added {added[:10]}, removed {removed[:10]}, changed {changed[:10]}"
        )


def offline_env(scorers_dir: Path, *, network_off: bool = False) -> dict[str, str]:
    """Variables for an offline scoring run reading ``models/scorers-v1`` (spec §2.4)."""
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_CACHE": str(Path(scorers_dir) / "hf"),
        "NLTK_DATA": str(Path(scorers_dir) / "nltk"),
    }
    if network_off:
        env.update(HTTP_PROXY=DEAD_PROXY, HTTPS_PROXY=DEAD_PROXY, NO_PROXY="")
    return env
