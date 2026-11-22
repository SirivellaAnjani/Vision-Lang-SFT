"""Frozen inputs and model hashes (M0 spec §2.10; plan v6.4 box; D-143 P-2, D-144).

- ``freeze``: after the user's sign-off, copy a run's outputs into
  ``data/processed/<name>-v<N>/`` (fail-if-exists) with ``SHA256SUMS`` and ``SOURCE``.
- ``load_frozen``: re-hash and stop on any mismatch. The config pins the SHA-256 of the
  ``SHA256SUMS`` file itself, which covers every file in the folder.
- ``write_model_sha256`` / ``verify_model``: ``models/<name>.sha256`` beside the model folder.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

SUMS_FILE = "SHA256SUMS"
SOURCE_FILE = "SOURCE"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class HashMismatchError(RuntimeError):
    """A file's SHA-256 doesn't match its record. Never skipped (D-101 style)."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _files_under(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.name != SUMS_FILE)


def sums_text(folder: Path) -> str:
    return "".join(
        f"{sha256_file(p)}  {p.relative_to(folder).as_posix()}\n" for p in _files_under(folder)
    )


def parse_sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def verify_sums(folder: Path) -> None:
    """Every listed file exists with its hash, and no unlisted file is present."""
    recorded = parse_sums((folder / SUMS_FILE).read_text(encoding="utf-8"))
    actual = {p.relative_to(folder).as_posix(): p for p in _files_under(folder)}
    missing = sorted(set(recorded) - set(actual))
    extra = sorted(set(actual) - set(recorded))
    if missing or extra:
        raise HashMismatchError(f"{folder}: missing {missing}, unlisted {extra}")
    bad = [name for name, path in actual.items() if sha256_file(path) != recorded[name]]
    if bad:
        raise HashMismatchError(f"{folder}: hash mismatch in {sorted(bad)}")


def freeze(
    *, run_folder: Path, files: Iterable[str], processed_root: Path, name: str, version: int
) -> tuple[Path, str]:
    """Copy ``files`` from a run into ``<processed_root>/<name>-v<version>/``.

    Returns the new folder and its pin (the SHA-256 of its ``SHA256SUMS`` file).
    """
    if not NAME_RE.match(name) or version < 1:
        raise ValueError(f"bad frozen-input name/version: {name!r}, {version!r}")
    target = processed_root / f"{name}-v{version}"
    rels = sorted(set(files))
    if not rels:
        raise ValueError("nothing to freeze")
    for rel in rels:  # check everything before the version folder exists (review m-9)
        parts = Path(rel).parts
        if Path(rel).is_absolute() or ".." in parts or not parts:
            raise ValueError(f"{rel!r} must be a relative path inside the run folder")
        if not (run_folder / rel).is_file():
            raise FileNotFoundError(run_folder / rel)
    target.mkdir(exist_ok=False)
    for rel in rels:
        src = run_folder / rel
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (target / SOURCE_FILE).write_text(run_folder.name + "\n", encoding="utf-8")
    (target / SUMS_FILE).write_text(sums_text(target), encoding="utf-8")
    return target, sha256_file(target / SUMS_FILE)


def load_frozen(processed_root: Path, name: str, version: int, expected_sha256: str) -> Path:
    """Check a frozen input against its pin; return its folder."""
    folder = processed_root / f"{name}-v{version}"
    pin = sha256_file(folder / SUMS_FILE)
    if pin != expected_sha256:
        raise HashMismatchError(f"{folder}: {SUMS_FILE} hash {pin} != pinned {expected_sha256}")
    verify_sums(folder)
    return folder


def write_model_sha256(
    model_dir: Path, out_file: Path, expected: Mapping[str, str] | None = None
) -> None:
    """Hash every model file; check those with a published SHA-256 (LFS files, P-2)."""
    if out_file.exists():
        raise FileExistsError(out_file)
    text = sums_text(model_dir)
    if expected:
        got = parse_sums(text)
        bad = sorted(n for n, h in expected.items() if got.get(n) != h)
        if bad:
            raise HashMismatchError(f"{model_dir}: published SHA-256 mismatch in {bad}")
    out_file.write_text(text, encoding="utf-8")


def verify_model(model_dir: Path, sha_file: Path) -> None:
    recorded = parse_sums(sha_file.read_text(encoding="utf-8"))
    got = parse_sums(sums_text(model_dir))
    if recorded != got:
        bad = sorted(n for n in set(recorded) | set(got) if recorded.get(n) != got.get(n))
        raise HashMismatchError(f"{model_dir}: differs from {sha_file.name} in {bad}")
