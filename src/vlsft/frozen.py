"""Frozen inputs and model hashes (M0 spec §2.10; plan v6.4 box; D-143 P-2, D-144).

- ``freeze``: after the user's sign-off, copy a run's outputs into
  ``data/processed/<name>-v<N>/`` (fail-if-exists) with ``SHA256SUMS`` and ``SOURCE``.
- ``load_frozen``: re-hash and stop on any mismatch. The config pins the SHA-256 of the
  ``SHA256SUMS`` file itself, which covers every file in the folder.
- ``write_model_sha256`` / ``verify_model``: ``models/<name>.sha256`` beside the model folder.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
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


LOCAL_MODELS_ENV = "VLSFT_LOCAL_MODELS"  # "off" reads the model folder where it is
LOCAL_MODELS_DEFAULT = "/opt/dlproject/models"


def local_model_copy(src: Path, local_root: Path) -> Path:
    """A copy of a model folder on the container's local disk; returns its path.

    Some scorer loaders take file locks inside their model folder (RadGraph-XL's vocabulary
    ``.lock``), and file locks never return on NFS ``/data`` (D-173; P2 hung on it, 2026-11-30).
    The M5 spec §2.4 fallback: copy the folder to local disk once and read it there. The copy is
    made under a temporary name and renamed, so a half-made copy is never used. The caller
    verifies it against the canonical ``.sha256`` beside ``src`` (``verify_model``), so the
    scorer hash, and with it the pair-cache fingerprint, is unchanged.
    """
    src = Path(src)
    dst = Path(local_root) / src.name
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.parent / f".{dst.name}.partial-{os.getpid()}-{time.time_ns()}"  # never reused
    shutil.copytree(src, part, symlinks=True)
    try:
        part.rename(dst)
    except OSError:
        if not dst.exists():
            raise
        shutil.rmtree(part)  # another process finished its copy first; ours is redundant
    return dst


def local_models_root() -> Path | None:
    """Where scoring reads model folders: ``None`` = in place (``VLSFT_LOCAL_MODELS=off``).

    On DRAC Slurm nodes (``SLURM_TMPDIR`` set) with ``VLSFT_LOCAL_MODELS`` unset, defaults to
    ``$SLURM_TMPDIR/models`` instead of ``/opt/dlproject/models``.
    """
    value = os.environ.get(LOCAL_MODELS_ENV)
    if value is None:
        slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
        return Path(slurm_tmp) / "models" if slurm_tmp else Path(LOCAL_MODELS_DEFAULT)
    return None if value == "off" else Path(value)


# File lists per frozen input (M1 spec S11; S4 review m-3), so nothing is typed by hand.
PRESETS = {
    "split": (
        "split.csv",
        "references.jsonl",
        "near_dup_pairs.csv",
        "near_dup_summary.json",
        "thumbs64.npy",
        "thumbs64_uids.txt",
        "split_attempts.jsonl",
        "split_tolerances.json",
        "placement_log.csv",
        "slice_table.csv",
        "funnel.json",
        "stop_check.json",
    ),
    "monitor_ids": ("monitor_ids.csv",),
    "medoid": ("medoid.json",),  # D-185: its own freeze, from the pick run
}


def main(argv: list[str] | None = None) -> int:
    """``python -m vlsft.frozen freeze --run R --name N --version V --processed P FILE...``.

    Prints the new folder and its pin (the hash to put in ``configs/base.yaml``). M1 spec §1.2.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="python -m vlsft.frozen", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="copy a run's files into a new frozen version folder")
    f.add_argument("--run", type=Path, required=True, help="the run folder to copy from")
    f.add_argument("--name", required=True)
    f.add_argument("--version", type=int, required=True)
    f.add_argument("--processed", type=Path, required=True, help="data/processed root")
    f.add_argument("files", nargs="*", help="paths relative to the run folder")
    f.add_argument("--preset", choices=sorted(PRESETS), help="the file list for a known input")
    c = sub.add_parser("check", help="re-hash a frozen folder against a pin")
    c.add_argument("--processed", type=Path, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--version", type=int, required=True)
    c.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "freeze":
        status = (args.run / "STATUS").read_text(encoding="utf-8").strip()
        if status != "done":
            parser.error(f"run {args.run.name} has STATUS {status!r}; only a done run is frozen")
        files = list(args.files) + list(PRESETS.get(args.preset, ()))
        if not files:
            parser.error("give --preset or the files to freeze")
        folder, pin = freeze(
            run_folder=args.run,
            files=files,
            processed_root=args.processed,
            name=args.name,
            version=args.version,
        )
        print(f"frozen {folder}")
        print(f"sha256 {pin}")
    else:
        load_frozen(args.processed, args.name, args.version, args.sha256)
        print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
