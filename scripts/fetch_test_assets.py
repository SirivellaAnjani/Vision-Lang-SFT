"""Fetch pinned, hash-checked files (stdlib only; no hub client, no torch).

Usage: ``python scripts/fetch_test_assets.py MANIFEST.json ROOT [--verify-only] [--only NAME]``

- ``repos``: Hugging Face files from ``https://huggingface.co/<repo>/resolve/<revision>/<path>``,
  written to ``ROOT/<folder>/<path>`` (U4a test assets; track small-downloads P1).
- ``archives``: other pinned files (e.g. NLTK ``punkt_tab``, D-174), checked, then unzipped into
  ``ROOT/<name>/<unzip_to>/``.

Each download goes to a ``.part`` file, is checked for size and SHA-256, then renamed. A file
already present with the right hash is kept. Exit 1 on any problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ok(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def fetch(url: str, dest: Path, size: int, digest: str, retries: int = 5) -> bool:
    """Download ``url`` to ``dest`` via a ``.part`` file; True if the result is verified."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            break
        except OSError as e:
            print(f"retry {attempt + 1}: {url}: {e}")
            time.sleep(2**attempt)
    else:
        return False
    if _ok(tmp, size, digest):
        tmp.replace(dest)
        return True
    tmp.unlink()
    return False


def run(manifest: dict[str, Any], root: Path, verify_only: bool, only: str | None) -> int:
    bad = 0
    for r in manifest.get("repos", []):
        if only and r["folder"] != only:
            continue
        for f in r["files"]:
            dest = root / r["folder"] / f["path"]
            label = f"{r['folder']}/{f['path']}"
            if _ok(dest, f["size"], f["sha256"]):
                print(f"ok    {label}")
            elif verify_only:
                print(f"BAD   {label}")
                bad += 1
            else:
                url = f"https://huggingface.co/{r['repo']}/resolve/{r['revision']}/{f['path']}"
                good = fetch(url, dest, f["size"], f["sha256"])
                print(f"{'fetch' if good else 'BAD  '} {label}")
                bad += not good
    for a in manifest.get("archives", []):
        if only and a["name"] != only:
            continue
        folder = root / a["name"]
        zpath = folder / Path(a["url"]).name
        if _ok(zpath, a["size"], a["sha256"]):
            print(f"ok    {a['name']}")
        elif verify_only:
            print(f"BAD   {a['name']}")
            bad += 1
            continue
        elif not fetch(a["url"], zpath, a["size"], a["sha256"]):
            print(f"BAD   {a['name']}")
            bad += 1
            continue
        target = folder / a["unzip_to"]
        if not verify_only:
            with zipfile.ZipFile(zpath) as z:
                for member in z.namelist():
                    if member.startswith("/") or ".." in Path(member).parts:
                        raise ValueError(f"unsafe path in {zpath}: {member}")
                z.extractall(target)
    print("ALL OK" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--only", help="one repo folder or archive name")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    return run(manifest, args.root, args.verify_only, args.only)


if __name__ == "__main__":
    sys.exit(main())
