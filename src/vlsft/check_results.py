"""Laptop-side check of a pulled results folder (M0 spec §2.8; plan §5 results-repo row; D-061).

Usage: ``python -m vlsft.check_results <results clone>/runs/<run ID>``. Re-hashes every file
against ``SHA256SUMS`` and lists manifest files that are missing. Exit code 0 only if clean.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vlsft.frozen import HashMismatchError, verify_sums
from vlsft.manifest import FINAL_FILES, MANIFEST_FILES

ANALYSIS_REQUIRED = ("SOURCES",)


def check_folder(folder: Path) -> list[str]:
    """Problems found in one pushed run or analysis folder (empty list = clean)."""
    problems = []
    try:
        verify_sums(folder)
    except (HashMismatchError, FileNotFoundError) as exc:
        problems.append(str(exc))
    required = (
        ANALYSIS_REQUIRED
        if folder.parent.name == "analysis"
        else (*MANIFEST_FILES, *FINAL_FILES)  # review m-14
    )
    problems.extend(f"missing {name}" for name in required if not (folder / name).is_file())
    if not (folder / "STATUS").is_file():
        problems.append("missing STATUS")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    bad = 0
    for folder in args.folders:
        problems = check_folder(folder)
        print(f"{folder}: {'OK' if not problems else '; '.join(problems)}")
        bad += bool(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
