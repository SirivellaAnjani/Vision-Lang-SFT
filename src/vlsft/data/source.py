"""P0's first step: shard hashes, then rows (M1 spec §2.1; D-143 P-3, P-4).

Loading is by local path with pyarrow; no hub call, ever (D-143 P-4).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

COLUMNS = (
    "uid",
    "MeSH",
    "Problems",
    "image",
    "indication",
    "comparison",
    "findings",
    "impression",
    "img_frontal",
    "img_lateral",
)


class SourceError(RuntimeError):
    """The dataset on disk is not the pinned one."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_shards(local_dir: Path, shard_sha256: Mapping[str, str]) -> None:
    """Hash every pinned shard; raise on a missing shard or any mismatch (D-143 P-3)."""
    problems = []
    for rel in sorted(shard_sha256):
        path = local_dir / rel
        if not path.is_file():
            problems.append(f"missing shard {rel}")
            continue
        got = _sha256(path)
        if got != shard_sha256[rel]:
            problems.append(f"shard {rel}: hash {got} != pinned {shard_sha256[rel]}")
    if problems:
        raise SourceError("; ".join(problems))


def load_rows(local_dir: Path, shard_sha256: Mapping[str, str]) -> list[dict[str, Any]]:
    """Read every pinned shard's columns, sorted by uid."""
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for rel in sorted(shard_sha256):
        table = pq.read_table(local_dir / rel, columns=list(COLUMNS))
        rows.extend(table.to_pylist())
    rows.sort(key=lambda r: r["uid"])
    return rows


def check_rows(rows: list[Mapping[str, Any]], expected_rows: int) -> None:
    """Exactly ``expected_rows`` rows and as many distinct uids (D-143 P-3). A P0 gate."""
    n = len(rows)
    distinct = len({r["uid"] for r in rows})
    if n != expected_rows:
        raise SourceError(f"{n} rows, expected {expected_rows}")
    if distinct != n:
        raise SourceError(f"{n} rows but {distinct} distinct uid values")
