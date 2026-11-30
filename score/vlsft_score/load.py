"""Loading and checking the scoring inputs (M5 spec §3.1, §3.10; D-081, D-114, D-174).

Every generation file is read to the end, and every check passes, before any scorer starts
(T-LOAD-6): ``load_generation_files`` returns lists, never a lazy reader.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vlsft.config import MissingValueError
from vlsft.frozen import sha256_file
from vlsft.schema import read_generations

REFERENCES_FILE = "references.jsonl"  # M1 spec §2.7 S10 (D-174)
REFERENCE_FIELDS = {"case_id": str, "slice": str, "impression": str, "group_id": str}
# M1 writes case_id (the uid) and group_id as JSON integers (vlsft.data.split.references_jsonl_text;
# split-v1 is frozen, D-182). They are read as int or str and normalised to str: the uid 4 becomes
# "4", the same key generation rows carry (vlsft.generate: str(c.uid)).
ID_FIELDS = frozenset({"case_id", "group_id"})
SLICES = frozenset({"T20", "T10", "V", "R"})
SCHEMES = ("70_10_20", "60_10_30")  # D-114; M1 spec S2
PAIR_REQUIRED = {"pair_id": str, "reference": str, "output": str, "label": str}
PAIR_OPTIONAL = {"case_id": (str, type(None)), "arm": (str, type(None)), "seed": (int, type(None))}


class LoadError(ValueError):
    """An input breaks one of M5's load checks (I-L2..I-L4, the reference or pairs format)."""


@dataclass(frozen=True)
class FileInfo:
    path: Path
    rows: int
    sha256: str


def row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (row["case_id"], row["input_condition"], row["donor_pass"])


def load_generation_files(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], list[FileInfo]]:
    """Read every file fully (schema v1 checks), then I-L2 per file and I-L3 across the job."""
    rows: list[dict[str, Any]] = []
    infos: list[FileInfo] = []
    for path in paths:
        file_rows = list(read_generations(Path(path)))
        seen = Counter(row_key(r) for r in file_rows)
        dups = sorted(str(k) for k, n in seen.items() if n > 1)
        if dups:
            raise LoadError(f"I-L2: {path}: repeated (case_id, condition, donor pass) {dups[:5]}")
        rows.extend(file_rows)
        infos.append(FileInfo(Path(path), len(file_rows), sha256_file(Path(path))))
    across = Counter((r["arm"], r["seed"], *row_key(r)) for r in rows)
    twice = sorted(str(k) for k, n in across.items() if n > 1)
    if twice:  # the same arm/seed/case/condition in two files would count twice (S4 F-12)
        raise LoadError(f"I-L2: repeated across files (arm, seed, case, ...) {twice[:5]}")
    check_same_case_sets(rows)
    return rows, infos


def check_same_case_sets(rows: Iterable[Mapping[str, Any]]) -> None:
    """I-L3 (B52): every (arm, seed, input condition, donor pass) covers the same case_id set."""
    groups: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for r in rows:
        groups[(r["arm"], r["seed"], r["input_condition"], r["donor_pass"])].add(r["case_id"])
    if not groups:
        raise LoadError("no generation rows")
    items = sorted(groups.items(), key=lambda kv: str(kv[0]))
    first_key, first = items[0]
    for key, cases in items[1:]:
        if cases != first:
            raise LoadError(
                f"I-L3: {key} covers {len(cases)} cases, {first_key} covers {len(first)}; "
                f"{len(cases ^ first)} differ"
            )


def final_scheme(cfg: Any) -> str | None:
    """``split.final_scheme``, or None while it is ``???`` (60_10_30 since D-196)."""
    try:
        value = cfg.get("split.final_scheme")
    except MissingValueError:
        return None
    if value not in SCHEMES:
        raise ValueError(f"split.final_scheme {value!r} is not a known scheme {SCHEMES}")
    return value


def allowed_slices(split: str, scheme: str | None) -> frozenset[str]:
    """Which reference slices a generation row's ``split`` may sit on (M1 spec S2).

    70/10/20: train R + T10, test T20. 60/10/30: train R, test T20 + T10. Pending: either T slice
    counts as T (spec §3.1), and R means R only (generation on T10 is refused before P8, S9).
    """
    if scheme is not None and scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; known {SCHEMES}")
    if split == "V":
        return frozenset({"V"})
    if split == "T":
        return frozenset({"T20"}) if scheme == "70_10_20" else frozenset({"T20", "T10"})
    if split == "R":
        return frozenset({"R", "T10"}) if scheme == "70_10_20" else frozenset({"R"})
    raise ValueError(f"unknown split {split!r}")


def check_references(
    rows: Iterable[Mapping[str, Any]], refs: Mapping[str, Mapping[str, Any]], scheme: str | None
) -> dict[str, int]:
    """I-L4: every case exists in the reference table on an allowed slice.

    Returns how many T rows sit on each T slice, for the manifest (spec §3.1).
    """
    t_slices: Counter[str] = Counter()
    for r in rows:
        ref = refs.get(r["case_id"])
        if ref is None:
            raise LoadError(f"I-L4: case {r['case_id']!r} is not in the reference table")
        allowed = allowed_slices(r["split"], scheme)
        if ref["slice"] not in allowed:
            raise LoadError(
                f"I-L4: case {r['case_id']!r} has split {r['split']!r} but slice "
                f"{ref['slice']!r} (allowed {sorted(allowed)}, scheme {scheme})"
            )
        if r["split"] == "T":
            t_slices[ref["slice"]] += 1
    return dict(sorted(t_slices.items(), key=lambda kv: kv[0], reverse=True))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise LoadError(f"{path}:{lineno}: not a JSON object")
            out.append(row)
    return out


def read_references(folder: Path) -> dict[str, dict[str, Any]]:
    """The reference table from a frozen split folder (already hash-checked by ``load_frozen``).

    Impressions are kept as published (D-090); M5 normalises them at scoring time (C3).
    """
    path = Path(folder) / REFERENCES_FILE
    out: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(_read_jsonl(path), start=1):
        if set(row) != set(REFERENCE_FIELDS):
            raise LoadError(f"{path}:{i}: fields {sorted(row)} != {sorted(REFERENCE_FIELDS)}")
        for name, typ in REFERENCE_FIELDS.items():
            value = row[name]
            if name in ID_FIELDS and isinstance(value, int) and not isinstance(value, bool):
                row[name] = str(value)
            elif not isinstance(value, typ):
                extra = " or an integer ID" if name in ID_FIELDS else ""
                raise LoadError(f"{path}:{i}: {name} is not {typ.__name__}{extra}")
        if row["slice"] not in SLICES:
            raise LoadError(f"{path}:{i}: slice {row['slice']!r} not in {sorted(SLICES)}")
        if row["case_id"] in out:
            raise LoadError(f"{path}:{i}: repeated case_id {row['case_id']!r}")
        out[row["case_id"]] = row
    return out


def load_pairs(path: Path) -> tuple[list[dict[str, Any]], FileInfo]:
    """``pairs`` mode input (spec §3.10): hash-recorded, its own checks, no schema v1."""
    path = Path(path)
    rows = _read_jsonl(path)
    seen: set[str] = set()
    out = []
    for i, row in enumerate(rows, start=1):
        missing = set(PAIR_REQUIRED) - set(row)
        unknown = set(row) - set(PAIR_REQUIRED) - set(PAIR_OPTIONAL)
        if missing or unknown:
            raise LoadError(f"{path}:{i}: missing {sorted(missing)}, unknown {sorted(unknown)}")
        for name, typ in PAIR_REQUIRED.items():
            if not isinstance(row[name], typ):
                raise LoadError(f"{path}:{i}: {name} is not {typ.__name__}")
        full = {**dict.fromkeys(PAIR_OPTIONAL), **row}
        for name, types in PAIR_OPTIONAL.items():
            value = full[name]
            if isinstance(value, bool) or not isinstance(value, types):
                raise LoadError(f"{path}:{i}: {name} has type {type(value).__name__}")
        if row["pair_id"] in seen:
            raise LoadError(f"{path}:{i}: repeated pair_id {row['pair_id']!r}")
        seen.add(row["pair_id"])
        out.append(full)
    return out, FileInfo(path, len(out), sha256_file(path))


def is_plumbing_only(row: Mapping[str, Any]) -> bool:
    """D-081: image-only rows are plumbing checks, never a reported arm."""
    return row["input_condition"] == "image_only"
