"""Generation→scoring JSONL hand-off, schema version 1 (M0 spec §2.6).

Generation rows never carry the reference text; the scorer joins it by ``case_id`` from the frozen
inputs. Loading raises on an unknown field, a missing field, a wrong type or a wrong version.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SCHEMA_VERSION_TWO_VIEW = 2  # ablation A27 (D-252): adds lateral_image_id and n_views
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION, SCHEMA_VERSION_TWO_VIEW)

# C-1 hooks (plan §5 v5 box) plus no_image (planning/nice_to_have.md l.242).
INPUT_CONDITIONS = frozenset(
    {"real", "no_image", "donor", "flipped", "zero_shot", "medoid", "image_only"}
)
DONOR_PASSES = frozenset({"opposite_label", "same_label"})  # D-039
SPLITS = frozenset({"R", "V", "T"})

# Run-ID variant codes <-> input_condition names (R9).
VARIANT_TO_CONDITION: Mapping[str, str] = {
    "img": "real",
    "noimg": "no_image",
    "mism": "donor",
    "flip": "flipped",
    "medoid": "medoid",
    "zs": "zero_shot",
    "imgonly": "image_only",
}
CONDITION_TO_VARIANT: Mapping[str, str] = {v: k for k, v in VARIANT_TO_CONDITION.items()}

_NONE = type(None)
GENERATION_FIELDS: Mapping[str, tuple[type, ...]] = {
    "schema_version": (int,),
    "run_id": (str,),
    "parent_run": (str, _NONE),
    "checkpoint": (str, _NONE),
    "arm": (str,),
    "seed": (int,),
    "case_id": (str,),
    "split": (str,),
    "input_condition": (str,),
    "donor_pass": (str, _NONE),
    "donor_case_id": (str, _NONE),
    "frontal_image_id": (str, _NONE),
    "flipped": (bool,),
    "medoid_id": (str, _NONE),
    "output": (str,),
    "n_new_tokens": (int,),
    "hit_cap": (bool,),
    "starts_with_impression_prefix": (bool,),
    "decoding": (dict,),
    "seconds": (float, int),
}
GENERATION_FIELDS_V2: Mapping[str, tuple[type, ...]] = {
    **GENERATION_FIELDS,
    "lateral_image_id": (str, _NONE),
    "n_views": (int,),
}
FIELDS_BY_VERSION: Mapping[int, Mapping[str, tuple[type, ...]]] = {
    SCHEMA_VERSION: GENERATION_FIELDS,
    SCHEMA_VERSION_TWO_VIEW: GENERATION_FIELDS_V2,
}


class SchemaError(ValueError):
    """A JSONL row breaks the hand-off schema."""


def _type_ok(value: Any, allowed: tuple[type, ...]) -> bool:
    if isinstance(value, bool) and bool not in allowed:
        return False  # bool is an int subclass; don't let True pass as a seed or count
    return isinstance(value, allowed)


def validate_generation_row(row: Mapping[str, Any]) -> None:
    if "schema_version" not in row:
        raise SchemaError("missing fields ['schema_version']")
    sv = row["schema_version"]
    if not _type_ok(sv, (int,)) or sv not in FIELDS_BY_VERSION:
        raise SchemaError(
            f"schema_version {sv!r}; this code reads {list(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    spec = FIELDS_BY_VERSION[sv]
    fields = set(row)
    unknown = fields - set(spec)
    missing = set(spec) - fields
    if unknown:
        raise SchemaError(f"unknown fields {sorted(unknown)}")
    if missing:
        raise SchemaError(f"missing fields {sorted(missing)}")
    for name, allowed in spec.items():
        if not _type_ok(row[name], allowed):
            raise SchemaError(f"{name}: {type(row[name]).__name__} not allowed")
    if row["split"] not in SPLITS:
        raise SchemaError(f"split {row['split']!r} not in {sorted(SPLITS)}")
    condition = row["input_condition"]
    if condition not in INPUT_CONDITIONS:
        raise SchemaError(f"input_condition {condition!r} not in {sorted(INPUT_CONDITIONS)}")
    is_donor = condition == "donor"
    if is_donor != (row["donor_pass"] is not None) or is_donor != (
        row["donor_case_id"] is not None
    ):
        raise SchemaError(
            "donor_pass and donor_case_id are set exactly when input_condition is donor"
        )
    if is_donor and row["donor_pass"] not in DONOR_PASSES:
        raise SchemaError(f"donor_pass {row['donor_pass']!r} not in {sorted(DONOR_PASSES)}")
    if is_donor and row["donor_case_id"] == row["case_id"]:
        raise SchemaError("a case can't be its own donor")
    if row["flipped"] != (condition == "flipped"):
        raise SchemaError("flipped is true exactly when input_condition is flipped")
    if (condition == "medoid") != (row["medoid_id"] is not None):
        raise SchemaError("medoid_id is set exactly when input_condition is medoid")
    if sv == SCHEMA_VERSION_TWO_VIEW:
        n_views = row["n_views"]
        if n_views not in (0, 1, 2):
            raise SchemaError(f"n_views {n_views!r} must be 0, 1, or 2")
        if condition == "no_image":
            if row["frontal_image_id"] is not None or row["lateral_image_id"] is not None:
                raise SchemaError(
                    "no_image v2 row must have null frontal_image_id/lateral_image_id"
                )
            if n_views != 0:
                raise SchemaError(f"no_image v2 row must have n_views=0, got {n_views}")
        elif condition == "real":
            if row["frontal_image_id"] is None:
                raise SchemaError("real v2 row must have non-null frontal_image_id")
            want_views = 2 if row["lateral_image_id"] is not None else 1
            if n_views != want_views:
                raise SchemaError(f"real v2 row n_views={n_views}, expected {want_views}")
        else:
            raise SchemaError(
                f"schema_version 2 supports only 'real'/'no_image' (D-252), got {condition!r}"
            )


def write_generations(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Validate every row first, then write; refuses to overwrite an existing file.

    Validating first means a bad row never leaves a partial file behind (review m-8).
    """
    checked = list(rows)
    for i, row in enumerate(checked):
        try:
            validate_generation_row(row)
        except SchemaError as exc:
            raise SchemaError(f"row {i}: {exc}") from exc
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for row in checked:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return len(checked)


def read_generations(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                validate_generation_row(row)
            except SchemaError as exc:
                raise SchemaError(f"{path}:{lineno}: {exc}") from exc
            yield row
