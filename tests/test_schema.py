"""JSONL hand-off schema v1 (M0 spec §2.6, R9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vlsft.schema import (
    CONDITION_TO_VARIANT,
    INPUT_CONDITIONS,
    VARIANT_TO_CONDITION,
    SchemaError,
    read_generations,
    validate_generation_row,
    write_generations,
)


def row(**kw):
    out = {
        "schema_version": 1,
        "run_id": "pilot-gen-A1-s9000-img-c1400-20261123-141502-a3f91c",
        "parent_run": "pilot-train-A1-s9000-lr2e-4-20261123-101502-b1c2d3",
        "checkpoint": "checkpoint-1400",
        "arm": "A1",
        "seed": 9000,
        "case_id": "CXR1_1_IM-0001",
        "split": "V",
        "input_condition": "real",
        "donor_pass": None,
        "donor_case_id": None,
        "frontal_image_id": "CXR1_1_IM-0001-4001",
        "flipped": False,
        "medoid_id": None,
        "output": "No acute cardiopulmonary abnormality.",
        "n_new_tokens": 8,
        "hit_cap": False,
        "starts_with_impression_prefix": False,
        "decoding": {"do_sample": False, "max_new_tokens": 128},
        "seconds": 0.42,
    }
    out.update(kw)
    return out


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "generations.jsonl"
    rows = [row(), row(case_id="CXR2", input_condition="no_image", frontal_image_id=None)]
    assert write_generations(path, rows) == 2
    assert list(read_generations(path)) == rows
    with pytest.raises(FileExistsError):
        write_generations(path, rows)


def test_unknown_and_missing_fields_raise() -> None:
    with pytest.raises(SchemaError, match="unknown fields"):
        validate_generation_row(row(reference="the reference text"))
    bad = row()
    del bad["seed"]
    with pytest.raises(SchemaError, match="missing fields"):
        validate_generation_row(bad)


def test_wrong_version_raises() -> None:
    with pytest.raises(SchemaError, match="schema_version"):
        validate_generation_row(row(schema_version=99))


def test_v2_two_view_rows_validate_and_reject_inconsistent() -> None:
    v2_two = row(schema_version=2, lateral_image_id="lat_sha_1", n_views=2)
    v2_one = row(schema_version=2, lateral_image_id=None, n_views=1)
    v2_noimg = row(
        schema_version=2,
        input_condition="no_image",
        frontal_image_id=None,
        lateral_image_id=None,
        n_views=0,
    )
    for r in (v2_two, v2_one, v2_noimg):
        validate_generation_row(r)
    with pytest.raises(SchemaError, match="missing fields"):
        validate_generation_row(row(schema_version=2))
    with pytest.raises(SchemaError, match="n_views"):
        validate_generation_row(row(schema_version=2, lateral_image_id="lat_sha_1", n_views=1))
    with pytest.raises(SchemaError, match="no_image"):
        validate_generation_row(
            row(
                schema_version=2,
                input_condition="no_image",
                frontal_image_id=None,
                lateral_image_id="lat_sha_1",
                n_views=0,
            )
        )


@pytest.mark.parametrize("condition", sorted(INPUT_CONDITIONS))
def test_every_condition_is_accepted(condition: str) -> None:
    extra = {
        "donor": {"donor_pass": "opposite_label", "donor_case_id": "CXR9"},
        "flipped": {"flipped": True},
        "medoid": {"medoid_id": "CXR77"},
    }.get(condition, {})
    validate_generation_row(row(input_condition=condition, **extra))


def test_other_conditions_rejected() -> None:
    with pytest.raises(SchemaError, match="input_condition"):
        validate_generation_row(row(input_condition="text_only"))


def test_donor_fields_consistent() -> None:
    with pytest.raises(SchemaError, match="donor"):
        validate_generation_row(row(input_condition="donor"))
    with pytest.raises(SchemaError, match="own donor"):
        validate_generation_row(
            row(input_condition="donor", donor_pass="same_label", donor_case_id="CXR1_1_IM-0001")
        )


def test_bool_is_not_an_int() -> None:
    with pytest.raises(SchemaError, match="seed"):
        validate_generation_row(row(seed=True))


def test_variant_codes_map_one_to_one() -> None:
    assert set(VARIANT_TO_CONDITION.values()) == set(INPUT_CONDITIONS)
    assert len(CONDITION_TO_VARIANT) == len(VARIANT_TO_CONDITION)
