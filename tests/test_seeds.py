"""Seeds and sub-streams (M0 spec §2.4; D-087, D-089, D-158)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import CONFIGS, leaf, minimal_arm, minimal_base
from vlsft.config import load_config
from vlsft.seeds import (
    USE_INDEX,
    SeedError,
    check_distinct,
    seeds_json,
    sklearn_seed,
    stream,
)


@pytest.fixture
def cfg():
    return load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "Bt.yaml", stage="pilot", pilot=True
    )


def test_repo_seeds_are_the_approved_values(cfg) -> None:
    values = seeds_json(cfg, run_seed=9000)["seeds"]
    assert values["split"] == 42
    assert values["main"] == [1000, 2000, 3000, 4000, 5000]
    assert values["pilot"] == [8000, 9000]
    assert [values[p] for p in USE_INDEX] == [
        7001,
        7002,
        7003,
        7004,
        7005,
        7006,
        7007,
        7008,
        7009,
        7010,
    ]


def test_every_purpose_has_a_config_key(cfg) -> None:
    for purpose in USE_INDEX:
        assert isinstance(cfg.get(f"seeds.{purpose}"), int)


def test_two_uses_of_one_purpose_give_different_streams(cfg) -> None:
    a = stream(cfg, "donor_map", "opposite_label").integers(0, 2**32, size=8)
    b = stream(cfg, "donor_map", "same_label").integers(0, 2**32, size=8)
    assert not np.array_equal(a, b)


def test_a_named_use_is_reproducible(cfg) -> None:
    a = stream(cfg, "bootstrap", "s1_case_bootstrap").integers(0, 2**32, size=8)
    b = stream(cfg, "bootstrap", "s1_case_bootstrap").integers(0, 2**32, size=8)
    assert np.array_equal(a, b)
    expected = np.random.default_rng(np.random.SeedSequence(7003, spawn_key=(1,)))
    assert np.array_equal(a, expected.integers(0, 2**32, size=8))


def test_sklearn_seed_is_a_32_bit_int(cfg) -> None:
    value = sklearn_seed(cfg, "monitor_subset", "draw")
    assert isinstance(value, int)
    assert 0 <= value < 2**32


def test_unknown_purpose_or_use_raises(cfg) -> None:
    with pytest.raises(SeedError):
        stream(cfg, "dropout", "x")
    with pytest.raises(SeedError):
        stream(cfg, "donor_map", "third_pass")


def test_shared_integer_raises() -> None:
    with pytest.raises(SeedError, match="used by both"):
        check_distinct({"split": 42, "main": [1000], "pilot": [8000], "donor_map": 1000})


def test_split_redraw_collision_raises() -> None:
    with pytest.raises(SeedError, match="re-draw"):
        check_distinct({"split": 42, "main": [1000], "pilot": [8000], "bootstrap": 43})


def test_run_seed_must_be_main_or_pilot(cfg) -> None:
    assert seeds_json(cfg, run_seed=1000)["run_seed"] == 1000
    with pytest.raises(SeedError, match="neither a main nor a pilot"):
        seeds_json(cfg, run_seed=1234)


def test_bool_is_not_a_seed(write_cfg) -> None:
    base = minimal_base()
    base["seeds"]["donor_map"] = leaf(True)
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    with pytest.raises(SeedError):
        seeds_json(cfg, run_seed=None)
