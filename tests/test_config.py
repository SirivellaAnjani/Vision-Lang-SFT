"""Config loader and validator (M0 spec §2.1, C1-C13; D-158 for C5)."""

from __future__ import annotations

import copy

import pytest

from conftest import CONFIGS, leaf, minimal_arm, minimal_base
from vlsft.config import (
    ConfigError,
    MissingValueError,
    NotFinalError,
    load_config,
    pilot_banner,
    requires_decided,
)


def test_minimal_config_loads_in_pilot(write_cfg) -> None:
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    assert cfg.get("arm.label") == "Bt"
    assert cfg.get("plain") == 3
    assert [leaf.key for leaf in cfg.placeholders()] == ["thresholds.p4_max"]


@pytest.mark.parametrize("status", ["spec", "decided", "candidate", "open", "pending"])
def test_every_status_word_is_accepted(write_cfg, status: str) -> None:
    base = minimal_base()
    base["thresholds"]["p4_max"] = leaf(0.5, status)
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    assert cfg.leaf("thresholds.p4_max").status == status


def test_unknown_status_raises(write_cfg) -> None:
    base = minimal_base()
    base["thresholds"]["p4_max"]["status"] = "maybe"
    with pytest.raises(ConfigError, match="unknown status"):
        load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)


def test_decided_without_decision_number_raises(write_cfg) -> None:
    base = minimal_base()
    del base["seeds"]["split"]["decision"]
    with pytest.raises(ConfigError, match="D-###"):
        load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)


def test_missing_and_unknown_labels_raise(write_cfg) -> None:
    base = minimal_base()
    del base["seeds"]["split"]["source"]
    with pytest.raises(ConfigError, match="missing labels"):
        load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    base = minimal_base()
    base["seeds"]["split"]["colour"] = "red"
    with pytest.raises(ConfigError, match="unknown labels"):
        load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)


def test_non_pilot_refuses_on_reading_a_placeholder_and_names_it(write_cfg) -> None:
    # D-262: a non-pilot load succeeds; reading a non-final key refuses and names it.
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="main", pilot=False)
    assert cfg.get("seeds.split") == 42  # a decided key reads fine
    with pytest.raises(NotFinalError, match=r"thresholds\.p4_max is candidate.*D-262"):
        cfg.get("thresholds.p4_max")
    assert "thresholds.p4_max" not in cfg.keys_read
    with pytest.raises(NotFinalError, match="P7 refuses"):
        requires_decided(cfg, "P7", ["thresholds.p4_max"])
    pilot = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    assert pilot.get("thresholds.p4_max") is not None  # the pilot still reads placeholders


def test_pilot_flag_only_in_pilot_and_fixes_stages(write_cfg) -> None:
    paths = write_cfg(minimal_base(), minimal_arm())
    load_config(*paths, stage="fixes", pilot=True)
    with pytest.raises(ConfigError, match="--pilot"):
        load_config(*paths, stage="main", pilot=True)


def test_missing_value_loads_but_raises_when_read(write_cfg) -> None:
    base = minimal_base()
    base["thresholds"]["p8_grid"] = leaf("???", "open")
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    assert "thresholds.p8_grid" in [leaf.key for leaf in cfg.placeholders()]
    with pytest.raises(MissingValueError, match="needed by P0"):
        cfg.get("thresholds.p8_grid")


def test_decided_or_spec_key_cannot_be_missing(write_cfg) -> None:
    base = minimal_base()
    base["seeds"]["split"] = leaf("???")
    with pytest.raises(ConfigError, match="can't be"):
        load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)


def test_arm_file_may_not_set_shared_or_unknown_keys(write_cfg) -> None:
    arm = minimal_arm()
    arm["seeds"] = {"split": leaf(43)}
    with pytest.raises(ConfigError, match=r"shared key 'seeds\.split'"):
        load_config(*write_cfg(minimal_base(), arm), stage="pilot", pilot=True)
    arm = minimal_arm()
    arm["merger"] = {"lr": leaf(1e-5)}
    with pytest.raises(ConfigError, match=r"unknown key 'merger\.lr'"):
        load_config(*write_cfg(minimal_base(), arm), stage="pilot", pilot=True)


@pytest.mark.parametrize(
    ("key", "value"),
    [("lora.use_dora", True), ("prompt.include_indication", True), ("adapter.family", "ia3")],
)
def test_ablation_switches_only_in_ablation_stage(write_cfg, key: str, value) -> None:
    base = minimal_base()
    section, name = key.split(".")
    base[section][name] = leaf(value, "spec" if key == "adapter.family" else "decided")
    paths = write_cfg(base, minimal_arm())
    with pytest.raises(ConfigError, match="ablation-only"):
        load_config(*paths, stage="pilot", pilot=True)


def test_ablation_stage_allows_the_switch(write_cfg) -> None:
    base = minimal_base()
    base["lora"]["use_dora"] = leaf(True)
    base["thresholds"]["p4_max"] = leaf(0.5)
    cfg = load_config(*write_cfg(base, minimal_arm()), stage="ablation", pilot=False)
    assert cfg.get("lora.use_dora") is True


def test_requires_decided_refuses_even_in_pilot(write_cfg) -> None:
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    requires_decided(cfg, "P7", ["seeds.split"])
    with pytest.raises(NotFinalError, match="P7 refuses"):
        requires_decided(cfg, "P7", ["seeds.split", "thresholds.p4_max"])


def test_keys_read_are_recorded(write_cfg) -> None:
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    cfg.get("seeds.split")
    cfg.get("plain")
    assert cfg.keys_read == {"seeds.split", "plain"}


def test_cfg6_ignores_run_id_and_changes_with_values(write_cfg) -> None:
    base = minimal_base()
    cfg_a = load_config(*write_cfg(base, minimal_arm()), stage="pilot", pilot=True)
    with_id = copy.deepcopy(base)
    with_id["run"]["id"] = "pilot-train-Bt-s9000-x-20261123-141502-abcdef"
    cfg_b = load_config(*write_cfg(with_id, minimal_arm()), stage="pilot", pilot=True)
    assert cfg_a.cfg6() == cfg_b.cfg6()
    changed = copy.deepcopy(base)
    changed["thresholds"]["p4_max"] = leaf(0.6, "candidate")
    cfg_c = load_config(*write_cfg(changed, minimal_arm()), stage="pilot", pilot=True)
    assert cfg_c.cfg6() != cfg_a.cfg6()


def test_pilot_banner_lists_placeholders(write_cfg) -> None:
    cfg = load_config(*write_cfg(minimal_base(), minimal_arm()), stage="pilot", pilot=True)
    banner = pilot_banner(cfg)
    assert "PILOT RUN: 1 placeholder" in banner
    assert "thresholds.p4_max" in banner


@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_repo_configs_load_for_each_arm(arm: str) -> None:
    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / f"{arm}.yaml", stage="pilot", pilot=True
    )
    assert cfg.get("arm.label") == arm
    assert cfg.get("passes.medoid") is (arm == "A1")
    assert cfg.get("seeds.split") == 42
    assert cfg.get("lrcheck.deadline_instant") == "2026-12-18T23:59:59-05:00"
    with pytest.raises(MissingValueError):
        cfg.get("split_rule.power_grid.sd_case")


@pytest.mark.parametrize("arm", ["A1", "Bt"])
def test_repo_config_main_stage_reads_only_decided_training_keys(arm) -> None:
    # D-262 & D-283: every key training and scoring read is decided; unused candidates still refuse.
    from vlsft.train import require_train_keys

    cfg = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / f"{arm}.yaml", stage="main", pilot=False
    )
    require_train_keys(cfg, "main training")
    assert cfg.get("optim.lr") == 2.0e-4  # P7 FINAL, both arms (D-262)
    assert (cfg.get("train.per_device_batch"), cfg.get("train.grad_accum")) == (16, 1)
    assert cfg.get("sched.type") == "cosine" and cfg.get("train.epochs") == 5
    assert cfg.get("seeds.main") == [1000, 2000, 3000, 4000, 5000]
    assert cfg.get("scoring.green.parse_rule") == "strict_template_v2"  # D-283
    assert cfg.get("scoring.too_short.as_missing") is False  # D-283
    with pytest.raises(NotFinalError, match=r"prompt\.image_only_user_text"):
        cfg.get("prompt.image_only_user_text")
    with pytest.raises(MissingValueError):
        cfg.get("split_rule.power_grid.sd_case")
