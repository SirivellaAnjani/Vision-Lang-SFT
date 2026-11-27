"""The M1 config keys (D-174) equal the constants the code uses, so neither can drift alone."""

from __future__ import annotations

import pytest

from conftest import CONFIGS
from vlsft import copy_measures, donors, prompts
from vlsft.config import load_config
from vlsft.data import groups, labels, monitor, near_dup
from vlsft.seeds import USE_INDEX


@pytest.fixture(scope="module")
def cfg():
    return load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="pilot", pilot=True
    )


def test_label_rule(cfg) -> None:
    assert cfg.get("data.label.normal_regex") == labels.NARROW_REGEX
    assert cfg.get("data.label.max_words") == labels.MAX_WORDS
    assert cfg.get("data.label.case_insensitive") is True


def test_groups_and_near_dup(cfg) -> None:
    assert cfg.get("data.dedup.stop_component_share") == groups.STOP_COMPONENT_SHARE
    assert cfg.get("data.dedup.big_group_share") == groups.BIG_GROUP_SHARE
    assert cfg.get("data.dedup.placement_log_min_size") == groups.PLACEMENT_LOG_MIN_SIZE
    assert cfg.get("near_dup.size") == near_dup.SIZE
    assert cfg.get("near_dup.ncc_threshold") == near_dup.NCC_THRESHOLD
    assert cfg.get("near_dup.phash_max_hamming") == near_dup.PHASH_MAX_HAMMING
    assert cfg.get("near_dup.handlook_extra_top") == near_dup.HANDLOOK_EXTRA_TOP
    assert cfg.get("near_dup.alarm_share") == near_dup.ALARM_SHARE


def test_split(cfg) -> None:
    pytest.importorskip("sklearn")
    from vlsft.data import split

    assert cfg.get("split.slices") == split.SHARES
    fm = cfg.get("split.fold_map")
    assert {f: s for s, fs in fm.items() for f in fs} == split.FOLD_MAP
    assert cfg.get("split.size_tolerance_rel") == split.SIZE_TOL_REL
    assert cfg.get("split.normal_share_tolerance_points") / 100 == split.NORMAL_TOL
    assert cfg.get("split.max_redraws") == split.MAX_REDRAWS
    assert cfg.get("seeds.split") == split.SPLIT_SEED
    assert split.parse_version(cfg.get("split.sklearn_min_version")) == split.SKLEARN_MIN


def test_prompt_and_monitor(cfg) -> None:
    assert cfg.get("prompt.system_text") == prompts.SYSTEM_TEXT
    assert cfg.get("prompt.user_template") == prompts.USER_TEMPLATE
    assert cfg.get("prompt.image_only_user_text") == prompts.IMAGE_ONLY_USER_TEXT
    assert cfg.get("prompt.target_rendered") == "<impression>" + prompts.TARGET_SUFFIX
    assert cfg.get("monitor.n_cases") == monitor.N_CASES


def test_donors_and_copy(cfg) -> None:
    assert tuple(cfg.get("donors.passes")) == donors.PASSES
    assert set(cfg.get("donors.passes")) <= set(USE_INDEX["donor_map"])
    assert cfg.get("donors.max_tries") == donors.MAX_TRIES
    assert tuple(cfg.get("copy.ngram_n")) == copy_measures.NGRAM_N
    assert cfg.get("copy.calibration_targets") == copy_measures.CALIBRATION_TARGETS


def test_medoid_method_and_final_scheme(cfg) -> None:
    from vlsft.data import medoid

    assert cfg.get("medoid.method") == medoid.METHOD  # D-185
    # D-196 item 2: S-1 is not applied; T10 joins the test set (was ??? until 2026-11-27).
    assert cfg.get("split.final_scheme") == "60_10_30"


def test_positive_control_fill_order_matches_the_code(cfg) -> None:
    """D-198: FP (specific) -> FN -> laterality -> generic; the code's pass order is TYPES."""
    from vlsft import positive_control

    token = {
        "false_positive": "fp1",
        "false_negative": "fn",
        "laterality_swap": "lat",
        "false_positive_generic": "fp2",
    }
    order = cfg.get("analysis.positive_control")["fill_order"]
    assert tuple(token[t] for t in order) == positive_control.TYPES


def test_secondary_margins_have_no_separate_entity_f1(cfg) -> None:
    """D-172 R4(a): entity F1 is radgraph_simple, reported once."""
    margins = cfg.get("analysis.margins.secondary_reference")
    assert "radgraph_entity_f1" not in margins
    assert "radgraph_simple" in margins


def test_max_grad_norm_is_d213(cfg) -> None:
    leaf = cfg.leaf("optim.max_grad_norm")
    assert (leaf.value, leaf.status, leaf.decision) == (1.0, "decided", "D-213")


def test_check_m1_config_passes_and_records_every_key(cfg) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("sklearn")
    from vlsft.m1_config import EXPECTED, check_m1_config

    keys = check_m1_config(cfg)
    assert set(keys) == set(EXPECTED)
    assert set(EXPECTED) <= set(cfg.keys_read)  # D-094: P0 records what it read


def test_check_m1_config_refuses_a_changed_value(cfg) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("sklearn")
    from vlsft.m1_config import M1ConfigError, check_m1_config

    class Changed:
        def get(self, key):
            return ["findings", "impression"] if key == "data.cohort.require" else cfg.get(key)

    with pytest.raises(M1ConfigError, match=r"data.cohort.require"):
        check_m1_config(Changed())
