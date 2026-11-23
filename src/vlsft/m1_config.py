"""Read every M1 config key the code depends on and check it equals the implemented rule.

Called at P0 start (so each key lands in ``keys_read.json`` and D-094's re-run rule can flag P0
when one changes) and by the drift test (M1 S4 review MJ-1). A mismatch raises: the code and the
config must change together.
"""

from __future__ import annotations

from typing import Any

from vlsft import copy_measures, donors, prompts
from vlsft.config import Config
from vlsft.data import cohort, groups, labels, monitor, near_dup, split, text

# Keys whose value names a rule in words: the code's own name for the rule it implements.
EXPECTED: dict[str, Any] = {
    "data.cohort.require": list(cohort.REQUIRED_FIELDS),
    "data.views": cohort.VIEWS,
    "data.xxxx.policy": "keep",
    "data.decode.exclude_on": [e.__name__ for e in cohort.DECODE_ERRORS],
    "data.label.normal_regex": labels.NARROW_REGEX,
    "data.label.case_insensitive": True,
    "data.label.max_words": labels.MAX_WORDS,
    "data.dedup.text_key": text.GROUP_KEY_RULE,
    "data.dedup.stop_component_share": groups.STOP_COMPONENT_SHARE,
    "data.dedup.big_group_share": groups.BIG_GROUP_SHARE,
    "data.dedup.placement_log_min_size": groups.PLACEMENT_LOG_MIN_SIZE,
    "near_dup.size": near_dup.SIZE,
    "near_dup.resize": near_dup.RESIZE_RULE,
    "near_dup.ncc_threshold": near_dup.NCC_THRESHOLD,
    "near_dup.phash_max_hamming": near_dup.PHASH_MAX_HAMMING,
    "near_dup.handlook_extra_top": near_dup.HANDLOOK_EXTRA_TOP,
    "near_dup.alarm_share": near_dup.ALARM_SHARE,
    "near_dup.donor_rule_reads": near_dup.DONOR_RULE,
    "split.method": split.METHOD,
    "split.n_folds": split.N_FOLDS,
    "split.slices": dict(split.SHARES),
    "split.fold_map": {
        s: sorted(f for f, x in split.FOLD_MAP.items() if x == s) for s in split.SLICES
    },
    "split.size_tolerance_rel": split.SIZE_TOL_REL,
    "split.normal_share_tolerance_points": split.NORMAL_TOL * 100,
    "split.max_redraws": split.MAX_REDRAWS,
    "split.recipe": split.RECIPE,
    "split.sklearn_min_version": ".".join(str(x) for x in split.SKLEARN_MIN),
    "seeds.split": split.SPLIT_SEED,
    "monitor.n_cases": monitor.N_CASES,
    "prompt.system_text": prompts.SYSTEM_TEXT,
    "prompt.user_template": prompts.USER_TEMPLATE,
    "prompt.image_only_user_text": prompts.IMAGE_ONLY_USER_TEXT,
    "prompt.target_rendered": "<impression>" + prompts.TARGET_SUFFIX,
    "prompt.input_normaliser": "whitespace_only",
    "donors.passes": list(donors.PASSES),
    "donors.max_tries": donors.MAX_TRIES,
    "copy.ngram_n": list(copy_measures.NGRAM_N),
    "copy.headline": "types",
    "copy.calibration_targets": dict(copy_measures.CALIBRATION_TARGETS),
}


class M1ConfigError(ValueError):
    """A config value and the code's rule differ."""


def _norm(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_norm(x) for x in v]
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def check_m1_config(cfg: Config) -> list[str]:
    """``cfg.get`` every key in ``EXPECTED`` and compare; return the keys checked."""
    bad = []
    for key, want in EXPECTED.items():
        got = cfg.get(key)
        if _norm(got) != _norm(want):
            bad.append(f"{key}: config {got!r} != code {want!r}")
    if bad:
        raise M1ConfigError("M1 config and code differ:\n" + "\n".join(bad))
    return sorted(EXPECTED)
