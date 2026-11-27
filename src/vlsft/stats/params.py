"""Config wrappers: the only place M2 reads config keys or calls ``vlsft.seeds.stream`` (spec M2
§2, §3; D-029, D-158, D-163).

Each wrapper reads its keys (flagged values, nothing research-valued hard-coded), draws its own
named seed stream, and calls a pure function. Units: the decider's resample unit comes from the
config; the other unit is computed beside it, report-only (D-163).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import scipy

from vlsft.config import Config
from vlsft.seeds import stream
from vlsft.stats.ceiling import CeilingResult, CeilingRun, ceiling_hit
from vlsft.stats.contrast import ContrastResult, paired_contrast, paired_intervals
from vlsft.stats.errors import StatsError
from vlsft.stats.loss import loss_differences
from vlsft.stats.lrcheck import LRDecision, LRRun, choose_lr
from vlsft.stats.shadow import shadow_replay

PERM_BATCH = 10_000  # I-P6 (memory bound; coding, Tier 2)
UNITS = ("duplicate_group", "case")
COMPARATOR_OFFSETS = {"final_minus_1": 1.0}


def _units(unit: str, group_ids: Any, case_ids: Any) -> tuple[Any, Any]:
    """(decider clusters, report-only clusters)."""
    if unit == "duplicate_group":
        return group_ids, case_ids
    if unit == "case":
        return case_ids, group_ids
    raise StatsError(f"unknown resample unit {unit!r}; allowed {UNITS}")


# Ask 2 (D-201-D-205): the rule each gap key names is the one `choose_lr` implements. Any other
# value refuses, so a config can never claim a rule the code does not apply.
IDENTICAL_DELTA_RULE = "undetermined_degenerate_p1_descriptive"  # D-209 (C+)
IMPLEMENTED_GAP_RULES = {
    "lrcheck.vetoed_default": "nan_next_lower_nolearn_both_sides_stop_else_argmin_tie_lower",
    "lrcheck.single_survivor": "take_no_extend",
    "lrcheck.edge_value_loses": "keep_original_grid_choice",
    "lrcheck.step_down_no_unflagged_lower": "original_if_rule6_choice_else_lowest_reached",
    "lrcheck.step_down_extended_grid": "skip_vetoed_cap2_then_g4a",
    "lrcheck.seed_gap_definition": "d087_best_vs_best_frozen_pairs_s8000_veto_once",
}


def check_gap_rules(cfg: Config) -> None:
    """Read every Ask 2 gap key (a ``???`` raises ``MissingValueError``) and refuse a value the
    code doesn't implement."""
    for key, implemented in IMPLEMENTED_GAP_RULES.items():
        value = cfg.get(key)
        if value != implemented:
            raise StatsError(f"{key} = {value!r}, but the code implements {implemented!r}")


def lr_check(
    cfg: Config,
    runs: Sequence[LRRun],
    *,
    seed_gap: float | None,
    extended_by_this_arm: bool,
    group_ids: Any,
    case_ids: Any,
    seed_gap_extension: float | None = None,
    extra_vetoes: Mapping[float, str] | None = None,
    no_learning_reproduced: Sequence[float] = (),
) -> LRDecision:
    """Guide §4 rule with D-067, D-087, D-098, D-163 and Ask 2 D-201-D-205 (stream
    ``bootstrap/lr_check``)."""
    check_gap_rules(cfg)
    decider, report = _units(cfg.get("lrcheck.resample_unit"), group_ids, case_ids)
    return choose_lr(
        runs,
        default_lr=cfg.get("lrcheck.default_lr"),
        edge_values=cfg.get("lrcheck.edge_values"),
        original_grid=cfg.get("lrcheck.grid"),
        seed_gap=seed_gap,
        clusters=decider,
        report_clusters=report,
        n_resamples=cfg.get("lrcheck.compare_resamples"),
        level=cfg.get("lrcheck.compare_ci_level"),
        rng=stream(cfg, "bootstrap", "lr_check"),
        no_learning_epoch=cfg.get("lrcheck.no_learning_epoch"),
        step_down_flag=cfg.get("lrcheck.step_down_flag"),
        step_down_max=cfg.get("lrcheck.step_down_max"),
        extended_by_this_arm=extended_by_this_arm,
        seed_gap_extension=seed_gap_extension,
        extra_vetoes=extra_vetoes,
        no_learning_reproduced=no_learning_reproduced,
    )


def ceiling_check(
    cfg: Config,
    runs: Mapping[int, CeilingRun],
    *,
    ceiling_epoch: float,
    group_ids: Any,
    case_ids: Any,
) -> CeilingResult:
    """D-111 items 3 and 7 (stream ``bootstrap/ceiling_hit_e5_vs_e4``)."""
    decider, report = _units(cfg.get("ceiling_hit.resample_unit"), group_ids, case_ids)
    comp = cfg.get("ceiling_hit.comparator_epoch")
    if comp not in COMPARATOR_OFFSETS:
        raise StatsError(f"unknown comparator epoch {comp!r}")
    return ceiling_hit(
        runs,
        ceiling_epoch=ceiling_epoch,
        comparator_offset=COMPARATOR_OFFSETS[comp],
        clusters=decider,
        report_clusters=report,
        n_resamples=cfg.get("ceiling_hit.resamples"),
        level=cfg.get("ceiling_hit.ci_level"),
        rng=stream(cfg, "bootstrap", "ceiling_hit_e5_vs_e4"),
    )


def final_contrast(
    cfg: Config,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    group_ids: Any,
    trusted: Mapping[str, bool] | None = None,
) -> ContrastResult:
    """The F8 row per primary (D-038, D-100, D-145, D-163); streams ``bootstrap/final_intervals``
    and ``permutation/sign_flip_confirmatory``."""
    if cfg.get("stats.resample_unit") != "duplicate_group":
        raise StatsError("D-100: the confirmatory contrast resamples D-037 groups")
    if (rule := cfg.get("stats.identical_delta_verdict")) != IDENTICAL_DELTA_RULE:
        raise StatsError(
            f"stats.identical_delta_verdict = {rule!r}, but the code implements "
            f"{IDENTICAL_DELTA_RULE!r}"
        )
    margins = cfg.get("analysis.margins.primary")
    res = paired_contrast(
        a,
        b,
        clusters=group_ids,
        margins={m: margins[m] for m in a},
        alpha=cfg.get("analysis.alpha"),
        ci_level=cfg.get("stats.ci_level"),
        ci_method=cfg.get("stats.ci_method"),
        tost_methods=cfg.get("stats.tost_methods"),
        n_boot=cfg.get("stats.bootstrap_resamples"),
        n_perm=cfg.get("stats.permutation_resamples"),
        perm_batch=PERM_BATCH,
        rng_boot=stream(cfg, "bootstrap", "final_intervals"),
        rng_perm=stream(cfg, "permutation", "sign_flip_confirmatory"),
        trusted=trusted,
    )
    res.provenance.update(  # I-C5 (review F-9)
        seed_uses={"bootstrap": "final_intervals", "permutation": "sign_flip_confirmatory"},
        seeds={
            "bootstrap": cfg.get("seeds.bootstrap"),
            "permutation": cfg.get("seeds.permutation"),
        },
        scipy=scipy.__version__,
        perm_batch=PERM_BATCH,
    )
    return res


def shadow_check(
    cfg: Config,
    *,
    curve: Sequence[float],
    monitor: Mapping[int, Mapping[str, Any]],
    val_losses: Mapping[int, tuple[Any, Any]],
    group_ids: Any,
    case_ids: Any,
    monitor_group_ids: Any = None,
    metrics: Sequence[str] | None = None,
) -> dict[str, Any]:
    """D-031: replay the curve; where a pick differs, compare the two checkpoints on the monitor
    and on val loss. Stream ``bootstrap/shadow_check`` (in ``code/`` main from 5f1a6a0).

    ``monitor``: checkpoint index -> {metric: per-case scores on the 64 monitor cases}. Every
    metric is a per-case value whose case mean is the reported rate, so a set-level rate (e.g. the
    template rate) is recomputed on each resampled set (D-210).
    ``monitor_group_ids``: the D-037 group of each monitor case, in the same order; required when
    ``shadow.monitor_resample_unit`` is ``duplicate_group`` (D-210).
    ``metrics``: a subset of ``shadow.monitor_metrics`` when one cannot be computed (e.g. the
    P7 monitor job without its copy stage); the caller reports which were left out.
    ``val_losses``: checkpoint index -> (per-case NLL, tokens) on V. The val-loss gap uses the LR
    check's unit (``lrcheck.resample_unit``; D-163) with the other unit beside it (review F-1).
    """
    rng = stream(cfg, "bootstrap", "shadow_check")
    configured = list(cfg.get("shadow.monitor_metrics"))
    if metrics is None:
        metrics = configured
    elif not metrics or set(metrics) - set(configured):
        raise StatsError(f"metrics {list(metrics)} must be a non-empty subset of {configured}")
    n_mon = cfg.get("shadow.monitor_resamples")
    n_loss = cfg.get("shadow.loss_gap_resamples")
    level = cfg.get("shadow.ci_level")
    mon_unit = cfg.get("shadow.monitor_resample_unit")
    if mon_unit not in ("case", "duplicate_group"):
        raise StatsError(f"unknown monitor resample unit {mon_unit!r}")
    if mon_unit == "duplicate_group" and monitor_group_ids is None:
        raise StatsError("shadow.monitor_resample_unit is duplicate_group: pass monitor_group_ids")
    decider, report = _units(cfg.get("lrcheck.resample_unit"), group_ids, case_ids)
    res = shadow_replay(curve, cfg.get("shadow.patience"), cfg.get("shadow.threshold"))
    out: dict[str, Any] = {"replay": res, "comparisons": {}}
    for p, r in res.replays.items():
        if not res.differs[p]:
            continue
        x, y = r.pick, res.rule
        a = {m: monitor[x][m] for m in metrics}
        b = {m: monitor[y][m] for m in metrics}
        n_cases = len(next(iter(a.values())))
        if mon_unit == "case":
            mon_clusters: Any = list(range(n_cases))
        else:
            mon_clusters = list(monitor_group_ids)
            if len(mon_clusters) != n_cases:
                raise StatsError(
                    f"{len(mon_clusters)} monitor group IDs for {n_cases} monitor cases"
                )
        mon = paired_intervals(a, b, clusters=mon_clusters, n_resamples=n_mon, level=level, rng=rng)
        gaps = {
            name: loss_differences(
                {x: val_losses[x], y: val_losses[y]},
                [(x, y)],
                clusters=cl,
                n_resamples=n_loss,
                level=level,
                rng=rng,
            )[(x, y)]
            for name, cl in (("decider", decider), ("report_only", report))
        }
        out["comparisons"][p] = {"monitor": mon, "val_loss_gap": gaps}
    return out
