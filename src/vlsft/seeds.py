"""Seeds: one integer per purpose, one stream per named use (M0 spec §2.4; D-087, D-089, D-158).

``stream(cfg, purpose, use)`` returns ``np.random.default_rng(SeedSequence(seed, spawn_key=(i,)))``,
where ``i = USE_INDEX[purpose][use]``. NumPy recommends deriving streams with ``SeedSequence``
rather than ``seed + k`` (research/split_seed_choice_research.md §E, quoting NumPy).

``USE_INDEX`` is append-only: never renumber or remove a use, or old runs stop being reproducible.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vlsft.config import Config

# Auxiliary purposes (D-158) and their named uses. Append-only.
USE_INDEX: Mapping[str, Mapping[str, int]] = {
    "donor_map": {"opposite_label": 0, "same_label": 1, "p2_plumbing": 2},  # D-039; 2: D-174
    "monitor_subset": {"draw": 0},  # D-113
    "bootstrap": {
        "ceiling_hit_e5_vs_e4": 0,
        "s1_case_bootstrap": 1,
        "final_intervals": 2,
        "lr_check": 3,
        "shadow_check": 4,  # D-031 shadow replay (code-lane-2 P2, appended 2026-11-22)
        "sched_readouts": 5,  # D-220 readouts (a)-(d) (track readout-c, appended 2026-11-27)
        "p7_monitor": 6,  # P7 monitor extras + pick stability (bt-monitor-score, 2026-11-27)
        "d023_case_bootstrap": 7,  # D-231 D-023 read (track m6, appended 2026-11-27)
        "p8_extras": 8,  # P8 medoid triad + D-086 1.05 readouts (track p8-guards, 2026-11-30)
        "a26_ablation": 9,  # A26 adaptive fine-tuning paired analysis (D-229, 2026-12-01)
        # Final analysis (track final-analysis-code, appended after a26_ablation on gem-main).
        # One index draw per contrast family, shared by every interval of that family (I-R2):
        # type (i) keeps final_intervals; the gate, C-2 split, views, and §7.5a reuse
        # their family's.
        "type_ii": 10,  # D-135 type (ii) case-level intervals and TOST (Bt vs A1)
        "mismatched": 11,  # D-134/D-245 pooled real-vs-donor family (D-037 groups)
        "mismatched_donor": 12,  # D-245 donor-cluster bootstraps (per direction, invariance)
        "two_level": 13,  # D-126 item 3 two-level (group x seed) sensitivity view
        "a27_ablation": 14,  # A27 frontal+lateral two-view paired analysis (D-252, 2026-12-16)
    },
    "permutation": {
        "sign_flip_confirmatory": 0,
        "helped_hurt": 1,
        "mismatched_family": 2,
        "n5": 3,
        "a26_ablation": 4,  # A26 adaptive fine-tuning paired analysis (D-229, 2026-12-01)
        "a27_ablation": 5,  # A27 frontal+lateral two-view paired analysis (D-252, 2026-12-16)
    },
    "positive_control": {"injection": 0, "read_sample": 1},  # D-147; 1: D-212 (the D-200 read)
    "power_grid": {"simulation": 0, "d023_label": 1, "d023_seed_shift": 2},  # D-153; 1-2: D-231
    "n5_control": {"draw": 0},  # plan v5 N5 note
    "batchcheck": {"shuffle": 0},  # M5's batch check (D-174 §4.3 (b); M5 spec §3.9)
    # D-165 R7 (track config-catchup, appended 2026-11-27); coder 2's order (D-243, which
    # settled G-15) appended 2026-11-30.
    "reading_set": {"draws": 0, "coder2_order": 1, "strata_ci": 2},  # 1: D-243; 2: D-165 R6
    # D-255 (plan section 7.7): one use per random step of the image-reliance readouts (track
    # final-analysis-code, appended 2026-11-30).
    "ir_analysis": {
        "placebo": 0,
        "probe_cv": 1,
        "perm_p1": 2,
        "perm_p2": 3,
        "perm_p3": 4,
        "boot_main": 5,
        "boot_donor": 6,
        "boot_pw": 7,
    },
}
AUX_PURPOSES = tuple(USE_INDEX)
SPLIT_REDRAW_ATTEMPTS = 10  # D-089 item 4: re-draws with split+1, split+2, ... up to 10 attempts


class SeedError(ValueError):
    """The seed set breaks a rule (distinct integers; known purpose and use)."""


def seed_values(cfg: Config) -> dict[str, Any]:
    """All seeds from the config: split, main, pilot and the auxiliary purposes."""
    # peek, not get: recording the manifest's own reads would make every job "read" every seed
    # and flag it for re-run on any seed change (review M-5).
    out: dict[str, Any] = {
        "split": cfg.peek("seeds.split"),
        "main": list(cfg.peek("seeds.main")),
        "pilot": list(cfg.peek("seeds.pilot")),
    }
    for purpose in AUX_PURPOSES:
        out[purpose] = cfg.peek(f"seeds.{purpose}")
    check_distinct(out)
    return out


def check_distinct(seeds: Mapping[str, Any]) -> None:
    """No integer serves two purposes, and none collides with D-089's split re-draws."""
    used: dict[int, str] = {}
    split = int(seeds["split"])
    redraws = {split + k: f"split re-draw {k}" for k in range(1, SPLIT_REDRAW_ATTEMPTS + 1)}
    for purpose, value in seeds.items():
        values = value if isinstance(value, list) else [value]
        for v in values:
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise SeedError(f"seeds.{purpose}: {v!r} is not a non-negative integer")
            if v in used:
                raise SeedError(f"seed {v} is used by both {used[v]} and {purpose}")
            if purpose != "split" and v in redraws:
                raise SeedError(f"seeds.{purpose} = {v} collides with {redraws[v]} (D-089)")
            used[v] = purpose


def _spawn_index(purpose: str, use: str) -> int:
    if purpose not in USE_INDEX:
        raise SeedError(f"unknown seed purpose {purpose!r}; known {list(USE_INDEX)}")
    uses = USE_INDEX[purpose]
    if use not in uses:
        raise SeedError(f"unknown use {use!r} for seeds.{purpose}; known {list(uses)}")
    return uses[use]


def seed_sequence(seed: int, purpose: str, use: str) -> np.random.SeedSequence:
    return np.random.SeedSequence(seed, spawn_key=(_spawn_index(purpose, use),))


def stream(cfg: Config, purpose: str, use: str) -> np.random.Generator:
    """The random generator for one named use of one purpose."""
    _spawn_index(purpose, use)  # unknown purpose or use raises before the config is read
    cfg.seed_uses.setdefault(purpose, set()).add(use)  # for seed_uses.json (review m-5)
    return np.random.default_rng(seed_sequence(cfg.get(f"seeds.{purpose}"), purpose, use))


def sklearn_seed(cfg: Config, purpose: str, use: str) -> int:
    """A 32-bit integer from the same stream, for libraries that take only an int."""
    _spawn_index(purpose, use)
    cfg.seed_uses.setdefault(purpose, set()).add(use)
    return int(seed_sequence(cfg.get(f"seeds.{purpose}"), purpose, use).generate_state(1)[0])


def seeds_json(
    cfg: Config, run_seed: int | None, uses_drawn: Mapping[str, list[str]] | None = None
) -> dict[str, Any]:
    """The content of a job's ``seeds.json`` (spec §2.3).

    ``run_seed`` is the one integer that sets the LoRA init, ``seed`` and ``data_seed`` (D-087).
    """
    seeds = seed_values(cfg)
    if run_seed is not None and run_seed not in seeds["main"] + seeds["pilot"]:
        raise SeedError(f"run seed {run_seed} is neither a main nor a pilot seed (D-087)")
    return {
        "run_seed": run_seed,
        "seeds": seeds,
        "use_index": {p: dict(u) for p, u in USE_INDEX.items()},
        "uses_drawn": {p: list(u) for p, u in (uses_drawn or {}).items()},
        "derivation": "np.random.default_rng(SeedSequence(seed, spawn_key=(use_index,)))",
    }
