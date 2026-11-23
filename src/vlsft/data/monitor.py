"""The 64 monitor cases (M1 spec §2.8; D-113, D-158).

Drawn once in P0b from V, stratified by the primary label, proportional (about 42/22), from
``seeds.stream(cfg, "monitor_subset", "draw")``; IDs saved sorted and hashed, frozen as
``monitor_ids-v1``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

N_CASES = 64  # D-113


class MonitorError(ValueError):
    """V is too small, or a stratum can't supply its share."""


def draw_monitor(
    v_uids: Sequence[int],
    label_normal: Mapping[int, bool],
    rng: np.random.Generator,
    n: int = N_CASES,
) -> list[int]:
    """Proportional stratified draw without replacement; returns sorted uids (spec M1, M2)."""
    uids = sorted(int(u) for u in v_uids)
    if len(uids) < n:
        raise MonitorError(f"V has {len(uids)} cases, fewer than {n}")
    normal = [u for u in uids if label_normal[u]]
    abnormal = [u for u in uids if not label_normal[u]]
    n_normal = round(n * len(normal) / len(uids))
    n_abnormal = n - n_normal
    if n_normal > len(normal) or n_abnormal > len(abnormal):
        raise MonitorError("a stratum is smaller than its proportional share")
    picked = list(rng.choice(normal, size=n_normal, replace=False)) + list(
        rng.choice(abnormal, size=n_abnormal, replace=False)
    )
    return sorted(int(u) for u in picked)


def ids_text(uids: Sequence[int]) -> str:
    """``monitor_ids.csv`` bytes: header ``uid``, one per line, sorted, LF."""
    return "uid\n" + "".join(f"{u}\n" for u in sorted(uids))
