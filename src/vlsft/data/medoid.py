"""The D-149 medoid image, chosen by D-185's hybrid rule (M1 spec §2.12; pure functions).

- **Score:** each V frontal's mean NCC (rho, float64) to every R frontal, on D-105's 64x64
  squashed greyscale arrays (``thumbs64.npy``, frozen in ``split-v1``). Highest first; ties go
  to the lowest uid. No seed.
- **Skip:** a candidate in any ``candidate`` pair (rho >= 0.98) or any listed pair verdicted
  ``same_acquisition`` / ``unsure``, in any slice. If D-105's alarm fired, only the verdicted
  pairs count (the list then reads anatomy). Never dropped.
- **Tiers:** T1 = candidates on R's most common ``image_grid_thw`` + the skip; T2 = the skip only;
  both exhausted -> stop for the user.
- **Look:** the medoid is the highest-ranked eligible uid marked ``true`` (a frontal chest
  radiograph); an unmarked row above it means "mark the next rows" (a stop, not a guess).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

FACTOR = 28  # Qwen2.5-VL: patch 14 x spatial merge 2 (the pinned processor's config)
PATCH = 14
METHOD = "hybrid_ncc_v1"  # D-185: centre R, candidates V
SKIP_VERDICTS = ("same_acquisition", "unsure")
PCT_WORDING_BELOW = 95.0  # D-185 item 7: a description, not a gate (judgement value)


class MedoidError(RuntimeError):
    """No medoid can be chosen without the user (a stop, never a silent fallback)."""


def smart_resize(height: int, width: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL's ``smart_resize`` (transformers ``image_processing_qwen2_vl``), factor 28."""
    if max(height, width) / min(height, width) > 200:
        raise MedoidError(f"aspect ratio over 200: {width}x{height}")
    h = round(height / FACTOR) * FACTOR
    w = round(width / FACTOR) * FACTOR
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / FACTOR) * FACTOR
        w = math.ceil(width * beta / FACTOR) * FACTOR
    return h, w


def grid_thw(width: int, height: int, min_pixels: int, max_pixels: int) -> tuple[int, int, int]:
    """``image_grid_thw`` for one still image of decoded size W x H (D-083)."""
    h, w = smart_resize(height, width, min_pixels, max_pixels)
    return (1, h // PATCH, w // PATCH)


def _znorm(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm rows in float64, as ``near_dup.ncc_matrix`` (constant rows -> 0)."""
    z = x.astype(np.float64)
    z -= z.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, norms, out=np.zeros_like(z), where=norms > 0)


def mean_rho(cand: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Each candidate row's mean rho to every centre row (no self term: disjoint sets)."""
    return (_znorm(cand) @ _znorm(centre).T).mean(axis=1)


def centre_self_scores(centre: np.ndarray) -> np.ndarray:
    """Each centre row's mean rho to the other centre rows (self excluded), for ``pct_among_R``."""
    z = _znorm(centre)
    n = len(z)
    if n < 2:
        raise MedoidError("the centre needs at least 2 frontals")
    s = z @ z.T
    return (s.sum(axis=1) - np.diag(s)) / (n - 1)


def skip_uids(pairs: Sequence[Mapping[str, object]], alarm: bool) -> set[int]:
    """Uids barred as medoid candidates (D-185 item 3)."""
    out: set[int] = set()
    for p in pairs:
        verdicted = p.get("verdict") in SKIP_VERDICTS
        if verdicted or (p["candidate"] and not alarm):
            out |= {int(p["uid_a"]), int(p["uid_b"])}  # type: ignore[call-overload]
    return out


def modal_grid(grids: Sequence[tuple[int, int, int]]) -> tuple[int, int, int]:
    """The most common grid; ties go to the lowest tuple."""
    counts = Counter(grids)
    top = max(counts.values())
    return min(g for g, c in counts.items() if c == top)


@dataclass(frozen=True)
class Ranked:
    uid: int
    score: float
    grid: tuple[int, int, int]
    skipped: bool
    tier: int | None  # 1, 2, or None (skipped)
    rank_all: int
    rank_eligible: int | None
    pct_among_r: float
    ratio_to_best_r: float


def rank(
    v_uids: Sequence[int],
    v_scores: np.ndarray,
    v_grids: Sequence[tuple[int, int, int]],
    r_grids: Sequence[tuple[int, int, int]],
    r_self: np.ndarray,
    skip: set[int],
) -> tuple[list[Ranked], tuple[int, int, int]]:
    """Rank V candidates; return rows in rank order and R's modal grid."""
    mode = modal_grid(r_grids)
    best_r = float(r_self.max())
    order = sorted(range(len(v_uids)), key=lambda i: (-float(v_scores[i]), v_uids[i]))
    rows: list[Ranked] = []
    t1 = [i for i in order if v_uids[i] not in skip and v_grids[i] == mode]
    t2 = [i for i in order if v_uids[i] not in skip and v_grids[i] != mode]
    eligible_rank = {i: k + 1 for k, i in enumerate(t1 + t2)}
    for k, i in enumerate(order):
        uid, sc = v_uids[i], float(v_scores[i])
        tier = None if uid in skip else (1 if v_grids[i] == mode else 2)
        rows.append(
            Ranked(
                uid=uid,
                score=sc,
                grid=v_grids[i],
                skipped=uid in skip,
                tier=tier,
                rank_all=k + 1,
                rank_eligible=eligible_rank.get(i),
                pct_among_r=100.0 * float((r_self < sc).mean()),
                ratio_to_best_r=sc / best_r if best_r else math.nan,
            )
        )
    return rows, mode


def pick(rows: Sequence[Ranked], look: Mapping[int, bool]) -> Ranked:
    """The highest-ranked eligible uid marked true, T1 before T2 (D-185 item 5).

    Rows marked false are passed over (they carry into T2). An unmarked eligible row reached
    before any true row stops with "mark the next rows"; both tiers exhausted stops too.
    """
    for tier in (1, 2):
        for r in sorted((r for r in rows if r.tier == tier), key=lambda r: r.rank_all):
            if r.uid not in look:
                raise MedoidError(
                    f"tier {tier}: uid {r.uid} (rank {r.rank_eligible}) has no look mark; "
                    "mark the next 5 eligible rows in a new medoid_look-v<N>.csv"
                )
            if look[r.uid]:
                return r
    raise MedoidError("no eligible V frontal is marked true in T1 or T2: stop for the user")


def pct_wording(pct: float) -> str:
    """D-185 item 7's pre-stated description of ``pct_among_R``."""
    if pct < PCT_WORDING_BELOW:
        return "less central than the best-case expectation"
    return "within the best-case expectation"
