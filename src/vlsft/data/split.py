"""The split (M1 spec §2.7; D-024, D-089, D-099, D-118, D-174 §4.2, §4.12).

Recipe (D-174 §4.12), for seed s:
1. cases in ascending uid order; ``y`` = the normal label as int8; ``groups`` = group_id as int64;
2. ``StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=s)`` gives each case a fold;
3. ``np.random.default_rng(s).permutation(10)`` maps folds to slices through FOLD_MAP.
Checks (D-099): each slice within ±2% of its own target count, normal share within ±1 point of
the cohort's; no group and no image hash in two slices. Seed 42 first, then up to 10 re-draws
(43-52); if none passes, the least maximum normalised deviation wins (D-089 item 4).
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

SLICES = ("T20", "T10", "V", "R")
SHARES = {"T20": 0.20, "T10": 0.10, "V": 0.10, "R": 0.60}  # D-024; `11` §5.2
N_FOLDS = 10
FOLD_MAP = {0: "T20", 1: "T20", 2: "T10", 3: "V", 4: "R", 5: "R", 6: "R", 7: "R", 8: "R", 9: "R"}
SIZE_TOL_REL = 0.02  # D-099
NORMAL_TOL = 0.01  # D-099: 1 point
SPLIT_SEED = 42  # D-089
MAX_REDRAWS = 10  # D-099 / D-174 §4.2: 43-52
SKLEARN_MIN = (1, 8, 0)  # D-099
METHOD = "sgkf_seeded_map"  # D-089, D-099
RECIPE = "uid_order_int8_y_int64_groups_sgkf_shuffle_rs_s_default_rng_s_permutation"  # D-174
SPLIT_COLUMNS = (
    "uid",
    "slice",
    "fold",
    "split_seed",
    "group_id",
    "group_size",
    "dup_stratum",
    "big_group",
    "label_normal",
    "mesh_stratum",
    "near_dup_candidate",
    "frontal_bytes_sha256",
    "frontal_pixel_sha256",
    "frontal_width",
    "frontal_height",
)


class SplitError(RuntimeError):
    """A split rule is broken (leak, environment, infeasible input)."""


class _CaseLike(Protocol):
    uid: int
    label_normal: bool
    frontal_bytes_sha256: str
    frontal_pixel_sha256: str
    lateral_bytes_sha256: str | None
    lateral_pixel_sha256: str | None


def parse_version(v: str) -> tuple[int, ...]:
    m = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", v)
    if not m:
        raise SplitError(f"can't parse version {v!r}")
    return tuple(int(x or 0) for x in m.groups())


def check_sklearn(version: str | None = None) -> str:
    """Assert scikit-learn >= 1.8.0 by parsed version (D-099); return the version string."""
    if version is None:
        import sklearn

        version = sklearn.__version__
    if parse_version(version) < SKLEARN_MIN:
        raise SplitError(f"scikit-learn {version} < 1.8.0 (D-099: pre-1.8 SGKF doesn't stratify)")
    return version


def targets(n: int) -> dict[str, float]:
    return {s: SHARES[s] * n for s in SLICES}


def feasible_tolerances(n: int, largest_group: int) -> dict[str, float]:
    """Relative size tolerance per slice, widened before drawing if the largest group can't fit."""
    tol = {}
    for s, t in targets(n).items():
        need = (largest_group - t) / t if largest_group > t * (1 + SIZE_TOL_REL) else 0.0
        tol[s] = max(SIZE_TOL_REL, need)
    return tol


def draw(y: np.ndarray, groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One draw: folds from SGKF, then the seeded fold→slice map. Returns (fold, slice index)."""
    from sklearn.model_selection import StratifiedGroupKFold

    fold = np.empty(len(y), dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[test_idx] = k
    perm = np.random.default_rng(seed).permutation(N_FOLDS)
    return fold, perm[fold]


@dataclass
class Attempt:
    seed: int
    sizes: dict[str, int]
    normal_shares: dict[str, float]
    size_dev: dict[str, float]  # |n_s - t_s| / (tol_s * t_s)
    normal_dev: dict[str, float]  # |p_s - p| / NORMAL_TOL
    multi_share: dict[str, float]
    largest_group_slice: str
    passed: bool
    max_norm_dev: float

    def as_json(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate(
    slice_of: Sequence[str],
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    tol: Mapping[str, float],
) -> Attempt:
    n = len(y)
    t = targets(n)
    p = float(y.mean())
    sizes, shares, sdev, ndev, multi = {}, {}, {}, {}, {}
    gsize = Counter(groups.tolist())
    for s in SLICES:
        m = np.array([x == s for x in slice_of])
        sizes[s] = int(m.sum())
        shares[s] = float(y[m].mean()) if m.any() else float("nan")
        sdev[s] = abs(sizes[s] - t[s]) / (tol[s] * t[s])
        ndev[s] = abs(shares[s] - p) / NORMAL_TOL if m.any() else float("inf")
        multi[s] = float(np.mean([gsize[g] > 1 for g in groups[m]])) if m.any() else 0.0
    largest = max(gsize, key=lambda g: (gsize[g], -g))
    largest_slice = slice_of[int(np.where(groups == largest)[0][0])]
    worst = max(max(sdev.values()), max(ndev.values()))
    return Attempt(seed, sizes, shares, sdev, ndev, multi, largest_slice, worst <= 1.0, worst)


def check_leaks(
    uids: Sequence[int],
    slice_of: Sequence[str],
    groups: Sequence[int],
    image_keys: Mapping[int, Sequence[str]],
) -> None:
    """P0's "0 leaks": no group and no image hash in two slices (D-093, D-101)."""
    seen_group: dict[int, str] = {}
    seen_img: dict[str, str] = {}
    for uid, s, g in zip(uids, slice_of, groups, strict=True):
        if seen_group.setdefault(int(g), s) != s:
            raise SplitError(f"group {g} is in slices {seen_group[int(g)]} and {s}")
        for k in image_keys[uid]:
            if seen_img.setdefault(k, s) != s:
                raise SplitError(f"image hash {k[:12]}… is in slices {seen_img[k]} and {s}")


@dataclass
class SplitResult:
    uids: list[int]
    folds: list[int]
    slices: list[str]
    seed: int
    attempts: list[Attempt]
    tolerances: dict[str, float]
    passed: bool
    sklearn_version: str = ""
    notes: list[str] = field(default_factory=list)


def make_split(
    cases: Sequence[_CaseLike],
    group_of: Mapping[int, int],
    seed0: int = SPLIT_SEED,
    max_redraws: int = MAX_REDRAWS,
    tolerances: Mapping[str, float] | None = None,
) -> SplitResult:
    """D-089 + D-099 + D-174 §4.12. Raises on leaks; logs every attempt."""
    version = check_sklearn()
    ordered = sorted(cases, key=lambda c: c.uid)
    uids = [c.uid for c in ordered]
    y = np.array([c.label_normal for c in ordered], dtype=np.int8)
    groups = np.array([group_of[u] for u in uids], dtype=np.int64)
    tol = (
        dict(tolerances)
        if tolerances is not None
        else feasible_tolerances(len(uids), max(Counter(groups.tolist()).values()))
    )
    image_keys = {
        c.uid: [
            k
            for k in (
                c.frontal_bytes_sha256,
                c.frontal_pixel_sha256,
                c.lateral_bytes_sha256,
                c.lateral_pixel_sha256,
            )
            if k
        ]
        for c in ordered
    }
    attempts: list[Attempt] = []
    draws: dict[int, tuple[np.ndarray, list[str]]] = {}
    for seed in range(seed0, seed0 + max_redraws + 1):
        fold, idx = draw(y, groups, seed)
        slice_of = [FOLD_MAP[int(i)] for i in idx]
        check_leaks(uids, slice_of, groups.tolist(), image_keys)
        a = evaluate(slice_of, y, groups, seed, tol)
        attempts.append(a)
        draws[seed] = (fold, slice_of)
        if a.passed:
            break
    best = next((a for a in attempts if a.passed), None)
    if best is None:
        best = min(attempts, key=lambda a: (a.max_norm_dev, a.seed))
    fold, slice_of = draws[best.seed]
    return SplitResult(
        uids, [int(f) for f in fold], slice_of, best.seed, attempts, tol, best.passed, version
    )


def _fmt(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    return str(v)


def split_csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """``split.csv`` bytes (spec S6): UTF-8, LF, header, sorted by uid, fixed column order."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SPLIT_COLUMNS)
    for r in sorted(rows, key=lambda r: int(r["uid"])):
        w.writerow([_fmt(r[c]) for c in SPLIT_COLUMNS])
    return buf.getvalue()


def references_jsonl_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """``references.jsonl`` (spec S10): case_id, slice, impression as published, group_id."""
    lines = []
    for r in sorted(rows, key=lambda r: int(r["case_id"])):
        rec = {k: r[k] for k in ("case_id", "slice", "impression", "group_id")}
        lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
    return "".join(line + "\n" for line in lines)


def placement_log(
    uids: Sequence[int],
    slices: Sequence[str],
    folds: Sequence[int],
    group_of: Mapping[int, int],
    label: Mapping[int, bool],
    min_size: int = 10,
) -> list[dict[str, Any]]:
    """Each group of >= ``min_size`` cases: size, normal share, fold, slice (D-118 item 1)."""
    members: dict[int, list[int]] = defaultdict(list)
    where = {}
    for u, s, f in zip(uids, slices, folds, strict=True):
        members[group_of[u]].append(u)
        where[group_of[u]] = (f, s)
    out = []
    for g, ms in sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(ms) >= min_size:
            f, s = where[g]
            out.append(
                {
                    "group_id": g,
                    "size": len(ms),
                    "normal_share": sum(label[m] for m in ms) / len(ms),
                    "fold": f,
                    "slice": s,
                }
            )
    return out


def slice_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per slice: n, normal share, share in multi-case groups, in groups >= 10, in big groups."""
    out = []
    for s in SLICES:
        rs = [r for r in rows if r["slice"] == s]
        n = len(rs)

        def share(pred, rs=rs, n=n) -> float:
            return sum(1 for r in rs if pred(r)) / n if n else float("nan")

        out.append(
            {
                "slice": s,
                "n": n,
                "normal_share": share(lambda r: r["label_normal"]),
                "multi_share": share(lambda r: r["group_size"] > 1),
                "ge10_share": share(lambda r: r["group_size"] >= 10),
                "big_group_share": share(lambda r: r["big_group"]),
            }
        )
    return out
