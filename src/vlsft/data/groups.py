"""Duplicate groups and the template-group stop check (M1 spec §2.5; D-037, D-118, D-174 §4.8).

Two cases join a group if their findings match under ``group_key_text`` or if any of their image
hashes (byte or pixel, frontal or lateral, one shared hash space) match. Groups are the connected
components. Near-duplicates (D-105) are never grouped.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from vlsft.data.text import group_key_text

STOP_COMPONENT_SHARE = 0.05  # D-118 item 5
BIG_GROUP_SHARE = 0.01  # D-118
PLACEMENT_LOG_MIN_SIZE = 10  # D-118 item 1


class _CaseLike(Protocol):
    uid: int
    findings: str
    label_normal: bool
    frontal_bytes_sha256: str
    frontal_pixel_sha256: str
    lateral_bytes_sha256: str | None
    lateral_pixel_sha256: str | None


class StopCheckError(RuntimeError):
    """A duplicate component is larger than 5% of N: the user decides (D-118 item 5)."""

    def __init__(self, report: list[dict[str, Any]]) -> None:
        self.report = report
        lines = [
            f"group {r['group_id']}: size {r['size']} (> {r['limit']:.1f}), "
            f"normal share {r['normal_share']:.3f}; sample findings: {r['sample_findings']}"
            for r in report
        ]
        super().__init__("D-118 stop check failed:\n" + "\n".join(lines))


def _image_keys(c: _CaseLike) -> list[str]:
    keys = [c.frontal_bytes_sha256, c.frontal_pixel_sha256]
    keys += [k for k in (c.lateral_bytes_sha256, c.lateral_pixel_sha256) if k is not None]
    return keys


def build_groups(cases: Sequence[_CaseLike]) -> dict[int, int]:
    """Map uid -> group_id, where group_id is the smallest uid in the component (spec G3)."""
    parent: dict[int, int] = {c.uid: c.uid for c in cases}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    first_by_key: dict[str, int] = {}
    for c in sorted(cases, key=lambda x: x.uid):
        for key in [f"text:{group_key_text(c.findings)}"] + [f"img:{k}" for k in _image_keys(c)]:
            if key in first_by_key:
                union(first_by_key[key], c.uid)
            else:
                first_by_key[key] = c.uid
    # The root of each component is its smallest uid, because union always keeps the lower root.
    return {uid: find(uid) for uid in sorted(parent)}


def group_sizes(groups: Mapping[int, int]) -> Counter[int]:
    return Counter(groups.values())


def stop_check(
    cases: Sequence[_CaseLike], groups: Mapping[int, int], share: float = STOP_COMPONENT_SHARE
) -> dict[str, Any]:
    """Raise ``StopCheckError`` if any component exceeds ``share`` of N; else return a summary."""
    n = len(cases)
    limit = share * n
    sizes = group_sizes(groups)
    members: dict[int, list[_CaseLike]] = defaultdict(list)
    for c in sorted(cases, key=lambda x: x.uid):
        members[groups[c.uid]].append(c)
    report = []
    for gid, size in sorted(sizes.items()):
        if size > limit:
            ms = members[gid]
            report.append(
                {
                    "group_id": gid,
                    "size": size,
                    "limit": limit,
                    "normal_share": sum(m.label_normal for m in ms) / size,
                    "sample_findings": [m.findings for m in ms[:5]],
                }
            )
    if report:
        raise StopCheckError(report)
    largest = sizes.most_common(5)
    return {
        "n": n,
        "limit": limit,
        "passed": True,
        "largest": [
            {
                "group_id": g,
                "size": s,
                "normal_share": sum(m.label_normal for m in members[g]) / s,
            }
            for g, s in largest
        ],
    }


def group_columns(
    uids: Iterable[int], groups: Mapping[int, int], n: int, big_share: float = BIG_GROUP_SHARE
) -> dict[int, dict[str, Any]]:
    """``group_size``, ``dup_stratum`` and ``big_group`` per uid (D-118; spec G6)."""
    sizes = group_sizes(groups)
    out = {}
    for uid in uids:
        size = sizes[groups[uid]]
        out[uid] = {
            "group_id": groups[uid],
            "group_size": size,
            "dup_stratum": "multi" if size > 1 else "singleton",
            "big_group": size > big_share * n,
        }
    return out
