"""F10: donor maps for the mismatched-image passes (M1 spec §2.10; D-039, D-105, D-174 §4.10).

Pass ``opposite_label`` (dealt): per direction, k = ceil(recipients / donors); k independent
shuffles of the donor pool are concatenated and dealt to the shuffled recipients, so each donor
is used k - 1 or k times. Pass ``same_label``: a derangement within each label stratum.
Hard rules (never broken): no self-donor; no identical image hash. Soft rules (pairwise): no donor
from the recipient's duplicate group; no pair on the frozen rho >= 0.98 list. Draws are re-tried up
to ``max_tries``; then violations are swap-repaired and counted.
"""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

PASSES = ("opposite_label", "same_label")  # schema donor_pass values
MAX_TRIES = 1000
DONOR_FIELDS = (
    "recipient_uid",
    "donor_uid",
    "pass",
    "direction",
    "donor_reuse",
    "cap",
    "seed",
    "use",
    "tries",
    "repaired",
    "soft_ok",
)


class DonorError(RuntimeError):
    """A hard rule can't be met."""


@dataclass(frozen=True)
class Item:
    uid: int
    label_normal: bool
    group_id: int
    image_keys: frozenset[str]


@dataclass(frozen=True)
class Pairing:
    recipient: int
    donor: int
    pass_name: str
    direction: str
    soft_ok: bool


def _hard_ok(r: Item, d: Item) -> bool:
    return r.uid != d.uid and not (r.image_keys & d.image_keys)


def _soft_ok(r: Item, d: Item, barred: Collection[tuple[int, int]]) -> bool:
    pair = (min(r.uid, d.uid), max(r.uid, d.uid))
    return r.group_id != d.group_id and pair not in barred


def _violations(rec: Sequence[Item], don: Sequence[Item], barred) -> tuple[int, int]:
    hard = sum(not _hard_ok(r, d) for r, d in zip(rec, don, strict=True))
    soft = sum(not _soft_ok(r, d, barred) for r, d in zip(rec, don, strict=True))
    return hard, soft


def _repair(rec: list[Item], don: list[Item], barred, rng: np.random.Generator) -> int:
    """Swap donors between positions until no hard violation remains; then fix soft ones.

    Returns the number of swaps. Raises if a hard violation can't be repaired.
    """
    swaps = 0
    for strict_soft in (False, True):
        for i in range(len(rec)):
            ok_i = _hard_ok(rec[i], don[i]) and (
                not strict_soft or _soft_ok(rec[i], don[i], barred)
            )
            if ok_i:
                continue
            for j in rng.permutation(len(rec)):
                j = int(j)
                if j == i:
                    continue
                new_i, new_j = don[j], don[i]
                good_i = _hard_ok(rec[i], new_i) and (
                    not strict_soft or _soft_ok(rec[i], new_i, barred)
                )
                good_j = _hard_ok(rec[j], new_j) and (
                    not strict_soft
                    or _soft_ok(rec[j], new_j, barred)
                    or not _soft_ok(rec[j], don[j], barred)
                )
                if good_i and good_j:
                    don[i], don[j] = new_i, new_j
                    swaps += 1
                    break
            else:
                if not strict_soft:
                    raise DonorError(f"no donor for recipient {rec[i].uid} meets the hard rules")
    return swaps


def _assign(
    recipients: Sequence[Item],
    pool: Sequence[Item],
    rng: np.random.Generator,
    barred,
    max_tries: int,
    derange: bool,
) -> tuple[list[tuple[Item, Item]], int, int, bool]:
    """Return (pairs, cap, tries, repaired)."""
    rec_sorted = sorted(recipients, key=lambda x: x.uid)
    pool_sorted = sorted(pool, key=lambda x: x.uid)
    if not rec_sorted:
        return [], 0, 0, False
    if not pool_sorted:
        raise DonorError("empty donor pool")
    if max_tries < 1:
        raise DonorError(f"max_tries must be >= 1, got {max_tries}")
    barred_set = frozenset((min(int(a), int(b)), max(int(a), int(b))) for a, b in barred)
    cap = 1 if derange else math.ceil(len(rec_sorted) / len(pool_sorted))
    best = None
    tries = 0
    for tries in range(1, max_tries + 1):
        rec = [rec_sorted[i] for i in rng.permutation(len(rec_sorted))]
        dealt = [pool_sorted[i] for _ in range(cap) for i in rng.permutation(len(pool_sorted))]
        don = dealt[: len(rec)]
        hard, soft = _violations(rec, don, barred_set)
        if best is None or (hard, soft) < best[0]:
            best = ((hard, soft), rec, don)
        if hard == 0 and soft == 0:
            return list(zip(rec, don, strict=True)), cap, tries, False
    _, rec, don = best  # type: ignore[misc]
    rec, don = list(rec), list(don)
    swaps = _repair(rec, don, barred_set, rng)
    hard_after, _ = _violations(rec, don, barred_set)
    if hard_after:
        raise DonorError(f"{hard_after} hard violation(s) remained after donor repair")
    return list(zip(rec, don, strict=True)), cap, tries, swaps > 0


@dataclass(frozen=True)
class DonorMap:
    pairs: list[Pairing]
    caps: dict[str, int]
    tries: dict[str, int]
    repaired: dict[str, bool]
    pass_name: str


def opposite_label_pass(
    items: Sequence[Item],
    rng: np.random.Generator,
    barred: Collection[tuple[int, int]] = (),
    max_tries: int = MAX_TRIES,
) -> DonorMap:
    """D-039 pass 1: dealt opposite-label donors (cap = ceil(ratio))."""
    normal = [x for x in items if x.label_normal]
    abnormal = [x for x in items if not x.label_normal]
    out, caps, tries, repaired = [], {}, {}, {}
    for direction, rec, pool in (
        ("normal<-abnormal", normal, abnormal),
        ("abnormal<-normal", abnormal, normal),
    ):
        pairs, cap, t, rep = _assign(rec, pool, rng, barred, max_tries, derange=False)
        caps[direction], tries[direction], repaired[direction] = cap, t, rep
        out += [
            Pairing(r.uid, d.uid, "opposite_label", direction, _soft_ok(r, d, barred))
            for r, d in pairs
        ]
    return DonorMap(sorted(out, key=lambda p: p.recipient), caps, tries, repaired, "opposite_label")


def same_label_pass(
    items: Sequence[Item],
    rng: np.random.Generator,
    barred: Collection[tuple[int, int]] = (),
    max_tries: int = MAX_TRIES,
) -> DonorMap:
    """D-039 pass 2: a derangement within each label stratum."""
    out, caps, tries, repaired = [], {}, {}, {}
    for direction, stratum in (
        ("normal<-normal", [x for x in items if x.label_normal]),
        ("abnormal<-abnormal", [x for x in items if not x.label_normal]),
    ):
        if len(stratum) == 1:
            raise DonorError(f"{direction}: one case can't be deranged")
        pairs, cap, t, rep = _assign(stratum, stratum, rng, barred, max_tries, derange=True)
        caps[direction], tries[direction], repaired[direction] = cap, t, rep
        out += [
            Pairing(r.uid, d.uid, "same_label", direction, _soft_ok(r, d, barred)) for r, d in pairs
        ]
    return DonorMap(sorted(out, key=lambda p: p.recipient), caps, tries, repaired, "same_label")


def donor_map_csv(m: DonorMap, seed: int, use: str) -> str:
    """``donor_map.csv`` (spec R3): one row per recipient, with reuse counts and seed."""
    reuse = Counter(p.donor for p in m.pairs)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(DONOR_FIELDS)
    for p in m.pairs:
        w.writerow(
            [
                p.recipient,
                p.donor,
                p.pass_name,
                p.direction,
                reuse[p.donor],
                m.caps[p.direction],
                seed,
                use,
                m.tries[p.direction],
                int(m.repaired[p.direction]),
                int(p.soft_ok),
            ]
        )
    return buf.getvalue()


def items_from_split(rows: Sequence[dict[str, str]], slices: Collection[str]) -> list[Item]:
    """Donor items for the cases of ``slices``, from ``split.csv`` rows (frontal hashes only:
    the donor image is the frontal)."""
    out = []
    for r in rows:
        if r["slice"] not in slices:
            continue
        out.append(
            Item(
                uid=int(r["uid"]),
                label_normal=r["label_normal"] in ("1", "True", "true", True),
                group_id=int(r["group_id"]),
                image_keys=frozenset({r["frontal_bytes_sha256"], r["frontal_pixel_sha256"]}),
            )
        )
    return sorted(out, key=lambda x: x.uid)


def p2_plumbing_map(
    split_rows: Sequence[dict[str, str]],
    rng: np.random.Generator,
    barred: Collection[tuple[int, int]] = (),
) -> DonorMap:
    """P2's "text + donor image" input: the opposite-label pass on V only (spec R6, D-174 §4.3).

    Use ``seeds.stream(cfg, "donor_map", "p2_plumbing")``; rows are "plumbing, not a result".
    Never reads a T slice.
    """
    items = items_from_split(split_rows, {"V"})
    if not items:
        raise DonorError("no V cases in split.csv")
    return opposite_label_pass(items, rng, barred)
