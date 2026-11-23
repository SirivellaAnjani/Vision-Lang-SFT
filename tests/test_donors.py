"""M1 spec §2.10: F10 donor maps (D-039, D-105, D-174 §4.10)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vlsft import donors as D


def items(n_normal: int, n_abnormal: int, group_of=None, keys=None) -> list[D.Item]:
    out = []
    for i in range(n_normal + n_abnormal):
        uid = 100 + i
        g = (group_of or {}).get(uid, uid)
        k = (keys or {}).get(uid, {f"h{uid}"})
        out.append(D.Item(uid, i < n_normal, g, frozenset(k)))
    return out


def test_dealt_opposite_label_cap_and_reuse() -> None:
    xs = items(383, 207)
    m = D.opposite_label_pass(xs, np.random.default_rng(7001))
    assert len(m.pairs) == 590
    assert m.caps["normal<-abnormal"] == 2 and m.caps["abnormal<-normal"] == 1
    label = {x.uid: x.label_normal for x in xs}
    for p in m.pairs:
        assert label[p.recipient] != label[p.donor]
    reuse = Counter(p.donor for p in m.pairs if p.direction == "normal<-abnormal")
    assert set(reuse.values()) <= {1, 2} and len(reuse) == 207  # every abnormal image used
    assert Counter(reuse.values())[2] == 383 - 207


def test_same_label_is_a_derangement_per_stratum() -> None:
    xs = items(30, 20)
    m = D.same_label_pass(xs, np.random.default_rng(1))
    label = {x.uid: x.label_normal for x in xs}
    assert all(p.recipient != p.donor for p in m.pairs)
    assert all(label[p.recipient] == label[p.donor] for p in m.pairs)
    assert sorted(p.donor for p in m.pairs) == sorted(x.uid for x in xs)  # a permutation


def test_same_seed_same_map() -> None:
    xs = items(40, 25)
    a = D.opposite_label_pass(xs, np.random.default_rng(5))
    b = D.opposite_label_pass(xs, np.random.default_rng(5))
    assert a.pairs == b.pairs


def test_hard_rule_identical_image_is_never_broken() -> None:
    keys = {100: {"same"}, 110: {"same"}}  # a normal and an abnormal share an image
    xs = items(10, 10, keys=keys)
    for seed in range(20):
        m = D.opposite_label_pass(xs, np.random.default_rng(seed))
        assert all({p.recipient, p.donor} != {100, 110} for p in m.pairs)


def test_soft_rules_hold_when_feasible() -> None:
    group_of = {100: 100, 101: 100, 102: 100}  # a normal group of 3
    barred = {(103, 104)}
    xs = items(10, 0, group_of=group_of)
    m = D.same_label_pass(xs, np.random.default_rng(3), barred=barred)
    assert all(p.soft_ok for p in m.pairs)


def test_infeasible_hard_rule_raises() -> None:
    keys = {100: {"x"}, 101: {"x"}}
    xs = items(1, 1, keys=keys)
    with pytest.raises(D.DonorError):
        D.opposite_label_pass(xs, np.random.default_rng(0), max_tries=5)


def test_single_case_stratum_cannot_be_deranged() -> None:
    with pytest.raises(D.DonorError):
        D.same_label_pass(items(1, 5), np.random.default_rng(0))


@settings(max_examples=25, deadline=None)
@given(st.integers(2, 40), st.integers(2, 40), st.integers(0, 2**31 - 1))
def test_property_no_fixed_points_and_reuse_within_cap(nn: int, na: int, seed: int) -> None:
    xs = items(nn, na)
    for m in (
        D.opposite_label_pass(xs, np.random.default_rng(seed)),
        D.same_label_pass(xs, np.random.default_rng(seed)),
    ):
        assert all(p.recipient != p.donor for p in m.pairs)
        reuse = Counter((p.direction, p.donor) for p in m.pairs)
        for (direction, _), k in reuse.items():
            assert k <= m.caps[direction]


def test_donor_map_csv() -> None:
    m = D.opposite_label_pass(items(4, 2), np.random.default_rng(0))
    text = D.donor_map_csv(m, seed=7001, use="opposite_label")
    lines = text.strip().split("\n")
    assert lines[0].split(",") == list(D.DONOR_FIELDS)
    assert len(lines) == 7 and all(",7001,opposite_label," in line for line in lines[1:])


def split_rows(n: int = 60):
    rows = []
    for i in range(n):
        rows.append(
            {
                "uid": str(1 + i),
                "slice": "V" if i % 2 == 0 else ("T20" if i % 4 == 1 else "R"),
                "label_normal": "1" if i % 3 else "0",
                "group_id": str(1 + i),
                "frontal_bytes_sha256": f"b{i}",
                "frontal_pixel_sha256": f"p{i}",
            }
        )
    return rows


def test_p2_plumbing_map_uses_v_only() -> None:
    rows = split_rows()
    v = {int(r["uid"]) for r in rows if r["slice"] == "V"}
    m = D.p2_plumbing_map(rows, np.random.default_rng(7001))
    assert {p.recipient for p in m.pairs} == v
    assert {p.donor for p in m.pairs} <= v
    assert m.pass_name == "opposite_label"


def test_soft_rule_swap_repair_is_reached_and_reported() -> None:
    # a same-label stratum where one group holds half the cases: random draws rarely avoid it
    group_of = {100 + i: 100 for i in range(10)}
    xs = items(20, 0, group_of=group_of)
    m = D.same_label_pass(xs, np.random.default_rng(1), max_tries=1)
    assert m.repaired["normal<-normal"] is True
    assert all(p.recipient != p.donor for p in m.pairs)
    assert sum(not p.soft_ok for p in m.pairs) <= 2
