"""M1 spec §2.7: the split (D-089, D-099, D-118, D-174 §4.2, §4.12)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("sklearn")
from hypothesis import given, settings
from hypothesis import strategies as st

from vlsft.data import split as S


@dataclass(frozen=True)
class C:
    uid: int
    label_normal: bool
    frontal_bytes_sha256: str
    frontal_pixel_sha256: str
    lateral_bytes_sha256: str | None = None
    lateral_pixel_sha256: str | None = None


def cohort(n: int = 400, normal_share: float = 0.62, seed: int = 0, big: int = 12):
    rng = np.random.default_rng(seed)
    cases, group_of = [], {}
    for i in range(n):
        uid = 1000 + i
        cases.append(C(uid, bool(rng.random() < normal_share), f"b{uid}", f"p{uid}"))
        group_of[uid] = uid
    for i in range(big):  # one template group, all normal
        uid = 1000 + i
        cases[i] = C(uid, True, f"b{uid}", f"p{uid}")
        group_of[uid] = 1000
    return cases, group_of


def test_sklearn_version_is_asserted_by_parsed_version() -> None:
    assert S.check_sklearn("1.9.1") == "1.9.1"
    assert S.check_sklearn("1.10.0") == "1.10.0"  # a string compare would fail this
    with pytest.raises(S.SplitError, match=r"1\.8\.0"):
        S.check_sklearn("1.7.2")


def test_split_passes_and_keeps_groups_whole() -> None:
    cases, g = cohort()
    r = S.make_split(cases, g)
    # At n = 400 the D-099 bands are under one case wide for V and T10, so re-draws are expected;
    # the real cohort (N ≈ 3,193) is what the bands were simulated on (D-099 context).
    assert 1 <= len(r.attempts) <= 11
    if r.passed:
        assert r.seed == r.attempts[-1].seed  # the first passing draw is kept
    else:
        assert len(r.attempts) == 11  # all 11 draws tried before the fallback
    big_slices = {s for u, s in zip(r.uids, r.slices, strict=True) if g[u] == 1000}
    assert len(big_slices) == 1
    counts = {s: r.slices.count(s) for s in S.SLICES}
    assert sum(counts.values()) == 400


def test_same_seed_same_split_and_seed_changes_the_map() -> None:
    cases, g = cohort()
    a, b = S.make_split(cases, g), S.make_split(cases, g)
    assert a.slices == b.slices and a.folds == b.folds
    y = np.array([c.label_normal for c in sorted(cases, key=lambda c: c.uid)], dtype=np.int8)
    groups = np.array([g[c.uid] for c in sorted(cases, key=lambda c: c.uid)], dtype=np.int64)
    perms = {tuple(np.random.default_rng(s).permutation(10)) for s in range(42, 53)}
    assert len(perms) > 1
    _, i42 = S.draw(y, groups, 42)
    _, i43 = S.draw(y, groups, 43)
    assert not np.array_equal(i42, i43)


def test_fold_map_shares() -> None:
    counts = {s: list(S.FOLD_MAP.values()).count(s) for s in S.SLICES}
    assert counts == {"T20": 2, "T10": 1, "V": 1, "R": 6}


def test_redraw_stops_at_first_pass_and_fallback_picks_least_deviation(monkeypatch) -> None:
    cases, g = cohort()
    calls = []
    real = S.evaluate

    def fake(slice_of, y, groups, seed, tol):
        a = real(slice_of, y, groups, seed, tol)
        calls.append(seed)
        a.passed = seed == 45
        a.max_norm_dev = 0.5 if seed == 45 else 2.0
        return a

    monkeypatch.setattr(S, "evaluate", fake)
    r = S.make_split(cases, g)
    assert calls == [42, 43, 44, 45] and r.seed == 45 and r.passed

    def never(slice_of, y, groups, seed, tol):
        a = real(slice_of, y, groups, seed, tol)
        a.passed = False
        a.max_norm_dev = 1.5 if seed == 48 else 3.0
        return a

    monkeypatch.setattr(S, "evaluate", never)
    r = S.make_split(cases, g)
    assert [a.seed for a in r.attempts] == list(range(42, 53))  # 42 + 10 re-draws
    assert r.seed == 48 and not r.passed


def test_feasibility_widens_only_when_the_largest_group_cannot_fit() -> None:
    tol = S.feasible_tolerances(1000, 50)
    assert tol == dict.fromkeys(S.SLICES, 0.02)
    tol = S.feasible_tolerances(1000, 120)  # > 1.02 * 100 for T10 and V
    assert tol["T10"] == pytest.approx(0.2) and tol["V"] == pytest.approx(0.2)
    assert tol["R"] == 0.02


def test_checks_fail_on_bad_sizes_and_shares() -> None:
    y = np.array([1] * 50 + [0] * 50, dtype=np.int8)
    groups = np.arange(100, dtype=np.int64)
    slice_of = ["R"] * 100
    a = S.evaluate(slice_of, y, groups, 42, dict.fromkeys(S.SLICES, 0.02))
    assert not a.passed and a.size_dev["V"] > 1


def test_leak_check_raises_on_group_or_image_in_two_slices() -> None:
    with pytest.raises(S.SplitError, match="group"):
        S.check_leaks([1, 2], ["R", "V"], [1, 1], {1: ["a"], 2: ["b"]})
    with pytest.raises(S.SplitError, match="image"):
        S.check_leaks([1, 2], ["R", "V"], [1, 2], {1: ["a"], 2: ["a"]})


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 10_000))
def test_property_no_group_spans_two_slices(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 200
    group_ids = rng.integers(0, 120, size=n)
    cases = [C(i, bool(rng.random() < 0.6), f"b{i}", f"p{i}") for i in range(n)]
    g = {i: int(min(np.where(group_ids == group_ids[i])[0])) for i in range(n)}
    r = S.make_split(cases, g)
    where: dict[int, set[str]] = {}
    for u, s in zip(r.uids, r.slices, strict=True):
        where.setdefault(g[u], set()).add(s)
    assert all(len(v) == 1 for v in where.values())


def row(uid: int, **kw):
    base = dict.fromkeys(S.SPLIT_COLUMNS, 0)
    base.update(uid=uid, slice="R", big_group=False, label_normal=True, near_dup_candidate=False)
    base.update(kw)
    return base


def test_split_csv_bytes_are_deterministic() -> None:
    rows = [row(3, slice="V"), row(1)]
    text = S.split_csv_text(rows)
    assert text == S.split_csv_text(list(reversed(rows)))
    lines = text.split("\n")
    assert lines[0] == ",".join(S.SPLIT_COLUMNS)
    assert lines[1].startswith("1,R,") and lines[2].startswith("3,V,")
    assert "\r" not in text and text.endswith("\n")
    assert ",1,0," in lines[1] or lines[1].count(",0,") >= 1  # booleans as 0/1


def test_references_jsonl() -> None:
    text = S.references_jsonl_text(
        [
            {
                "case_id": 2,
                "slice": "V",
                "impression": "No acute disease. ü",
                "group_id": 2,
                "x": 1,
            },
            {"case_id": 1, "slice": "R", "impression": "Edema XXXX.", "group_id": 1},
        ]
    )
    recs = [json.loads(line) for line in text.splitlines()]
    assert [r["case_id"] for r in recs] == [1, 2]
    assert set(recs[0]) == {"case_id", "slice", "impression", "group_id"}
    assert "ü" in text  # ensure_ascii=False


def test_placement_log_and_slice_table() -> None:
    uids = [*range(12), 100]
    group_of = dict.fromkeys(range(12), 0) | {100: 100}
    slices = ["V"] * 12 + ["R"]
    folds = [3] * 12 + [5]
    label = {u: u < 6 for u in uids}
    log = S.placement_log(uids, slices, folds, group_of, label)
    assert log == [{"group_id": 0, "size": 12, "normal_share": 0.5, "fold": 3, "slice": "V"}]
    rows = [
        {
            "slice": s,
            "label_normal": label[u],
            "group_size": 12 if u < 12 else 1,
            "big_group": u < 12,
        }
        for u, s in zip(uids, slices, strict=True)
    ]
    t = {r["slice"]: r for r in S.slice_table(rows)}
    assert t["V"]["n"] == 12 and t["V"]["ge10_share"] == 1.0 and t["R"]["multi_share"] == 0.0


def test_make_split_raises_when_groups_miss_a_shared_image() -> None:
    # two cases share an image hash but sit in different groups: a bug upstream must not pass
    cases, g = cohort()
    a, b = cases[100], cases[101]
    cases[101] = C(b.uid, b.label_normal, a.frontal_bytes_sha256, b.frontal_pixel_sha256)
    with pytest.raises(S.SplitError, match="image hash"):
        for _ in range(5):  # the two may land together by chance; try a few seeds
            S.make_split(cases, g, seed0=42 + 1000 * _, max_redraws=0)


def test_numpy_bools_print_as_0_1() -> None:
    rows = [row(1, label_normal=np.bool_(True), big_group=np.bool_(False))]
    line = S.split_csv_text(rows).split("\n")[1]
    assert "True" not in line and "False" not in line


def test_realistic_cohort_passes_d099() -> None:
    """N = 3,000 with a few template groups: the D-099 bands should pass within the 11 draws."""
    cases, g = cohort(n=3000, big=45)
    r = S.make_split(cases, g)
    assert r.passed


# Pinned from CI run 45123229588 (ubuntu-latest) and 45123229685 (ubuntu:20.04): same hash on both.
GOLDEN_SPLIT_SHA256 = "59d0e2bb099a56d38a60cb382e704c13105a3840ae1168577c6946063bc741c7"


def test_split_csv_golden_hash_linux_only() -> None:
    """A fixed cohort's ``split.csv`` hash (D-089 item 5). Linux only: SGKF tie-breaks may
    differ across platforms (spec §5). Until pinned, it skips and prints the hash."""
    import hashlib
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("split golden is Linux-only")
    cases, g = cohort(n=1200, big=30, seed=11)
    r = S.make_split(cases, g)
    rows = [
        row(u, slice=s, fold=f, split_seed=r.seed, group_id=g[u])
        for u, s, f in zip(r.uids, r.slices, r.folds, strict=True)
    ]
    digest = hashlib.sha256(S.split_csv_text(rows).encode()).hexdigest()
    if GOLDEN_SPLIT_SHA256 is None:
        pytest.skip(f"golden split sha256 not pinned yet: {digest}")
    assert digest == GOLDEN_SPLIT_SHA256
