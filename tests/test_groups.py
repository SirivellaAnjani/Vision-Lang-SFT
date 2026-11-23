"""M1 spec §2.5: duplicate groups (D-037, D-174 §4.8) and the stop check (D-118)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vlsft.data import groups as G


@dataclass(frozen=True)
class C:
    uid: int
    findings: str
    label_normal: bool = True
    frontal_bytes_sha256: str = ""
    frontal_pixel_sha256: str = ""
    lateral_bytes_sha256: str | None = None
    lateral_pixel_sha256: str | None = None


def mk(uid: int, findings: str, fb: str | None = None, fp: str | None = None, **kw) -> C:
    return C(
        uid,
        findings,
        frontal_bytes_sha256=fb or f"b{uid}",
        frontal_pixel_sha256=fp or f"p{uid}",
        **kw,
    )


def test_text_edges_use_the_d174_key() -> None:
    cases = [
        mk(5, "Heart normal. Lungs clear."),
        mk(3, "heart normal lungs clear"),
        mk(9, "Other."),
    ]
    g = G.build_groups(cases)
    assert g[5] == g[3] == 3
    assert g[9] == 9


def test_missing_space_after_period_still_groups() -> None:
    g = G.build_groups([mk(1, "bilaterally.There is"), mk(2, "bilaterally. There is")])
    assert g[1] == g[2]


def test_byte_pixel_and_cross_view_edges() -> None:
    cases = [
        mk(1, "a", fb="X"),
        mk(2, "b", fb="X"),  # same frontal bytes
        mk(3, "c", fp="P"),
        mk(4, "d", fp="P"),  # same frontal pixels
        mk(5, "e", lateral_bytes_sha256="L"),
        mk(6, "f", fb="L"),  # 5's lateral == 6's frontal (one hash space)
        mk(7, "g"),
    ]
    g = G.build_groups(cases)
    assert g[1] == g[2] == 1
    assert g[3] == g[4] == 3
    assert g[5] == g[6] == 5
    assert g[7] == 7


def test_transitive_components_take_the_smallest_uid() -> None:
    cases = [mk(10, "x", fb="A"), mk(4, "y", fb="A", fp="Q"), mk(7, "z", fp="Q"), mk(2, "z")]
    g = G.build_groups(cases)
    assert set(g.values()) == {2}


@given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4)), min_size=1, max_size=30))
def test_group_id_is_always_the_smallest_member(keys: list[tuple[int, int]]) -> None:
    cases = [mk(i, f"t{a}", fb=f"h{b}") for i, (a, b) in enumerate(keys)]
    g = G.build_groups(cases)
    for gid in set(g.values()):
        assert gid == min(u for u, v in g.items() if v == gid)


def test_stop_check_raises_above_five_percent_with_details() -> None:
    big = [mk(i, "No acute findings.", label_normal=(i % 2 == 0)) for i in range(6)]
    rest = [mk(100 + i, f"unique {i}") for i in range(94)]  # N = 100, limit 5
    cases = big + rest
    with pytest.raises(G.StopCheckError) as e:
        G.stop_check(cases, G.build_groups(cases))
    r = e.value.report[0]
    assert r["size"] == 6 and r["normal_share"] == 0.5 and len(r["sample_findings"]) == 5


def test_stop_check_passes_at_exactly_five_percent() -> None:
    cases = [mk(i, "same") for i in range(5)] + [mk(100 + i, f"u{i}") for i in range(95)]
    summary = G.stop_check(cases, G.build_groups(cases))
    assert summary["passed"] and summary["largest"][0]["size"] == 5


def test_group_columns() -> None:
    cases = [mk(i, "same") for i in range(3)] + [mk(100 + i, f"u{i}") for i in range(197)]
    g = G.build_groups(cases)
    cols = G.group_columns([c.uid for c in cases], g, n=len(cases))
    assert cols[0] == {"group_id": 0, "group_size": 3, "dup_stratum": "multi", "big_group": True}
    assert cols[100]["dup_stratum"] == "singleton" and cols[100]["big_group"] is False
