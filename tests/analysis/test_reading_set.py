"""D-165 reading set, D-243 coder-2 order and the side flagger, hand-worked."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import labels as L
from vlsft.analysis import reading_set as R
from vlsft.analysis import sides

V = R.Values(
    budget_min=480,
    floor_min=200,
    shares={"CG": 0.4, "CR": 0.2, "X": 0.2, "O": 0.2},
    minutes_per_case={"CG": 2.5, "CR": 2.5, "X": 2, "O": 2},
    pair_minutes=2,
    replication=0.25,
    mismatch_bins={"high": 70, "low": 30},
)
BIG = {"CG": 999, "CR": 999, "X": 999, "O": 999}


@pytest.mark.parametrize(
    ("cost_l", "n", "total", "floor"),
    [
        # research/reading_set_choice.md R4 table rows
        (180, {"CG": 48, "CR": 24, "X": 30, "O": 30}, 480, False),
        (240, {"CG": 38, "CR": 19, "X": 24, "O": 24}, 240 + 95 + 47.5 + 48 + 48, False),
        (300, {"CG": 32, "CR": 16, "X": 20, "O": 20}, 500, True),
    ],
)
def test_sizes_match_the_r4_table(cost_l, n, total, floor) -> None:
    s = R.sizes(BIG, cost_l, V)
    assert s["n"] == n and s["coder1_minutes"] == pytest.approx(total)
    assert s["floor_fired"] == floor


def test_rollover_from_a_stratum_read_in_full() -> None:
    s = R.sizes({"CG": 10, "CR": 999, "X": 999, "O": 999}, 180, V)
    # CG: 120 min available, 10 cases read in full (25 min) -> 95 min roll to CR: 60 + 95 = 155
    assert s["n"]["CG"] == 10 and s["n"]["CR"] == int(155 / 2.5)


def test_case_estimates_r2() -> None:
    # the re-check M2 example: 1 flagged pair with E, 4 unflagged changed pairs, the read
    # unflagged pair without E -> true share 0.2 (a plain mean would say 0.5)
    assert R.case_estimate("L", 5, [("flagged", True), ("unflagged", False)], u=4) == 0.2
    assert R.case_estimate("CG", 3, [("all", True)]) == pytest.approx(3 / 5)
    assert R.case_estimate("CG", 4, [("all", True), ("all", False)]) == pytest.approx(0.4)


def test_side_flagger_rules() -> None:
    assert sides.side_set("Left pleural effusion.") == {"L"}
    assert sides.side_set("No left pleural effusion.") == frozenset()  # negated
    assert sides.side_set("Right greater than left effusions.") == {"B"}
    assert sides.side_set("Normal right heart border.") == frozenset()  # anatomy, no abnormality
    assert sides.side_set("Left lateral decubitus film.") == frozenset()  # film descriptor
    assert sides.side_set("Bibasilar atelectasis.") == {"B"}
    assert sides.flagged("Left effusion.", "Right effusion.")
    assert not sides.flagged("Left effusion.", "Small left effusion.")
    assert sides.names_side("No acute right pulmonary findings")  # L membership is any mention


def test_strata_precedence() -> None:
    ids = ["1", "2", "3", "4", "5", "6"]
    changed = np.array([[1, 1, 1, 0, 0]] * 5 + [[0] * 5], dtype=bool)
    cons = {
        "green_sig_count": np.array(
            [L.HELPED, L.HELPED, L.NO_CHANGE, L.NO_CHANGE, L.MIXED, L.HELPED]
        ),
        "radgraph_partial": np.array([L.NO_CHANGE, L.HURT, L.HURT, L.NO_CHANGE, L.MIXED, L.HELPED]),
        "rougeL_f1": np.array([L.NO_CHANGE] * 3 + [L.HELPED, L.MIXED, L.HELPED]),
    }
    named = np.array([True, False, False, False, False, True])
    st = R.assign_strata(ids, changed, cons, named)
    assert st.tolist() == ["L", "CG", "CR", "X", "O", "G0"]  # case 6 never changed
    assert R.direction_cell("CG", 1, cons) == "conflicting"  # GREEN helped, RadGraph hurt


def test_draw_weights_and_coder2_order() -> None:
    n = 40
    ids = [str(i + 1) for i in range(n)]
    changed = np.ones((n, 5), dtype=bool)
    cons = {
        "green_sig_count": np.array([L.HELPED] * 20 + [L.NO_CHANGE] * 20),
        "radgraph_partial": np.array([L.NO_CHANGE] * 40),
        "rougeL_f1": np.array([L.NO_CHANGE] * 30 + [L.HELPED] * 10),
    }
    st = R.assign_strata(ids, changed, cons, np.zeros(n, bool))
    small = R.Values(**{**V.__dict__, "budget_min": 20, "floor_min": 20})
    d = R.draw(ids, st, changed, np.zeros((n, 5), bool), cons, small, np.random.default_rng(0))
    # B' = 20: CG floor(8 / 2.5) = 3 of 20 (not full, no carry); CR has no case, so it is "read in
    # full" and its 4 min roll to X: floor((4 + 4) / 2) = 4 of 10; O: floor(4 / 2) = 2 of 10
    assert d["sizes"]["n"] == {"CG": 3, "CR": 0, "X": 4, "O": 2}
    cg = [p for p in d["pairs"] if p["stratum"] == "CG"]
    assert all(p["pi"] == pytest.approx((3 / 20) * 1.25 / 5) for p in cg)
    assert all(p["case_weight"] == pytest.approx(20 / 3) for p in cg)
    assert sum(p["two_reads"] for p in cg if not p["replicate"]) == 1  # round(0.25 x 3) = 1
    read = {p["case"]: p["stratum"] for p in d["pairs"]}
    order = R.coder2_order(read, np.random.default_rng(1))
    assert sorted(order) == sorted(read) and len(order) == len(set(order))


def test_mismatched_bins() -> None:
    n = 6
    ids = [str(i) for i in range(n)]
    real = np.array([[f"r{i}"] * 5 for i in range(n)], dtype=object)
    donor = real.copy()
    donor[0] = ["Left effusion."] * 5  # side pair: donor ref names a side and sides differ
    donor[1, :3] = "x"  # m = 3 -> high bin
    donor[2, :1] = "y"  # m = 1 -> low bin
    r = R.mismatched_pass(
        ids, real, donor, np.array([True] + [False] * 5), ["n"] * n, V, np.random.default_rng(0)
    )
    s = r["summary"]
    assert s["side_take_all_cases"] == 1 and s["m0_identical_all_seeds"] == 3
    assert s["high"]["N"] == 1 and s["low"]["N"] == 1
