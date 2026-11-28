"""T-RG-1-5 (M5 spec §3.4, §5 R4; D-172 R4a-c). Annotations are hand-built in RadGraph's format:
``{"entities": {"1": {"tokens": str, "label": str, "relations": [[type, target_id], ...]}}}``."""

from __future__ import annotations

import math

import _score_helpers  # noqa: F401  (puts score/ on sys.path)
import pytest
from vlsft_score import radgraph_f1 as rg


def ent(tokens: str, label: str, *rels: tuple[str, str]) -> dict:
    return {"tokens": tokens, "label": label, "relations": [list(r) for r in rels]}


def ann(**entities: dict) -> dict:
    return {"text": "", "entities": dict(entities)}


EFF_LEFT = ann(**{"1": ent("effusion", "OBS-DP", ("located_at", "2")), "2": ent("left", "ANAT-DP")})
EFF_LEFT_TGT_OBS = ann(
    **{"1": ent("effusion", "OBS-DP", ("located_at", "2")), "2": ent("left", "OBS-DP")}
)
NO_REL = ann(**{"1": ent("effusion", "OBS-DP"), "2": ent("left", "ANAT-DP")})
EMPTY = ann()


# -------------------------------------------------------------------- T-RG-2 relation F1 (R4b)


def test_relation_f1_identical_is_one() -> None:
    assert rg.relation_f1(EFF_LEFT, EFF_LEFT) == 1.0


def test_relation_f1_no_relations_on_either_side_is_zero() -> None:
    assert rg.relation_f1(NO_REL, NO_REL) == 0.0  # RadCliQ convention (R4c)


def test_relation_f1_one_side_without_relations_is_zero() -> None:
    assert rg.relation_f1(NO_REL, EFF_LEFT) == 0.0
    assert rg.relation_f1(EFF_LEFT, NO_REL) == 0.0


def test_relation_f1_target_label_must_match() -> None:
    """R4b keeps the target label (RadGraph paper §5.2); ``complete``'s tuple drops it."""
    assert rg.relation_f1(EFF_LEFT_TGT_OBS, EFF_LEFT) == 0.0

    def rel4(a: dict) -> set:
        return {t for t in rg.complete_tuples(a) if len(t) == 4}

    assert (
        rel4(EFF_LEFT_TGT_OBS) == rel4(EFF_LEFT) == {("effusion", "OBS-DP", "located_at", "left")}
    )


def test_relation_f1_partial_overlap() -> None:
    ref = ann(
        **{
            "1": ent("effusion", "OBS-DP", ("located_at", "2")),
            "2": ent("left", "ANAT-DP"),
            "3": ent("opacity", "OBS-DP", ("located_at", "4")),
            "4": ent("base", "ANAT-DP"),
        }
    )
    # hyp has one of the two relations: P = 1, R = 1/2, F1 = 2/3
    assert math.isclose(rg.relation_f1(EFF_LEFT, ref), 2 / 3)


def test_relation_f1_zero_entities() -> None:
    assert rg.relation_f1(EMPTY, EFF_LEFT) == 0.0


# ------------------------------------------------------- T-RG-3 simple recomputed (R4a alias)


def test_simple_f1_from_annotations() -> None:
    assert rg.simple_f1(EFF_LEFT, EFF_LEFT) == 1.0
    assert rg.simple_f1(EMPTY, EFF_LEFT) == 0.0
    hyp = ann(**{"1": ent("effusion", "OBS-DP")})
    # one of two reference entities: P = 1, R = 1/2
    assert math.isclose(rg.simple_f1(hyp, EFF_LEFT), 2 / 3)


# ------------------------------------------------------------------ T-RG-1 re-alignment


def test_realign_with_empty_pairs() -> None:
    refs = ["ref a", "ref b", "", "ref d"]
    hyps = ["hyp a", "", "hyp c", "hyp d"]
    # F1RadGraph(reward_level="all") output: lists over all pairs, annotations only for
    # pairs where neither side is empty (indices 0 and 3 here).
    rewards = ([1.0, 0.0, 0.0, 2 / 3], [1.0, 0.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.5])
    hyp_anns = [EFF_LEFT, ann(**{"1": ent("effusion", "OBS-DP")})]
    ref_anns = [EFF_LEFT, EFF_LEFT]
    out = rg.realign(refs, hyps, rewards, hyp_anns, ref_anns)
    assert [o["hyp_ann"] is None for o in out] == [False, True, True, False]
    assert out[3]["ref_ann"] == EFF_LEFT
    assert out[3]["radgraph_simple"] == pytest.approx(2 / 3)
    assert out[1]["radgraph_partial"] == 0.0


def test_realign_detects_a_shifted_annotation_list() -> None:
    refs, hyps = ["a", "b"], ["a", "b"]
    rewards = ([1.0, 2 / 3], [1.0, 0.5], [1.0, 0.5])
    hyp_anns = [ann(**{"1": ent("effusion", "OBS-DP")}), EFF_LEFT]  # swapped order
    with pytest.raises(rg.AlignmentError):
        rg.realign(refs, hyps, rewards, hyp_anns, [EFF_LEFT, EFF_LEFT])


def test_realign_rejects_wrong_lengths() -> None:
    with pytest.raises(rg.AlignmentError):
        rg.realign(["a"], ["a"], ([1.0], [1.0], [1.0]), [], [])


# ------------------------------------------------------------- T-RG-4/5 R4c view and guards


def test_pair_columns_flags() -> None:
    cols = rg.relation_columns(NO_REL, NO_REL)
    assert cols["radgraph_relation_f1"] == 0.0
    assert cols["rg_ref_has_relations"] is False
    assert cols["rg_neither_has_relations"] is True
    assert cols["rg_either_zero_entities"] is False
    assert cols["rg_ref_zero_entities"] is False
    cols = rg.relation_columns(EMPTY, EFF_LEFT)
    assert cols["rg_either_zero_entities"] is True and cols["rg_ref_has_relations"] is True
    assert cols["rg_ref_zero_entities"] is False  # D-242: only the reference counts
    cols = rg.relation_columns(EFF_LEFT, EMPTY)
    assert cols["rg_ref_zero_entities"] is True
    cols = rg.relation_columns(None, None)  # an empty side: no annotations at all
    assert cols["radgraph_relation_f1"] == 0.0 and cols["rg_either_zero_entities"] is True
    assert cols["rg_ref_zero_entities"] is None  # not annotated here: unknown, not "zero"


def test_conditional_view_keeps_pairs_whose_reference_has_relations() -> None:
    rows = [
        rg.relation_columns(EFF_LEFT, EFF_LEFT),
        rg.relation_columns(NO_REL, NO_REL),
        rg.relation_columns(NO_REL, EFF_LEFT),
    ]
    view = rg.conditional_view(rows)
    assert view["n"] == 2
    assert view["mean_relation_f1"] == pytest.approx(0.5)
    shares = rg.guard_shares(rows)
    assert shares == {
        "ref_no_relations": pytest.approx(1 / 3),
        "neither_relations": pytest.approx(1 / 3),
        "either_zero_entities": 0.0,
    }


def test_partial_units_k() -> None:
    """D-146's k: the number of RadGraph partial-level units in a reference."""
    assert rg.partial_units(EFF_LEFT) == 2
    assert rg.partial_units(EMPTY) == 0
    dup = ann(**{"1": ent("effusion", "OBS-DP"), "2": ent("effusion", "OBS-DP")})
    assert rg.partial_units(dup) == 1  # a set, as in RadGraph's reward
