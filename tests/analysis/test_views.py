"""BH, the D-079 family, D-241 BERTScore views and D-242's zero-entity condition."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import views as Vw
from vlsft.analysis.bh import bh
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import IMAGE, NO_IMAGE
from vlsft.analysis.typei import family_indices, seed_averaged

SEEDS = [1000, 2000, 3000, 4000, 5000]


def test_bh_hand_values() -> None:
    r = bh([0.01, 0.04, 0.03, 0.2], 0.10)
    # sorted 0.01, 0.03, 0.04, 0.2 vs thresholds 0.025, 0.05, 0.075, 0.1 -> k = 3
    assert r["rejected"] == [True, True, True, False]
    # m p / j sorted: 0.04, 0.06, 0.0533, 0.2 -> running min from the right
    assert r["adjusted"] == pytest.approx([0.04, 4 * 0.04 / 3, 4 * 0.04 / 3, 0.2])


def _bert_table(n=40, n_empty=10):
    cases = make_cases(list(range(n)))
    img = np.full((n, 5), 0.3)
    noimg = np.full((n, 5), 0.3)
    noimg[:n_empty] = -1.996  # RadEval's value for an empty string (D-241)
    empty = np.zeros((n, 5), bool)
    empty[:n_empty] = True
    rng = np.random.default_rng(0)
    gs = rng.uniform(0, 1, (n, 5))
    return make_table(
        cases,
        SEEDS,
        {
            IMAGE: {"bertscore_f1": img, "output_empty": False, "green_score": gs},
            NO_IMAGE: {"bertscore_f1": noimg, "output_empty": empty, "green_score": gs},
        },
    )


def test_bertscore_views_label_and_empty_driven_share() -> None:
    t = _bert_table()
    idx = family_indices(np.random.default_rng(1), t.cases.n_groups, 1000)
    fam = Vw.secondary_family(
        t,
        ["green_score", "bertscore_f1"],
        IMAGE,
        NO_IMAGE,
        idx,
        np.random.default_rng(2),
        n_perm=2000,
        batch=1000,
    )
    assert fam["metrics"]["bertscore_f1"]["bh_rejected"]  # 10 of 40 cases differ by 2.296
    v = Vw.bertscore_views(
        t,
        IMAGE,
        NO_IMAGE,
        fam,
        idx,
        np.random.default_rng(2),
        n_perm=2000,
        form="stripped",
        batch=1000,
    )
    assert v["any_empty"]
    # C_E = (1/40) * 10 * 2.296 = 0.574 = D (every other case has Delta 0)
    assert v["empty_driven"]["C_E"] == pytest.approx(0.574)
    assert v["empty_driven"]["C_E_over_D"] == pytest.approx(1.0)
    cc = v["views"]["complete_case"]
    assert cc["retention"] == {"kept": 30, "dropped": 10} and cc["mean_delta"] == 0.0
    assert v["views"]["radsum_0"]["mean_delta"] == pytest.approx(10 * 0.3 / 40)
    assert v["label"] == "sensitive to empty outputs" and "complete_case" in v["label_views"]
    assert v["empty_rates"]["comparator"]["empty_rate_pooled"] == pytest.approx(0.25)


def test_no_empty_output_runs_no_view() -> None:
    t = _bert_table(n_empty=0)
    idx = family_indices(np.random.default_rng(1), t.cases.n_groups, 1000)
    fam = {"order": ["bertscore_f1"], "metrics": {"bertscore_f1": {"p": 1.0}}, "q": 0.1}
    v = Vw.bertscore_views(
        t,
        IMAGE,
        NO_IMAGE,
        fam,
        idx,
        np.random.default_rng(2),
        n_perm=2000,
        form="stripped",
        batch=1000,
    )
    assert v["views"] is None and v["label"] is None


def _rg_table(shift_entity=0.0):
    n = 80
    cases = make_cases(list(range(n)))
    rng = np.random.default_rng(4)
    base = rng.uniform(0.2, 0.6, (n, 1)) + np.zeros((n, 5))
    zero = np.array([[i < 20] * 5 for i in range(n)], dtype=object)  # 20 zero-entity refs
    zero[79] = None  # RadGraph skipped this pair: unknown
    noise = rng.normal(0, 0.001, (n, 5))
    sh = np.where(np.arange(n)[:, None] >= 20, shift_entity, 0.0)
    return make_table(
        cases,
        SEEDS,
        {
            IMAGE: {"radgraph_partial": base + noise + sh, "rg_ref_zero_entities": zero},
            NO_IMAGE: {"radgraph_partial": base, "rg_ref_zero_entities": zero},
        },
    )


def test_entity_mask_and_zero_entity_condition() -> None:
    t = _rg_table()
    em = Vw.entity_mask(t, IMAGE)
    assert (em["n_with_entity"], em["n_zero_entity"], em["n_unknown"]) == (59, 20, 1)
    idx = family_indices(np.random.default_rng(1), t.cases.n_groups, 1000)
    from vlsft.analysis.table import oriented_delta

    dbar = seed_averaged(oriented_delta(t, "radgraph_partial", IMAGE, NO_IMAGE))
    ok = Vw.zero_entity_condition(
        dbar,
        em["mask"],
        t.cases.group,
        idx,
        delta=0.01,
        level=0.90,
        gate_fn=lambda m, _lv: {"passed": True, "n": int(m.sum())},
    )
    assert ok["holds"] and ok["gate"]["n"] == 59 and ok["override"] is None
    bad = Vw.zero_entity_condition(
        dbar,
        em["mask"],
        t.cases.group,
        idx,
        delta=0.01,
        level=0.90,
        gate_fn=lambda _m, _lv: {"passed": False},
    )
    assert not bad["holds"] and bad["override"] == Vw.ZERO_ENTITY_TEXT
    t2 = _rg_table(shift_entity=0.03)  # the entity cases move by more than delta
    dbar2 = seed_averaged(oriented_delta(t2, "radgraph_partial", IMAGE, NO_IMAGE))
    r = Vw.zero_entity_condition(
        dbar2, em["mask"], t2.cases.group, idx, delta=0.01, level=0.90, gate_fn=None
    )
    assert not r["tost"]["passed"] and not r["holds"]
