"""D-147 gate with D-164's orientation (spec research/d147_lexicon_choice.md v2.2 §5 items 9-13)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import gate as Gt
from vlsft.analysis import verdicts as V
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import NO_IMAGE
from vlsft.analysis.typei import family_indices

SEEDS = [1000, 2000, 3000, 4000, 5000]


def test_degradation_orientation_d164() -> None:
    o = np.array([[0.5, 0.5]])
    p = np.array([[0.3, np.nan]])
    e = np.array([[True, False]])
    # ROUGE-L / RadGraph: original - perturbed = +0.2 (a degradation is positive); unedited = 0
    assert Gt.degradation(o, p, e, "rougeL_f1").tolist() == [[pytest.approx(0.2), 0.0]]
    assert Gt.degradation(o, p, e, "radgraph_partial")[0, 0] == pytest.approx(0.2)
    # GREEN count: perturbed - original = +1 when the edit adds one significant error
    g = Gt.degradation(np.array([[1.0]]), np.array([[2.0]]), np.array([[True]]), "green_sig_count")
    assert g[0, 0] == 1.0
    # D-147's literal "perturbed - original" for a score would be negative and could never pass
    assert -Gt.degradation(o, p, e, "rougeL_f1")[0, 0] < 0
    # an edited cell with a missing perturbed score is missing, never 0 (D-080)
    miss = Gt.degradation(o, np.array([[np.nan, 0.1]]), np.array([[True, True]]), "rougeL_f1")
    assert np.isnan(miss[0, 0])


KINDS4 = ["fp1", "fn", "lat", "fp2"]


def _setup(n=400, per_seed=40, shift=0.3, short_seed=None, shifts=None, jitter=0.0):
    """``per_seed`` of ``n`` cases edited in every seed (n_inj = ceil(0.1 n)), each edit lowering
    ROUGE-L by ``shift`` (or ``shifts[kind]``); kinds cycle fp1, fn, lat, fp2 (25% generic)."""
    cases = make_cases(list(range(n)))
    orig = np.full((n, 5), 0.5)
    outs = np.array([[f"out {i} {s}" for s in SEEDS] for i in range(n)], dtype=object)
    table = make_table(cases, SEEDS, {NO_IMAGE: {"rougeL_f1": orig}}, outputs={NO_IMAGE: outs})
    rows, assign = [], {}
    for j, s in enumerate(SEEDS):
        k = per_seed - 10 if s == short_seed else per_seed
        assign[s] = []
        for i in range(k):
            kd = KINDS4[i % 4]
            sh = (shifts or {}).get(kd, shift) + jitter * ((i % 3) - 1)  # mean-zero spread
            assign[s].append({"uid": str(i + 1), "type": kd, "original": outs[i, j]})
            rows.append(
                {
                    "form": "stripped",
                    "label": f"d147-{kd}",
                    "case_id": str(i + 1),
                    "seed": s,
                    "arm": "A1",
                    "rougeL_f1": 0.5 - sh,
                }
            )
    pert = Gt.perturbed_from_rows(
        table,
        rows,
        "rougeL_f1",
        rate=0.10,
        form="stripped",
        comparator=NO_IMAGE,
        assignments=assign,
    )
    idx = family_indices(np.random.default_rng(7), table.cases.n_groups, 2000)
    return table, orig, pert, idx, rows, assign


def test_gate_passes_with_a_large_dose_and_reports_k_and_x() -> None:
    table, orig, pert, idx, _, _ = _setup()
    assert pert.n_inj == 40 and pert.edited.sum() == 200
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    # mean degradation = 40 cases x 0.3 / 400 = 0.03 (same cases in every seed)
    assert r["mean_degradation"] == pytest.approx(0.03)
    assert r["passed"] and r["lower"] >= 0.01
    assert r["k_pooled"] == pytest.approx(10.0)  # 100 * 200 / (5 * 400)
    assert r["x_generic_pct"] == pytest.approx(25.0)  # 10 of 40 per seed are fp2
    assert r["x_generic_pct_per_seed"] == [pytest.approx(25.0)] * 5
    assert r["pass_wording"] == (
        "positive control: 10.0 injected errors per 100 cases, 25% of them generic "
        "normal-statement flips"
    )
    # specific dose: (40/400) x mean(0.3, 0.3, 0.3) = 0.03
    assert r["specific_dose"]["value"] == pytest.approx(0.03)
    assert r["calibration"]["delta_in_errors_per_100"] == pytest.approx(100 * 0.01 / 0.3)
    assert r["per_type"]["fp1"]["achieved_per_seed"] == [10] * 5
    assert r["per_tier"]["generic"]["ci95"] == pytest.approx([0.3, 0.3])
    assert not r["carried_by_generic"] and not r["dose_shortfall"]


def test_carried_by_generic_and_specific_interval_spread() -> None:
    # specific edits barely move ROUGE-L and generic flips move it a lot: the gate passes, but the
    # specific-dose reading (0.1 x mean(0.02, 0.01, 0.03) = 0.002) stays below delta
    _, orig, pert, idx, _, _ = _setup(
        shifts={"fp1": 0.02, "fn": 0.01, "lat": 0.03, "fp2": 1.0}, jitter=0.01
    )
    groups = np.arange(400)
    r = Gt.gate("rougeL_f1", orig, pert, np.ones(400, bool), groups, idx, delta=0.01, level=0.90)
    assert r["passed"]
    assert r["specific_dose"]["value"] == pytest.approx(0.1 * (0.02 + 0.01 + 0.03) / 3)
    assert r["specific_dose"]["lower"] < r["specific_dose"]["upper"]  # a real spread
    assert r["carried_by_generic"]


def test_too_few_types() -> None:
    # 4 edits per seed: fp1 / fn / lat / fp2 one each per seed = 5 pooled < 10 -> "too few"
    _, orig, pert, idx, _, _ = _setup(n=40, per_seed=4)
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(40, bool), np.arange(40), idx, delta=0.01, level=0.90
    )
    assert r["per_type"]["fp1"]["too_few"]
    assert r["specific_dose"]["types_used"] == []
    assert r["specific_dose"]["too_few"] == ["fp1", "fn", "lat"]


def test_gate_fails_small_shift_and_dose_shortfall_wording() -> None:
    table, orig, pert, idx, _, _ = _setup(shift=0.05)
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    assert not r["passed"] and r["fail_wording"] == "undetermined: insensitive at δ"
    # through the §7.2a wording, δ's value appears once (review M1)
    w = V.wording(
        "rougeL_f1",
        delta=0.01,
        sig_models=False,
        sig_procedure=False,
        tost_models="equivalent",
        within_procedure=True,
        gate_models=r,
        gate_procedure=r,
    )
    assert w["text"] == "undetermined: insensitive at δ = 0.01"
    table, orig, pert, idx, _, _ = _setup(shift=0.05, short_seed=3000)
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    assert r["dose_shortfall"] and r["fail_wording"].startswith(
        "undetermined (dose not reached: min 30 of 40"
    )


def test_missing_perturbed_metric_is_dropped_and_counted() -> None:
    table, orig, _, idx, rows, assign = _setup()
    rows[0] = rows[0] | {"rougeL_f1": None}  # a GREEN-style parse failure on one perturbed pair
    pert = Gt.perturbed_from_rows(
        table,
        rows,
        "rougeL_f1",
        rate=0.10,
        form="stripped",
        comparator=NO_IMAGE,
        assignments=assign,
    )
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    assert r["n_dropped_missing"] == 1 and r["n_cases"] == 399
    assert r["n_edited_pairs_missing"] == 1
    assert r["per_type"]["fp1"]["n_edits"] == 49  # 50 fp1 edits, one with no score


def test_gate_case_set_and_gate_fn_cache() -> None:
    table, orig, pert, idx, _, _ = _setup()
    comp = np.ones(400, bool)
    comp[:20] = False  # these cases are not complete in the contrast
    fn = Gt.make_gate_fn(
        {"rougeL_f1": orig},
        {"rougeL_f1": pert},
        {"rougeL_f1": comp},
        table.cases.group,
        idx,
        {"rougeL_f1": 0.01},
    )
    r = fn("rougeL_f1", 0.95)
    assert r["n_cases"] == 380 and r["level"] == 0.95
    # per-error readings use every edited pair, not only the gate's case set (review M4)
    assert r["per_tier"]["specific"]["n_edits"] == 150
    assert fn("rougeL_f1", 0.95) is r


def test_perturbed_rows_refuse_bad_inputs() -> None:
    table, _, _, _, rows, assign = _setup(n=8, per_seed=2)
    kw = {"rate": 0.1, "form": "stripped", "comparator": NO_IMAGE}
    with pytest.raises(Gt.StatsError, match="no perturbed score row"):
        Gt.perturbed_from_rows(table, rows[1:], "rougeL_f1", assignments=assign, **kw)
    with pytest.raises(Gt.StatsError, match="arm"):
        Gt.perturbed_from_rows(
            table, [rows[0] | {"arm": "Bt"}, *rows[1:]], "rougeL_f1", assignments=assign, **kw
        )
    bad = {s: list(v) for s, v in assign.items()}
    bad[1000] = [bad[1000][0] | {"original": "a donor output"}, *bad[1000][1:]]
    with pytest.raises(Gt.StatsError, match="not the comparator"):
        Gt.perturbed_from_rows(table, rows, "rougeL_f1", assignments=bad, **kw)
    with pytest.raises(Gt.StatsError, match="twice"):
        Gt.perturbed_from_rows(table, [*rows, rows[0]], "rougeL_f1", assignments=assign, **kw)
