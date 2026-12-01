"""D-147 gate with D-164's orientation (spec research/d147_lexicon_choice.md v2.2 §5 items 9-13)."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import gate as Gt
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
    assert np.isnan(
        Gt.degradation(o, np.array([[np.nan, 0.1]]), np.array([[True, True]]), "rougeL_f1")[0, 0]
    )


def _setup(n=400, per_seed=40, shift=0.3, short_seed=None):
    """40 of 400 cases edited in every seed (n_inj = ceil(0.1 * 400) = 40), each edit lowering
    ROUGE-L by ``shift``; kinds cycle fp1, fn, lat, fp2 (25% generic)."""
    cases = make_cases(list(range(n)))
    orig = np.full((n, 5), 0.5)
    table = make_table(cases, SEEDS, {NO_IMAGE: {"rougeL_f1": orig}})
    rows = []
    kinds = ["fp1", "fn", "lat", "fp2"]
    for s in SEEDS:
        k = per_seed - 10 if s == short_seed else per_seed
        for i in range(k):
            rows.append(
                {
                    "form": "stripped",
                    "label": f"d147-{kinds[i % 4]}",
                    "case_id": str(i + 1),
                    "seed": s,
                    "rougeL_f1": 0.5 - shift,
                }
            )
    pert = Gt.perturbed_from_rows(table, rows, "rougeL_f1", rate=0.10, form="stripped")
    idx = family_indices(np.random.default_rng(7), table.cases.n_groups, 2000)
    return table, orig, pert, idx


def test_gate_passes_with_a_large_dose_and_reports_k_and_x() -> None:
    table, orig, pert, idx = _setup()
    assert pert.n_inj == 40 and pert.edited.sum() == 200
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    # mean degradation = 40 cases x 0.3 / 400 = 0.03 (same cases in every seed)
    assert r["mean_degradation"] == pytest.approx(0.03)
    assert r["passed"] and r["lower"] >= 0.01
    assert r["k_pooled"] == pytest.approx(10.0)  # 100 * 200 / (5 * 400)
    assert r["x_generic_pct"] == pytest.approx(25.0)  # 10 of 40 per seed are fp2
    assert r["pass_wording"] == (
        "positive control: 10.0 injected errors per 100 cases, 25% of them generic "
        "normal-statement flips"
    )
    # specific dose: (40/400) x mean(0.3, 0.3, 0.3) = 0.03
    assert r["specific_dose"]["value"] == pytest.approx(0.03)
    assert r["calibration"]["delta_in_errors_per_100"] == pytest.approx(100 * 0.01 / 0.3)
    assert not r["carried_by_generic"] and not r["dose_shortfall"]


def test_gate_fails_small_shift_and_dose_shortfall_wording() -> None:
    table, orig, pert, idx = _setup(shift=0.05)
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    assert not r["passed"] and r["fail_wording"] == "undetermined: insensitive at δ = 0.01"
    table, orig, pert, idx = _setup(shift=0.05, short_seed=3000)
    r = Gt.gate(
        "rougeL_f1", orig, pert, np.ones(400, bool), table.cases.group, idx, delta=0.01, level=0.90
    )
    assert r["dose_shortfall"] and r["fail_wording"].startswith(
        "undetermined (dose not reached: min 30 of 40"
    )


def test_gate_case_set_and_gate_fn_cache() -> None:
    table, orig, pert, idx = _setup()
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
    assert fn("rougeL_f1", 0.95) is r


def test_perturbed_rows_refuse_duplicates_and_unknown_kinds() -> None:
    table, _, _, _ = _setup(n=8, per_seed=1)
    row = {"form": "stripped", "label": "d147-fp1", "case_id": "1", "seed": 1000, "rougeL_f1": 0.1}
    with pytest.raises(Gt.StatsError, match="twice"):
        Gt.perturbed_from_rows(table, [row, row], "rougeL_f1", rate=0.1, form="stripped")
    with pytest.raises(Gt.StatsError, match="kind"):
        Gt.perturbed_from_rows(
            table, [row | {"label": "d147-zz"}], "rougeL_f1", rate=0.1, form="stripped"
        )
