"""§7.5a cross-metric sign agreement (D-244) on a hand-worked 6-case example."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import agreement as A
from vlsft.analysis.typei import family_indices

# Per case, the per-seed Delta of each primary (+1 helped, -1 hurt, 0 no change), all 5 seeds:
#   case 1: ROUGE-L +, RadGraph +, GREEN +    (3 moved, all agree)
#   case 2: ROUGE-L +, RadGraph -, GREEN 0    (2 moved, opposite)
#   case 3: ROUGE-L +, RadGraph +, GREEN -    (3 moved, GREEN opposite)
#   case 4: ROUGE-L -, others 0               (1 moved: not in the population)
#   cases 5-6: identical text in every seed
SIGNS = {
    "rougeL_f1": [1, 1, 1, -1, 0, 0],
    "radgraph_partial": [1, -1, 1, 0, 0, 0],
    "green_sig_count": [1, 0, -1, 0, 0, 0],
}


def _run():
    deltas = {m: np.repeat(np.array(v, float)[:, None], 5, axis=1) for m, v in SIGNS.items()}
    same = np.array([[0.0] * 5] * 4 + [[1.0] * 5] * 2)
    idx = family_indices(np.random.default_rng(0), 6, 1000)
    eps = dict.fromkeys(SIGNS, 0.0)
    return A.agreement(deltas, same, eps, np.arange(6), idx)


def test_headline_pairs_and_chance() -> None:
    r = _run()
    assert r["population_n"] == 3  # cases 1, 2, 3
    rr = r["headline"]["rougeL_f1|radgraph_partial"]
    # both moved in cases 1-3; agree in 1 and 3; p_rouge = 1, p_rg = 2/3 -> chance = 2/3
    assert (rr["n"], rr["agree"]) == (3, 2)
    assert rr["agreement"] == pytest.approx(2 / 3) and rr["chance_agreement"] == pytest.approx(
        2 / 3
    )
    rg = r["headline"]["rougeL_f1|green_sig_count"]
    assert (rg["n"], rg["agree"], rg["opposite_n"]) == (2, 1, 1)  # cases 1 and 3
    assert rr["agreement_ci95"][0] <= rr["agreement"] <= rr["agreement_ci95"][1]


def test_single_number_split_and_chance() -> None:
    s = _run()["single_number"]
    assert (s["n_population"], s["no_opposite"]) == (3, 1)  # only case 1
    assert s["n_changed"] == 4 and s["share_of_changed"] == pytest.approx(1 / 4)
    assert s["split"]["2_metric"] == {"n": 1, "no_opposite": 0}
    assert s["split"]["3_metric"] == {"n": 2, "no_opposite": 1}
    # p_m among population cases where m moved: ROUGE-L 1, RadGraph 2/3, GREEN 1/2.
    # case 1: 1 * 2/3 * 1/2 = 1/3; case 2: 1 * 2/3 = 2/3; case 3: 1/3 -> mean 4/9
    assert s["chance"] == pytest.approx(4 / 9)


def test_supporting_rows() -> None:
    r = _run()
    assert r["one_moves_other_does_not"]["rougeL_f1|radgraph_partial"] == {
        "rougeL_f1_only": 1,  # case 4
        "radgraph_partial_only": 0,
    }
    assert r["per_seed"]["rougeL_f1|radgraph_partial"]["mean_agreement"] == pytest.approx(2 / 3)
    k = r["kappa_tables_changed_cases"]["rougeL_f1|radgraph_partial"]
    assert k["n"] == 4 and k["table"][0][0] == 2  # helped/helped in cases 1 and 3
    assert r["counts"]["missing"]["rougeL_f1"] == 0
    assert set(r["sensitivities"]) == {"k4", "no_opposite", "eps_x0", "eps_x1", "eps_x2"}
    assert r["status"].startswith("main descriptive analysis; no hypothesis test")
