"""Type (i) and type (ii) drivers and the §7.2a wording, on synthetic tables."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from vlsft.analysis import verdicts as V
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import BT, IMAGE, NO_IMAGE
from vlsft.analysis.typei import family_indices, two_level_interval, type_i
from vlsft.analysis.typeii import exact_252, paired_t, type_ii
from vlsft.stats.errors import StatsError

SEEDS = [1000, 2000, 3000, 4000, 5000]
MARGINS = {"rougeL_f1": 0.01, "radgraph_partial": 0.01, "green_sig_count": 0.05}
STRICT = {"rougeL_f1": 0.0025, "radgraph_partial": 0.0025, "green_sig_count": 0.02}
GRIDS = {
    "rougeL_f1": [0.0025, 0.005, 0.01, 0.02],
    "radgraph_partial": [0.0025, 0.005, 0.01, 0.02],
    "green_sig_count": [0.02, 0.05, 0.10],
}
KW = {
    "family_size": None,  # partial families in unit tests; the job always passes 3
    "margins": MARGINS,
    "strict": STRICT,
    "grids": GRIDS,
    "alpha": 0.05,
    "n_boot": 1000,
    "n_perm": 2000,
    "perm_batch": 1000,
}


def _rngs():
    return (np.random.default_rng(1), np.random.default_rng(2), np.random.default_rng(3))


def _table(n=200, shift=(0.0, 0.0, 0.0), noise=0.002, seed=0, gshift=0.0):
    rng = np.random.default_rng(seed)
    cases = make_cases(list(range(n)))
    base = rng.uniform(0.2, 0.6, (n, 1)) + np.zeros((n, 5))
    cells = {
        NO_IMAGE: {
            "rougeL_f1": base,
            "radgraph_partial": base,
            "green_sig_count": np.ones((n, 5)) * 2.0,
        },
        IMAGE: {
            "rougeL_f1": base + shift[0] + rng.normal(0, noise, (n, 5)),
            "radgraph_partial": base + shift[1] + rng.normal(0, noise, (n, 5)),
            # fewer errors with the image = helped; integer counts
            "green_sig_count": np.ones((n, 5)) * 2.0
            - gshift
            + rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0], (n, 5)) * (noise > 0),
        },
    }
    return make_table(cases, SEEDS, cells)


def _gate(passed: bool):
    return lambda _m, level: {"passed": passed, "lower": 0.02 if passed else 0.0, "level": level}


def test_clear_image_effect_is_significant_at_both_levels() -> None:
    t = _table(shift=(0.05, 0.05, 0.0), gshift=1.0)
    b, p, tl = _rngs()
    r = type_i(
        t,
        ["rougeL_f1", "radgraph_partial", "green_sig_count"],
        rng_boot=b,
        rng_perm=p,
        rng_two_level=tl,
        gate_fn=_gate(True),
        **KW,
    )
    for m in ("rougeL_f1", "radgraph_partial", "green_sig_count"):
        x = r["metrics"][m]
        assert x["these_models"]["significant"] and x["procedure"]["significant"], m
        assert x["mean_delta"] > 0  # GREEN: 1 error fewer with the image -> +1 (helped)
        assert x["wording"]["row"] == "sig_both"
        assert len(x["per_seed_mean_delta"]) == 5
    assert r["metrics"]["green_sig_count"]["mean_delta"] == pytest.approx(1.0, abs=0.1)


def test_null_within_margin_is_equivalent_and_gate_rewords() -> None:
    t = _table(shift=(0.0, 0.0, 0.0), noise=0.002)
    b, p, tl = _rngs()
    ms = ["rougeL_f1", "radgraph_partial"]
    kw = KW | {"margins": {m: MARGINS[m] for m in ms}}
    r = type_i(t, ms, rng_boot=b, rng_perm=p, rng_two_level=tl, gate_fn=_gate(True), **kw)
    x = r["metrics"]["rougeL_f1"]
    assert x["these_models"]["tost_verdict"] == "equivalent"
    assert x["procedure"]["tost_verdict"] == "equivalent"
    assert x["wording"]["row"] == "equiv_both"
    assert "a lexical statement only" in x["wording"]["text"]  # D-147 for ROUGE-L
    assert x["margins"]["delta_star"] < 0.01
    b, p, tl = _rngs()
    r2 = type_i(t, ms, rng_boot=b, rng_perm=p, rng_two_level=tl, gate_fn=_gate(False), **kw)
    assert r2["metrics"]["rougeL_f1"]["wording"]["text"] == "undetermined: insensitive at δ = 0.01"


def test_degenerate_metric_follows_d209() -> None:
    n = 50
    cases = make_cases(list(range(n)))
    same = np.full((n, 5), 0.3)
    t = make_table(cases, SEEDS, {IMAGE: {"rougeL_f1": same}, NO_IMAGE: {"rougeL_f1": same}})
    b, p, tl = _rngs()
    r = type_i(
        t,
        ["rougeL_f1"],
        rng_boot=b,
        rng_perm=p,
        rng_two_level=tl,
        **(KW | {"margins": {"rougeL_f1": 0.01}}),
    )
    x = r["metrics"]["rougeL_f1"]
    assert x["degenerate"] and x["these_models"]["tost_verdict"] == "degenerate_undetermined"
    assert x["procedure"]["tost_p"]["mom"] == 1.0  # D-209: p := 1 for Holm
    assert x["wording"]["row"] == "degenerate"


def test_shared_indices_and_two_level() -> None:
    rng = np.random.default_rng(5)
    a, b = family_indices(rng, 7, 1000), family_indices(rng, 7, 1000)
    assert np.array_equal(a, b)  # the generator is copied, never advanced
    d = np.full((6, 5), 0.25)
    r = two_level_interval(d, np.arange(6), np.random.default_rng(0), 1000, 0.95)
    assert (r["low"], r["high"]) == pytest.approx((0.25, 0.25))


def test_exact_252_and_paired_t_hand_values() -> None:
    assert exact_252([5, 6, 7, 8, 9], [0, 1, 2, 3, 4]) == pytest.approx(2 / 252)
    assert exact_252([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]) == 1.0
    pt = paired_t([1.0, 2.0, 3.0], 0.95)
    h = sps.t.ppf(0.975, 2) * 1.0 / np.sqrt(3)
    assert (pt["low"], pt["high"]) == pytest.approx((2 - h, 2 + h))


def test_type_ii_uses_252_split_decider_and_orients_green() -> None:
    n = 60
    rng = np.random.default_rng(3)
    cases = make_cases(list(range(n)))
    base = rng.uniform(0.2, 0.6, (n, 1)) + np.zeros((n, 5))
    seed_fx = np.array([0.0, 0.001, -0.001, 0.002, -0.002])
    t = make_table(
        cases,
        SEEDS,
        {
            IMAGE: {"rougeL_f1": base + 0.05 + seed_fx, "green_sig_count": np.full((n, 5), 1.0)},
            BT: {"rougeL_f1": base + seed_fx, "green_sig_count": np.full((n, 5), 2.0)},
        },
    )
    b, p, _ = _rngs()
    ms = ["rougeL_f1", "green_sig_count"]
    r = type_ii(t, ms, rng_boot=b, rng_perm=p, **(KW | {"margins": {m: MARGINS[m] for m in ms}}))
    x = r["metrics"]["rougeL_f1"]
    assert x["type_ii"]["p_252"] == pytest.approx(2 / 252)  # complete separation of model means
    assert x["these_models"]["p"] == pytest.approx(2 / 252)
    assert x["these_models"]["significant"]
    g = r["metrics"]["green_sig_count"]
    assert g["mean_delta"] == pytest.approx(1.0)  # Bt - A1 errors: the image model is better
    assert r["wording"].startswith("best text-only vs best image+text")


@pytest.mark.parametrize(
    ("kw", "row"),
    [
        (
            {"sig_models": True, "sig_procedure": True, "tost_models": "not_shown_equivalent"},
            "sig_both",
        ),
        (
            {"sig_models": True, "sig_procedure": False, "tost_models": "not_shown_equivalent"},
            "sig_models",
        ),
        ({"sig_models": True, "sig_procedure": True, "tost_models": "equivalent"}, "sig_within"),
        (
            {
                "sig_models": False,
                "sig_procedure": False,
                "tost_models": "equivalent",
                "within_procedure": False,
            },
            "equiv_models",
        ),
        (
            {
                "sig_models": False,
                "sig_procedure": False,
                "tost_models": "undetermined_method_disagreement",
            },
            "intervals_disagree",
        ),
        (
            {"sig_models": False, "sig_procedure": False, "tost_models": "not_shown_equivalent"},
            "neither",
        ),
    ],
)
def test_wording_rows(kw, row) -> None:
    base = {
        "delta": 0.01,
        "within_procedure": True,
        "gate_models": {"passed": True},
        "gate_procedure": {"passed": True},
    }
    assert V.wording("radgraph_partial", **(base | kw))["row"] == row


def test_wording_override_only_replaces_a_pass() -> None:
    w = V.wording(
        "radgraph_partial",
        delta=0.01,
        sig_models=False,
        sig_procedure=False,
        tost_models="equivalent",
        within_procedure=True,
        gate_models={"passed": True},
        gate_procedure={"passed": True},
        override="undetermined: not robust to zero-entity references",
    )
    assert w["text"] == "undetermined: not robust to zero-entity references"
    w2 = V.wording(
        "radgraph_partial",
        delta=0.01,
        sig_models=False,
        sig_procedure=False,
        tost_models="not_shown_equivalent",
        within_procedure=False,
        gate_models=None,
        gate_procedure=None,
        override="x",
    )
    assert w2["row"] == "neither"


def test_d268_cells() -> None:
    p_ok = {"case_studentized": 0.01, "case_percentile": 0.02}
    assert V.d268_cell(p_ok, claimed=True, level=0.90)["cell"] == "within ±δ at 95%"
    p_step3 = {"case_studentized": 0.01, "case_percentile": 0.04}
    c = V.d268_cell(p_step3, claimed=True, level=0.90)
    assert c["cell"] == ("within ±δ at the planned 90% level, not at 95% (not: case_percentile)")
    assert V.d268_cell(p_ok, claimed=False, level=0.95)["cell"] == (
        "within ±δ at 95% (description, not a claim)"
    )
    assert V.d268_cell(p_step3 | {"mom": 0.3}, claimed=False, level=0.9)["cell"] == (
        "not within ±δ at 95% (not: case_percentile, mom)"
    )
    assert V.d268_cell(p_ok, claimed=True, level=0.9, degenerate=True)["cell"] == "— (degenerate)"


def test_family_size_is_three_and_degenerate_nonzero_spills_nothing() -> None:
    n = 60
    cases = make_cases(list(range(n)))
    rng = np.random.default_rng(9)
    base = rng.uniform(0.2, 0.6, (n, 1)) + np.zeros((n, 5))
    t = make_table(
        cases,
        SEEDS,
        {
            IMAGE: {
                "rougeL_f1": base + 0.02,  # Delta = 0.02 in every case and seed: degenerate
                "radgraph_partial": base + 0.004 + rng.normal(0, 0.01, (n, 5)),
                "green_sig_count": np.full((n, 5), 1.0),
            },
            NO_IMAGE: {
                "rougeL_f1": base,
                "radgraph_partial": base,
                "green_sig_count": np.full((n, 5), 1.0) + rng.choice([-1.0, 0.0, 1.0], (n, 5)),
            },
        },
        outputs={IMAGE: "same text", NO_IMAGE: "same text"},
    )
    b, p, tl = _rngs()
    kw = KW | {"family_size": 3}
    with pytest.raises(StatsError, match="Holm family has 3"):
        type_i(t, ["rougeL_f1", "radgraph_partial"], rng_boot=b, rng_perm=p, rng_two_level=tl, **kw)
    r = type_i(
        t,
        ["rougeL_f1", "radgraph_partial", "green_sig_count"],
        rng_boot=b,
        rng_perm=p,
        rng_two_level=tl,
        **kw,
    )
    x = r["metrics"]["rougeL_f1"]
    assert x["degenerate"]
    assert x["procedure"]["p_order"] == 1.0 and not x["procedure"]["significant"]  # D-209
    assert x["degenerate_note"].startswith(
        "Δ = 0.02 on rougeL_f1 in all 60 complete cases (60 groups)"
    )
    assert "100.0% string-identical output pairs" in x["degenerate_note"]
    assert x["d268_95_column"]["these_models"]["cell"] == "— (degenerate)"


def test_condition_fn_removes_a_pass_but_never_a_difference() -> None:
    t = _table(shift=(0.0, 0.0, 0.0), noise=0.002)
    ms = ["rougeL_f1", "radgraph_partial"]
    kw = KW | {"margins": {m: MARGINS[m] for m in ms}}

    def cond(m, _family, _level):
        if m != "radgraph_partial":
            return None
        return {
            "holds": False,
            "override": "undetermined: not robust to zero-entity references",
            "tost": {"p": {"studentized": 0.5, "percentile": 0.5}},
        }

    b, p, tl = _rngs()
    r = type_i(
        t,
        ms,
        rng_boot=b,
        rng_perm=p,
        rng_two_level=tl,
        gate_fn=_gate(True),
        condition_fn=cond,
        **kw,
    )
    x = r["metrics"]["radgraph_partial"]
    assert x["wording"]["text"] == "undetermined: not robust to zero-entity references"
    assert not x["d268_95_column"]["these_models"]["within_95"]  # entity view named as failing
    assert r["metrics"]["rougeL_f1"]["wording"]["row"] == "equiv_both"
    # a significant difference keeps its significance row (D-242: superiority unchanged)
    w = V.wording(
        "radgraph_partial",
        delta=0.01,
        sig_models=True,
        sig_procedure=False,
        tost_models="equivalent",
        within_procedure=True,
        gate_models={"passed": True},
        gate_procedure={"passed": True},
        override="undetermined: not robust",
    )
    assert w["row"] == "sig_models" and "margin statement removed" in w["notes"][0]
