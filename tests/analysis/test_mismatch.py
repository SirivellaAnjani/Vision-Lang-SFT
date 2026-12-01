"""Real vs mismatched families (D-134, D-245), on synthetic donor passes."""

from __future__ import annotations

import numpy as np
import pytest

from vlsft.analysis import gate as Gt
from vlsft.analysis import mismatch as Mm
from vlsft.analysis.synthetic import make_cases, make_table
from vlsft.analysis.table import DONOR_OPP, DONOR_SAME, IMAGE
from vlsft.stats.errors import StatsError

SEEDS = [1000, 2000, 3000, 4000, 5000]


def _table(n_half=60, shift_abn=0.0, identical_normals=0, seed=0):
    """n_half normal recipients (uids 1..n_half) with abnormal donors and n_half abnormal ones with
    normal donors (cap 1); ROUGE-L own-image vs donor differs by small noise (+ shift_abn for the
    abnormal recipients). The first ``identical_normals`` normal recipients give the same text."""
    rng = np.random.default_rng(seed)
    n = 2 * n_half
    normal = [True] * n_half + [False] * n_half
    cases = make_cases(list(range(n)), label_normal=normal)
    base = rng.uniform(0.3, 0.6, (n, 1)) + np.zeros((n, 5))
    noise = rng.normal(0, 0.001, (n, 5))
    sh = np.where(np.array(normal)[:, None], 0.0, shift_abn)
    out_img = np.array([[f"case {i} seed {s}" for s in SEEDS] for i in range(n)], dtype=object)
    out_don = out_img.copy()
    for i in range(n):
        if not (normal[i] and i < identical_normals):
            out_don[i] = [f"donor text {i} {s}" for s in SEEDS]
    donor_of = [str(n_half + 1 + i) if normal[i] else str(i - n_half + 1) for i in range(n)]
    donors = np.array([[d] * 5 for d in donor_of], dtype=object)
    same_donor = np.array(
        [
            [str((i + 1) % n_half + 1 if normal[i] else n_half + 1 + (i - n_half + 1) % n_half)] * 5
            for i in range(n)
        ],
        dtype=object,
    )
    return make_table(
        cases,
        SEEDS,
        {
            IMAGE: {"rougeL_f1": base + sh + noise},
            DONOR_OPP: {"rougeL_f1": base},
            DONOR_SAME: {"rougeL_f1": base},
        },
        outputs={IMAGE: out_img, DONOR_OPP: out_don, DONOR_SAME: out_img},
        gen_fields={
            DONOR_OPP: {"donor_case_id": donors},
            DONOR_SAME: {"donor_case_id": same_donor},
        },
    )


def _run(t, gate_pass=True, fail_above=None):
    def gate_fn(_m, level, case_mask, direction):
        return {
            "passed": gate_pass and (fail_above is None or level <= fail_above),
            "level": level,
            "n": int(case_mask.sum()),
            "direction": direction is not None,
            "dose_shortfall": False,
            "fail_wording": None,
        }

    return Mm.mismatched(
        t,
        ["rougeL_f1"],
        margins={"rougeL_f1": 0.01},
        epsilon={"rougeL_f1": 0.0},
        alpha=0.05,
        n_boot=1000,
        n_perm=2000,
        rng_boot=np.random.default_rng(1),
        rng_donor=np.random.default_rng(2),
        rng_perm=np.random.default_rng(3),
        gate_fn=gate_fn,
        perm_batch=1000,
        family_size=None,
    )


def test_equivalent_needs_pooled_and_both_directions() -> None:
    r = _run(_table())
    x = r["metrics"]["rougeL_f1"]
    assert x["these_models"]["tost"]["verdict"] == "equivalent"
    assert set(x["per_direction"]) == {"normal<-abnormal", "abnormal<-normal"}
    assert x["wording"]["text"].startswith(
        "with another patient's opposite-label X-ray, mean ROUGE-L F1 changes by < δ = 0.01"
    )
    assert "a lexical statement only" in x["wording"]["text"]
    assert x["margins"]["strict"]["label"] == "analogy"
    # the gate ran pooled and per direction on the TOST's case sets
    g = x["these_models"]["gates"]
    assert g["pooled"]["n"] == 120 and g["normal<-abnormal"]["n"] == 60
    assert g["normal<-abnormal"]["direction"] and not g["pooled"]["direction"]
    r2 = _run(_table(), gate_pass=False)
    assert r2["metrics"]["rougeL_f1"]["wording"]["text"].startswith(
        "undetermined: insensitive at δ = 0.01"
    )


def test_procedure_claim_needs_its_own_step_gate() -> None:
    r = _run(_table(), fail_above=0.89)  # the gate fails at every step level here
    x = r["metrics"]["rougeL_f1"]
    assert x["procedure"]["gates"]["pooled"]["level"] == x["procedure"]["tost"]["level"]
    assert x["d268_95_column"]["procedure"]["cell"] != "within ±δ at 95%"
    assert x["wording"]["row"] == "gate_fail"


def test_one_direction_failing_blocks_the_pass() -> None:
    r = _run(_table(shift_abn=0.05))
    t = r["metrics"]["rougeL_f1"]["these_models"]["tost"]
    assert t["verdict"] == "not_shown_equivalent"
    assert any(k.startswith("abnormal<-normal") for k in t["failed"])
    w = r["metrics"]["rougeL_f1"]["wording"]
    # the pooled Delta moved (abnormal recipients by 0.05): a difference row, in D-134's words
    assert w["row"] in ("sig_both", "sig_models")
    assert "the donor X-ray changes the scores" in w["text"]


def test_invariance_shares_and_sentence() -> None:
    r = _run(_table(identical_normals=30))
    inv = r["invariance"]["opposite_label"]
    assert inv["normal<-abnormal"]["share"] == pytest.approx(0.5)  # 30 of 60, all five seeds
    assert inv["abnormal<-normal"]["share"] == 0.0
    assert inv["normal<-abnormal"]["sentence"].startswith(
        "with another patient's opposite-label X-ray, the output text was unchanged in 50.0% ("
    )
    assert r["invariance"]["same_label"]["normal<-normal"]["share"] == 1.0
    canc = r["cancellation"]["rougeL_f1"]["normal<-abnormal"]
    assert canc["n_cases"] == 60 and canc["identical_all_seeds"] == 30


def test_donor_clusters_refuse_two_donors_and_restrict_dose() -> None:
    t = _table(n_half=4)
    d = t.gen_field("donor_case_id", DONOR_OPP)
    d[0, 1] = "999"
    rows = t.gen_rows(DONOR_OPP)
    rows[0, 1]["donor_case_id"] = "999"
    with pytest.raises(StatsError, match="donors"):
        Mm.donor_clusters(t, DONOR_OPP)
    pert = Gt.Perturbed(
        np.zeros((8, 5)), np.ones((8, 5), bool), np.full((8, 5), "fp1", dtype=object), 1, 8
    )
    sub = Gt.restrict(pert, np.array([True] * 4 + [False] * 4), rate=0.10)
    assert (sub.N, sub.n_inj, int(sub.edited.sum())) == (4, 1, 20)  # ceil(0.4) = 1
