"""M2 group sign-flip permutation and Holm (spec §2.3, §2.4)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.stats as st

from vlsft.stats.errors import StatsError
from vlsft.stats.multiplicity import holm, holm_tost
from vlsft.stats.permutation import group_sign_flip


def test_singletons_match_scipy_one_sample_sign_flip():
    """I-P2, I-P3: equals SciPy's own call on the same data and seed."""
    d = np.random.default_rng(0).normal(0.004, 0.05, 200)
    ours = group_sign_flip(d, 200, 20000, np.random.default_rng(9), batch=10000)
    ref = st.permutation_test(
        (d,),
        lambda x, axis: x.sum(axis=axis) / 200,
        permutation_type="samples",
        n_resamples=20000,
        alternative="two-sided",
        vectorized=True,
        rng=np.random.default_rng(9),
        batch=10000,
    )
    assert ours.p == pytest.approx(ref.pvalue)
    assert not ours.exact
    assert ours.mc_se == pytest.approx(np.sqrt(ours.p * (2 - ours.p) / 20000))


def test_exact_enumeration_small_g_by_hand():
    """I-P2: G = 5 -> all 32 flips; p counted by hand (two-sided = 2 * min, '>=' counting)."""
    s = np.array([0.5, 0.2, 0.1, 0.4, -0.1])
    obs = s.sum()
    null = [np.dot(f, s) for f in itertools.product([1, -1], repeat=5)]
    p_less = np.mean([v <= obs + 1e-12 for v in null])
    p_greater = np.mean([v >= obs - 1e-12 for v in null])
    res = group_sign_flip(s, 7, 10000, np.random.default_rng(0), batch=10000)
    assert res.exact
    assert res.p == pytest.approx(min(1.0, 2 * min(p_less, p_greater)))
    assert res.mc_se == 0.0


def test_all_zero_group_sums_give_p_one():
    """Spec G6 note: with '>=' counting, an all-zero delta gives p = 1, never 'significant'."""
    res = group_sign_flip(np.zeros(40), 80, 10000, np.random.default_rng(0), batch=10000)
    assert res.p == 1.0


def test_group_flip_is_a_flip_of_group_sums():
    """I-P1: flipping groups == the one-sample flip of the group sums (cases move together)."""
    case_delta = np.array([0.1, 0.1, 0.1, -0.2, 0.05])
    groups = np.array([0, 0, 0, 1, 2])
    gs = np.bincount(groups, weights=case_delta)
    a = group_sign_flip(gs, 5, 10000, np.random.default_rng(1), batch=10000)
    assert a.exact  # 2^3 = 8 flips
    obs = case_delta.sum()
    null = [np.dot(f, gs) for f in itertools.product([1, -1], repeat=3)]
    p = 2 * min(
        np.mean([v <= obs + 1e-12 for v in null]), np.mean([v >= obs - 1e-12 for v in null])
    )
    assert a.p == pytest.approx(min(1.0, p))


def test_caller_generator_is_not_advanced():
    """I-P4: shared flips across metrics: the function works on a copy of the generator."""
    rng = np.random.default_rng(4)
    before = rng.bit_generator.state
    group_sign_flip(np.random.default_rng(0).normal(size=40), 40, 10000, rng, batch=10000)
    assert rng.bit_generator.state == before


def test_permutation_batch_invariance_and_divisibility():
    """I-P6: G = 40 (no exact enumeration): same p at every batch size; B % batch must be 0."""
    gs = np.random.default_rng(2).normal(0.01, 0.1, 40)
    ps = {
        b: group_sign_flip(gs, 40, 20000, np.random.default_rng(5), batch=b).p
        for b in (1000, 10000, 20000)
    }
    assert len(set(ps.values())) == 1
    with pytest.raises(StatsError):
        group_sign_flip(gs, 40, 15000, np.random.default_rng(5), batch=10000)


def test_holm_example_and_adjusted():
    """I-H1, I-H2."""
    r = holm([0.01, 0.04, 0.03], 0.05, method="holm")
    assert r.rejected == [True, False, False]
    assert r.adjusted == pytest.approx([0.03, 0.06, 0.06])


@pytest.mark.parametrize("seed", range(20))
def test_holm_properties(seed):
    """I-H2, I-H3: adjusted >= raw, <= 1, monotone along the sorted order."""
    p = np.random.default_rng(seed).uniform(0, 0.2, 5)
    r = holm(list(p), 0.05, method="holm")
    adj = np.array(r.adjusted)
    assert np.all(adj >= p - 1e-15)
    assert np.all(adj <= 1)
    assert np.all(np.diff(adj[np.argsort(p, kind="stable")]) >= -1e-15)


def test_holm_untrusted_not_rejected():
    """I-H7 (D-080 item 7): an untrusted test is never rejected; the family stays 3."""
    r = holm([0.001, 0.001, 0.2], 0.05, method="holm", trusted=[True, False, True])
    assert r.rejected == [True, False, False]
    assert r.family_size == 3


def test_method_is_required():
    """I-H6."""
    with pytest.raises(TypeError):
        holm([0.01], 0.05)  # type: ignore[call-arg]
    with pytest.raises(StatsError):
        holm([0.01], 0.05, method="hs")


def test_tost_levels_and_verdicts():
    """I-H4, I-H5: order by max p; levels 0.96667 / 0.95 / 0.90; disagreement stops Holm."""
    fam = [
        {
            "studentized": 0.001,
            "percentile": 0.002,
        },  # key 0.002 -> step 1 (alpha 0.0167): both pass
        {"studentized": 0.010, "percentile": 0.060},  # key 0.060 -> step 3 (alpha 0.05): one passes
        {"studentized": 0.004, "percentile": 0.020},  # key 0.020 -> step 2 (alpha 0.025): both pass
    ]
    v = holm_tost(fam, 0.05, method="holm")
    assert [x.step for x in v] == [1, 3, 2]
    assert v[0].level == pytest.approx(1 - 0.1 / 3)
    assert v[2].level == pytest.approx(0.95)
    assert v[1].level == pytest.approx(0.90)
    assert [x.verdict for x in v] == [
        "equivalent",
        "undetermined_method_disagreement",
        "equivalent",
    ]


def test_tost_disagreement_and_failure_stop_holm():
    """I-H5: a disagreement or a failure stops Holm; later metrics are not tested."""
    fam = [
        {"studentized": 0.001, "percentile": 0.002},  # step 1: equivalent
        {"studentized": 0.004, "percentile": 0.030},  # step 2 (0.025): disagreement -> stop
        {"studentized": 0.031, "percentile": 0.035},  # step 3: not tested
    ]
    v = holm_tost(fam, 0.05, method="holm")
    assert [x.verdict for x in v] == [
        "equivalent",
        "undetermined_method_disagreement",
        "not_tested_holm_stopped",
    ]
    fam[1] = {"studentized": 0.026, "percentile": 0.029}  # both fail at 0.025
    v = holm_tost(fam, 0.05, method="holm")
    assert v[1].verdict == "not_shown_equivalent"
    assert v[2].verdict == "not_tested_holm_stopped"


def test_tost_untrusted_not_rejected():
    """I-H7 in the TOST family."""
    fam = [{"studentized": 0.001, "percentile": 0.001}] * 3
    v = holm_tost(fam, 0.05, method="holm", trusted=[True, False, True])
    assert v[1].verdict == "untrusted_not_rejected"
    assert v[0].verdict == "equivalent"
