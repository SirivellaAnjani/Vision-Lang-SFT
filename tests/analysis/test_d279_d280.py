"""Tests for D-279 (G-32 GREEN 95th-percentile worst-case), D-280 (F16 mismatched D-242),
D-283 score-schema compatibility, and PR 2 review fixes (views adapter, gate pools)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vlsft import runs
from vlsft.analysis import copy_bounds as CB
from vlsft.analysis import gate as G
from vlsft.analysis import malformed as MF
from vlsft.analysis import mismatch as Mm
from vlsft.analysis import table as AT
from vlsft.analysis import typei as T1
from vlsft.analysis import typeii as T2
from vlsft.analysis import verdicts as VD
from vlsft.analysis import views as VW
from vlsft.analysis import worst_case as WC
from vlsft.analysis.table import BT, DONOR_OPP, IMAGE, NO_IMAGE, Cases, Table
from vlsft.stats import mom
from vlsft.stats.errors import StatsError

SEEDS = (1000, 2000, 3000, 4000, 5000)
METRICS = ("rougeL_f1", "radgraph_partial", "green_sig_count")
MARGINS = {"rougeL_f1": 0.02, "radgraph_partial": 0.02, "green_sig_count": 0.25}
STRICT = {"rougeL_f1": 0.0025, "radgraph_partial": 0.0025, "green_sig_count": 0.05}
GRIDS = {
    "rougeL_f1": (0.005, 0.02),
    "radgraph_partial": (0.005, 0.02),
    "green_sig_count": (0.10, 0.25),
}


def _make_cases(n_per_label: int = 24) -> Cases:
    n = 2 * n_per_label
    rows = []
    for i in range(n):
        rows.append(
            {
                "uid": str(100 + i),
                "slice": "T20" if i < n // 2 else "T10",
                "group_id": str(1000 + i),
                "label_normal": "true" if i < n_per_label else "false",
                "mesh_stratum": "common",
                "dup_stratum": "singleton",
                "big_group": "false",
            }
        )
    return Cases.from_split_rows(rows)


def _donor_map(cases: Cases, clusters_per_dir: int = 12) -> list[str]:
    out = []
    norm_seen = 0
    abn_seen = 0
    for is_norm in cases.label_normal:
        if is_norm:
            out.append(f"d_abn_{norm_seen % clusters_per_dir}")
            norm_seen += 1
        else:
            out.append(f"d_norm_{abn_seen % clusters_per_dir}")
            abn_seen += 1
    return out


def _score_matrix_to_rows(
    cases: Cases,
    cells: dict[tuple[str, str, str | None], dict[str, np.ndarray]],
    *,
    zero_entity_flags: np.ndarray | None = None,
    include_d283_fields: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    score_rows: list[dict[str, Any]] = []
    gen_rows: list[dict[str, Any]] = []
    donors = _donor_map(cases)
    for (arm, cond, dpass), mats in cells.items():
        for j, seed in enumerate(SEEDS):
            run_id = f"run-{arm}-{cond}-{dpass or 'none'}-{seed}"
            for i, cid in enumerate(cases.ids):
                gr: dict[str, Any] = {
                    "case_id": cid,
                    "seed": seed,
                    "arm": arm,
                    "input_condition": cond,
                    "donor_pass": dpass,
                    "run_id": run_id,
                    "output": f"text {arm} {cond} {cid} s{seed}",
                    "finish_reason": "stop",
                    "truncated": False,
                }
                if cond == "donor":
                    gr["donor_case_id"] = donors[i]
                gen_rows.append(gr)
                sr: dict[str, Any] = {
                    "case_id": cid,
                    "seed": seed,
                    "arm": arm,
                    "input_condition": cond,
                    "donor_pass": dpass,
                    "form": "stripped",
                    "run_id": run_id,
                }
                for m, mat in mats.items():
                    val = float(mat[i, j])
                    sr[m] = None if math.isnan(val) else val
                if zero_entity_flags is not None and (arm, cond, dpass) == IMAGE:
                    flag = zero_entity_flags[i]
                    sr["rg_ref_zero_entities"] = None if flag is None else bool(flag)
                if include_d283_fields:
                    gr["hit_cap"] = False
                    gr["output"] = "No acute cardiopulmonary abnormality."
                    sr["score_schema_version"] = 1
                    sr["too_short"] = bool(i == 0 and j == 0)
                    sr["ratescore"] = None if (i == 0 and j == 0) else 0.75
                    sr["output_empty"] = False
                score_rows.append(sr)
    return score_rows, gen_rows


def _always_pass_gate(metric: str, level: float, *_args: Any) -> dict[str, Any]:
    return {
        "metric": metric,
        "level": level,
        "passed": True,
        "pass_wording": (
            "positive control: 10.0 injected errors per 100 cases, 20% of them "
            "generic normal-statement flips"
        ),
        "fail_wording": None,
        "dose_shortfall": False,
    }


def _rngs(seed: int = 42) -> tuple[np.random.Generator, ...]:
    ss = np.random.SeedSequence(seed).spawn(4)
    return tuple(np.random.default_rng(s) for s in ss)


def test_impute_worst_case_column_per_seed_percentile():
    col0 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan, np.nan], dtype=float)
    col1 = np.arange(12, dtype=float)
    mat = np.column_stack([col0, col1])

    out = WC.impute_worst_case_column(mat, quantile=0.95)
    expected_fill = float(np.percentile(np.arange(10, dtype=float), 95))
    assert np.isfinite(out).all()
    assert out[10, 0] == pytest.approx(expected_fill)
    assert out[11, 0] == pytest.approx(expected_fill)
    np.testing.assert_allclose(out[:, 1], col1)
    assert np.isnan(mat[10, 0])


def test_impute_worst_case_column_errors():
    with pytest.raises(StatsError, match="quantile"):
        WC.impute_worst_case_column(np.ones((4, 2)), quantile=0.0)
    bad = np.ones((4, 2))
    bad[:, 1] = np.nan
    with pytest.raises(StatsError, match="no finite score"):
        WC.impute_worst_case_column(bad)


def test_d279_inert_when_no_green_missing():
    cases = _make_cases(12)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(1)
    z = rng.normal(0.0, 0.002, (n, s))
    img = {"rougeL_f1": 0.5 + z, "radgraph_partial": 0.5 + z, "green_sig_count": 1.0 + z}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * z,
        "radgraph_partial": 0.5 + 0 * z,
        "green_sig_count": 1.0 + 0 * z,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, NO_IMAGE: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, _ = _rngs(7)
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        gate_fn=_always_pass_gate,
        perm_batch=1000,
    )
    assert res["metrics"]["green_sig_count"]["worst_case"] is None
    assert res["metrics"]["green_sig_count"]["wording"]["row"] in ("equiv_both", "equiv_models")


@pytest.mark.parametrize("contrast", ["type_i", "type_ii", "mismatched"])
def test_d279_equivalence_voided_by_missing_green_outputs(contrast: str):
    cases = _make_cases(24)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(11)
    tiny = rng.normal(0.0, 0.001, (n, s))

    g_img = np.full((n, s), 1.0) + rng.normal(0.0, 0.01, (n, s))
    g_cmp = g_img + rng.normal(0.0, 0.01, (n, s))
    g_img[4:8, :] = 15.0
    g_cmp[4:8, :] = 15.0
    g_img[:4, 0] = np.nan

    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": g_img}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": g_cmp,
    }
    cell = NO_IMAGE if contrast == "type_i" else (BT if contrast == "type_ii" else DONOR_OPP)
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, cell: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, rd = _rngs(12)

    seen_gate_masks: list[int] = []

    def track_gate(metric: str, level: float, *extra: Any) -> dict[str, Any]:
        if metric == "green_sig_count" and extra:
            seen_gate_masks.append(int(np.sum(extra[0])))
        return _always_pass_gate(metric, level)

    if contrast == "type_i":
        res = T1.type_i(
            table,
            METRICS,
            margins=MARGINS,
            strict=STRICT,
            grids=GRIDS,
            alpha=0.05,
            n_boot=1000,
            n_perm=1000,
            rng_boot=rb,
            rng_perm=rp,
            rng_two_level=rt,
            gate_fn=_always_pass_gate,
            perm_batch=1000,
        )
    elif contrast == "type_ii":
        res = T2.type_ii(
            table,
            METRICS,
            margins=MARGINS,
            strict=STRICT,
            grids=GRIDS,
            alpha=0.05,
            n_boot=1000,
            n_perm=1000,
            rng_boot=rb,
            rng_perm=rp,
            gate_fn=_always_pass_gate,
            perm_batch=1000,
        )
    else:
        res = Mm.mismatched(
            table,
            METRICS,
            margins=MARGINS,
            epsilon=None,
            alpha=0.05,
            n_boot=1000,
            n_perm=1000,
            rng_boot=rb,
            rng_donor=rd,
            rng_perm=rp,
            gate_fn=track_gate,
            strict=STRICT,
            grids=GRIDS,
            perm_batch=1000,
        )
        assert 44 in seen_gate_masks
        assert 48 not in seen_gate_masks

    g_out = res["metrics"]["green_sig_count"]
    assert g_out["n_complete"] == 44
    assert g_out["wording"]["row"] == "overridden"
    assert g_out["wording"]["text"] == WC.MISSING_ROBUST_TEXT
    wc = g_out["worst_case"]
    assert wc is not None
    assert wc["n"] == 48
    assert wc["n_missing_outputs_image"] == 4
    assert wc["n_missing_outputs_comparator"] == 0
    assert wc["complete_case_verdict"]["row"] in ("equiv_both", "equiv_models")
    d268_m = g_out["d268_95_column"]["these_models"]
    assert not d268_m["within_95"]
    assert any(k.startswith("worst_case_") for k in d268_m["failing"])
    assert res["metrics"]["rougeL_f1"]["wording"]["row"] == "equiv_both"


def test_d279_superiority_voided_on_opposite_direction():
    cases = _make_cases(16)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(21)

    g_img = np.full((n, s), 1.0) + rng.normal(0.0, 0.05, (n, s))
    # Non-constant positive Delta (image helps by ~0.5 on complete cases), non-degenerate
    g_cmp = g_img + 0.5 + rng.normal(0.0, 0.04, (n, s))
    g_img[6:9, :] = 30.0
    g_cmp[6:9, :] = 30.5 + rng.normal(0.0, 0.04, (3, s))
    g_img[:6, 0] = np.nan

    weak = rng.normal(0.0, 0.02, (n, s))
    img = {"rougeL_f1": 0.5 + weak, "radgraph_partial": 0.5 + weak, "green_sig_count": g_img}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * weak,
        "radgraph_partial": 0.5 + 0 * weak,
        "green_sig_count": g_cmp,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, NO_IMAGE: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, _ = _rngs(22)
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=1000,
        n_perm=2000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        gate_fn=_always_pass_gate,
        perm_batch=1000,
    )
    g = res["metrics"]["green_sig_count"]
    assert g["worst_case"]["same_direction"] is False
    assert g["these_models"]["p_combined"] == 1.0
    assert g["these_models"]["significant"] is False
    assert g["wording"]["row"] == "overridden"
    assert g["wording"]["text"] == WC.MISSING_ROBUST_TEXT
    assert g["worst_case"]["complete_case_verdict"]["row"] in ("sig_both", "sig_models")


def test_d279_holm_max_shift_via_contrast_core():
    # Direct verification of green_missing_g32_g26_choice.md §4 (0.001 vs 0.03):
    # Without worst-case: GREEN is step 1 (p < 0.001), rougeL_f1 (~0.020) sits at step 2
    # (alpha=0.025) and PASSES. With worst-case GREEN ~0.04: GREEN shifts to step 3 (> 0.020),
    # moving rougeL_f1 to step 1 (alpha=0.0167) -> Holm stops at step 1!
    rng = np.random.default_rng(123)
    n, s = 40, 5
    groups = np.arange(n)

    base = np.linspace(-0.015, 0.015, n)[:, None]
    d_fast = np.broadcast_to(rng.normal(0.0, 0.001, (n, 1)), (n, s)).copy()
    spread_g = np.linspace(-0.01, 0.01, n)
    d_green_cc = np.repeat(spread_g[:, None], s, axis=1)
    # Shift GREEN so wc TOST p lands clearly above ~0.03 and above rougeL (~0.02):
    d_green_wc = d_green_cc + 0.249

    se_approx = float(np.std(base[:, 0], ddof=1) / np.sqrt(n))
    d_mid_col = base[:, 0] - np.mean(base[:, 0]) + (0.02 - 2.054 * se_approx)
    d_mid = np.repeat(d_mid_col[:, None], s, axis=1)

    deltas = {"rougeL_f1": d_mid, "radgraph_partial": d_fast, "green_sig_count": d_green_cc}
    moms_d = {m: mom.mom_type_i(d, groups) for m, d in deltas.items()}
    rb, rp, rt, _ = _rngs(55)

    res_no_wc = T1.contrast_core(
        deltas,
        groups,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=2000,
        n_perm=1000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        moms=moms_d,
        gate_fn=_always_pass_gate,
        perm_batch=1000,
    )
    rb2, rp2, rt2, _ = _rngs(55)
    res_with_wc = T1.contrast_core(
        deltas,
        groups,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=2000,
        n_perm=1000,
        rng_boot=rb2,
        rng_perm=rp2,
        rng_two_level=rt2,
        moms=moms_d,
        gate_fn=_always_pass_gate,
        perm_batch=1000,
        worst_case={
            "green_sig_count": {
                "delta": d_green_wc,
                "mom": mom.mom_type_i(d_green_wc, groups),
                "n_complete": n,
                "n_cases": n,
                "quantile": 0.95,
                "n_missing_outputs_image": 3,
                "n_missing_outputs_comparator": 0,
            }
        },
    )
    assert res_no_wc["metrics"]["green_sig_count"]["these_models"]["tost_verdict"] == "equivalent"
    assert res_with_wc["metrics"]["green_sig_count"]["wording"]["row"] == "overridden"
    assert res_with_wc["metrics"]["green_sig_count"]["wording"]["text"] == WC.MISSING_ROBUST_TEXT
    assert (
        res_with_wc["metrics"]["green_sig_count"]["these_models"]["tost_step"]
        > res_no_wc["metrics"]["green_sig_count"]["these_models"]["tost_step"]
    )


def test_d279_sig_within_keeps_superiority_when_only_margin_fails_wc():
    cases = _make_cases(16)
    n, s = cases.n, len(SEEDS)
    g_img = np.full((n, s), 1.0)
    g_cmp = np.full((n, s), 1.05)
    for i in range(n):
        g_cmp[i, :] += 0.001 * (i % 3)
    g_img[12:14, :] = 20.0
    g_cmp[12:14, :] = 20.05
    g_cmp[:12, 0] = np.nan

    rng = np.random.default_rng(31)
    tiny = rng.normal(0.0, 0.001, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": g_img}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": g_cmp,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, NO_IMAGE: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, _ = _rngs(32)
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=1000,
        n_perm=2000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        gate_fn=_always_pass_gate,
        perm_batch=1000,
    )
    g = res["metrics"]["green_sig_count"]
    assert g["worst_case"]["complete_case_verdict"]["row"] == "sig_within"
    assert g["worst_case"]["same_direction"] is True
    assert g["these_models"]["significant"] is True
    assert g["wording"]["row"] in ("sig_both", "sig_models")
    assert any(WC.MISSING_ROBUST_TEXT in note for note in g["wording"]["notes"])


def _build_d280_mismatched_table() -> Table:
    cases = _make_cases(24)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(70)
    tiny = rng.normal(0.0, 0.001, (n, s))
    rg_delta = rng.normal(0.0, 0.001, (n, s))
    zero_ent = np.zeros(n, dtype=bool)
    zero_ent[:18] = True
    for i in range(18, 24):
        rg_delta[i, :] = 0.032 + rng.normal(0.0, 0.0005, s)

    img = {
        "rougeL_f1": 0.5 + tiny,
        "radgraph_partial": 0.5 + rg_delta,
        "green_sig_count": 1.0 + tiny,
    }
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * rg_delta,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=zero_ent)
    return Table.build(cases, SEEDS, sr, gr)


def test_d280_pooled_passes_but_one_direction_fails_conditional_tost():
    table = _build_d280_mismatched_table()
    rb, rp, _, rd = _rngs(71)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=_always_pass_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["these_models"]["tost"]["verdict"] == "equivalent"
    assert rg["procedure"]["tost"]["verdict"] == "equivalent"
    cond_m = rg["condition"]["these_models"]
    assert cond_m["holds"] is False
    assert cond_m["failing_sets"] == ["normal<-abnormal"]
    assert cond_m["sets"]["pooled"]["passed"] is True
    assert cond_m["sets"]["abnormal<-normal"]["passed"] is True
    assert cond_m["sets"]["normal<-abnormal"]["passed"] is False
    assert rg["wording"]["row"] == "overridden"
    assert (
        rg["wording"]["text"]
        == "undetermined: not robust to zero-entity references (normal<-abnormal)"
    )
    d268 = rg["d268_95_column"]["these_models"]
    assert not d268["within_95"]
    assert any("entity_view_normal<-abnormal_" in k for k in d268["failing"])
    assert "entity_view_pooled_mom" in rg["d268_95_column"]["procedure"]["components"]
    assert res["metrics"]["rougeL_f1"]["these_models"]["tost"]["verdict"] == "equivalent"


def test_d280_all_three_sets_and_gates_pass_keeps_equivalence_and_reports_sets():
    cases = _make_cases(24)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(72)
    tiny = rng.normal(0.0, 0.001, (n, s))
    zero_ent = np.zeros(n, dtype=bool)
    zero_ent[:4] = True
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": 1.0 + tiny}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=zero_ent)
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(73)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=_always_pass_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["wording"]["row"] == "equiv_both"
    assert rg["condition"]["entity_mask"]["n_zero_entity"] == 4
    assert rg["condition"]["these_models"]["holds"] is True
    assert rg["condition"]["procedure"]["holds"] is True
    assert rg["d268_95_column"]["procedure"]["within_95"] is True


def test_d280_conditional_gate_fail_preserves_superiority_and_proc_only_failure():
    cases = _make_cases(24)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(74)
    tiny = rng.normal(0.0, 0.0005, (n, s))
    rg_delta = 0.006 + rng.normal(0.0, 0.0004, (n, s))
    zero_ent = np.zeros(n, dtype=bool)
    zero_ent[:6] = True
    zero_ent[24:29] = True
    img = {
        "rougeL_f1": 0.5 + tiny,
        "radgraph_partial": 0.5 + rg_delta,
        "green_sig_count": 1.0 + tiny,
    }
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=zero_ent)
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(75)

    def fail_abn_cond_gate(
        metric: str, level: float, case_mask: np.ndarray, dir_mask: np.ndarray | None
    ) -> dict[str, Any]:
        if (
            metric == "radgraph_partial"
            and dir_mask is not None
            and not bool(dir_mask[:24].any())
            and int(case_mask.sum()) < 24
        ):
            return {
                "passed": False,
                "dose_shortfall": False,
                "fail_wording": "undetermined: insensitive at δ",
            }
        return _always_pass_gate(metric, level)

    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=fail_abn_cond_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["these_models"]["significant"] is True
    assert rg["condition"]["these_models"]["failing_sets"] == ["abnormal<-normal"]
    assert rg["wording"]["row"] in ("sig_both", "sig_models")
    assert any(VW.ZERO_ENTITY_TEXT in note for note in rg["wording"]["notes"])

    # Procedure-only conditional MoM failure while models conditional holds:
    # Balance opposing per-seed offsets between zero-entity and >=1-entity subsets so full-set
    # MoM has zero seed variance while conditional MoM has large seed variance and fails <= alpha.
    tiny2 = rng.normal(0.0, 0.0005, (n, s))
    rg_seed_osc = tiny2.copy()
    zero_ent2 = np.zeros(n, dtype=bool)
    zero_ent2[:12] = True
    zero_ent2[24:36] = True
    osc = np.array([0.024, -0.024, 0.024, -0.024, 0.0])
    rg_seed_osc[zero_ent2, :] += -osc
    rg_seed_osc[~zero_ent2, :] += osc
    img2 = {
        "rougeL_f1": 0.5 + tiny2,
        "radgraph_partial": 0.5 + rg_seed_osc,
        "green_sig_count": 1.0 + tiny2,
    }
    sr2, gr2 = _score_matrix_to_rows(
        cases, {IMAGE: img2, DONOR_OPP: don}, zero_entity_flags=zero_ent2
    )
    table2 = Table.build(cases, SEEDS, sr2, gr2)
    rb2, rp2, _, rd2 = _rngs(76)
    res2 = Mm.mismatched(
        table2,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb2,
        rng_donor=rd2,
        rng_perm=rp2,
        gate_fn=_always_pass_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg2 = res2["metrics"]["radgraph_partial"]
    assert rg2["condition"]["these_models"]["holds"] is True
    assert rg2["condition"]["procedure"]["holds"] is False
    assert rg2["wording"]["row"] == "equiv_models"
    assert not rg2["d268_95_column"]["procedure"]["within_95"]
    assert "entity_view_pooled_mom" in rg2["d268_95_column"]["procedure"]["failing"]


def test_views_make_entity_condition_fn_end_to_end_and_gate_pools():
    cases = _make_cases(12)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(80)
    tiny = rng.normal(0.0, 0.001, (n, s))
    rg_d = rng.normal(0.0, 0.001, (n, s))
    zero_ent = np.zeros(n, dtype=bool)
    zero_ent[:16] = True
    # Symmetric +/-0.04 on >=1-entity subset so zero-mean full-set passes while conditional fails!
    rg_d[16:20, :] = 0.04
    rg_d[20:, :] = -0.04
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + rg_d, "green_sig_count": 1.0 + tiny}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * rg_d,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, NO_IMAGE: cmp_m}, zero_entity_flags=zero_ent)
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, _ = _rngs(81)
    idx = T1.family_indices(rb, table.cases.n_groups, 1000)
    deltas_2d = {
        m: (cmp_m[m] - img[m]) if m == "green_sig_count" else (img[m] - cmp_m[m]) for m in METRICS
    }
    cond_fn = VW.make_entity_condition_fn(
        table,
        deltas_2d,
        table.cases.group,
        idx,
        margins=MARGINS,
        gate_fn=lambda _mask, lvl: _always_pass_gate("radgraph_partial", lvl),
    )
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        gate_fn=_always_pass_gate,
        condition_fn=cond_fn,
        perm_batch=1000,
    )
    assert res["metrics"]["radgraph_partial"]["condition"]["models"]["holds"] is False
    assert res["metrics"]["radgraph_partial"]["wording"]["row"] == "overridden"
    assert res["metrics"]["radgraph_partial"]["wording"]["text"] == VW.ZERO_ENTITY_TEXT

    assign = {
        seed: [
            {
                "uid": cases.ids[0],
                "type": "fp1",
                "original": f"text A1 no_image {cases.ids[0]} s{seed}",
            }
        ]
        for seed in SEEDS
    }
    prows = [
        {
            "arm": "A1",
            "form": "stripped",
            "label": "d147-fp1",
            "case_id": cases.ids[0],
            "seed": seed,
            "rougeL_f1": 0.1,
        }
        for seed in SEEDS
    ]
    sums = {seed: {"pools": {"fp1": 10, "fn": 10, "lat": 8, "fp2": 12}} for seed in SEEDS}
    pert = G.perturbed_from_rows(
        table,
        prows,
        "rougeL_f1",
        rate=0.1,
        form="stripped",
        comparator=NO_IMAGE,
        assignments=assign,
        summaries=sums,
    )
    g_out = G.gate(
        "rougeL_f1",
        table.values("rougeL_f1", NO_IMAGE),
        pert,
        np.ones(cases.n, dtype=bool),
        table.cases.group,
        idx,
        delta=0.02,
        level=0.90,
    )
    assert g_out["pools_per_seed"][1000]["fp1"] == 10


def test_d283_score_schema_compatibility(tmp_path: Path):
    cases = _make_cases(6)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    split_lines = [
        "uid,slice,group_id,label_normal,mesh_stratum,dup_stratum,big_group",
        *[
            f"{cases.ids[i]},{cases.slices[i]},{cases.group_id[i]},"
            f"{str(bool(cases.label_normal[i])).lower()},common,singleton,false"
            for i in range(cases.n)
        ],
    ]
    (split_dir / "split.csv").write_text("\n".join(split_lines) + "\n", encoding="utf-8")

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(90)
    z = rng.normal(0.0, 0.001, (n, s))
    sr, gr = _score_matrix_to_rows(
        cases,
        {
            IMAGE: {"rougeL_f1": 0.5 + z, "radgraph_partial": 0.5 + z, "green_sig_count": 1.0 + z},
            NO_IMAGE: {
                "rougeL_f1": 0.5 + 0 * z,
                "radgraph_partial": 0.5 + 0 * z,
                "green_sig_count": 1.0 + 0 * z,
            },
        },
        zero_entity_flags=np.zeros(n, dtype=bool),
        include_d283_fields=True,
    )
    by_gen: dict[str, list[dict[str, Any]]] = {}
    for row in gr:
        by_gen.setdefault(row["run_id"], []).append(row)
    for gid, rows in by_gen.items():
        gf = runs_dir / gid
        gf.mkdir()
        (gf / "generations.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        runs.set_status(gf, runs.DONE)
    sf = runs_dir / "score-d283-test"
    sf.mkdir()
    (sf / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in sr) + "\n", encoding="utf-8")
    runs.set_status(sf, runs.DONE)

    loaded = AT.load(runs_dir, split_dir, ["score-d283-test"], SEEDS, primary_form="stripped")
    rg = loaded.values("rougeL_f1", IMAGE)
    assert np.isfinite(rg[0, 0])
    rs = loaded.values("ratescore", IMAGE)
    assert np.isnan(rs[0, 0])
    assert rs[1, 0] == pytest.approx(0.75)
    es = CB.empty_sets(
        loaded.outputs(IMAGE),
        np.ones((n, s), dtype=float),
        loaded.score_field("too_short", IMAGE),
        np.zeros((n, s), dtype=bool),
    )
    assert es["too_short"] == 1
    mf = MF.malformed(loaded, IMAGE)
    mc = MF.counts(mf, list(SEEDS))
    assert mc["1000"]["too_short"] == 1
    assert mc["1000"]["cap_hit"] == 0
    ret = MF.retention(loaded, "rougeL_f1", [IMAGE, NO_IMAGE])
    assert ret["A1/real/None"]["missing_values"] == 0


# ---------------------------------------------------------------------------
# Regression tests for Rule 15 review fixes (M-1, M-2, N-C2, N-M1, m-3..m-5)
# ---------------------------------------------------------------------------


def _real_masked_gate_for_table(
    table: Table, cases: Cases, cell: tuple[str, str, str | None], idx: np.ndarray
):
    arm = cell[0]
    cond = cell[1]
    dpass = cell[2]
    prefix = f"text {arm} {cond}"
    del dpass
    assign = {}
    prows = []
    for seed in SEEDS:
        assign[seed] = []
        for idx_i, uid in enumerate(cases.ids):
            if idx_i % 2 == 0:
                kind = ("fp1", "fn", "lat", "fp2")[(idx_i // 2) % 4]
                assign[seed].append(
                    {"uid": uid, "type": kind, "original": f"{prefix} {uid} s{seed}"}
                )
                prows.append(
                    {
                        "arm": arm,
                        "form": "stripped",
                        "label": f"d147-{kind}",
                        "case_id": uid,
                        "seed": seed,
                        "rougeL_f1": 0.1,
                        "radgraph_partial": 0.1,
                        "green_sig_count": 8.0,
                    }
                )
    sums = {seed: {"pools": {"fp1": 12, "fn": 12, "lat": 12, "fp2": 12}} for seed in SEEDS}
    originals = {m: table.values(m, cell) for m in METRICS}
    perturbed = {
        m: G.perturbed_from_rows(
            table,
            prows,
            m,
            rate=0.5,
            form="stripped",
            comparator=cell,
            assignments=assign,
            summaries=sums,
        )
        for m in METRICS
    }
    return G.make_masked_gate_fn(
        originals,
        perturbed,
        cases.group,
        idx,
        MARGINS,
        rate=0.5,
    )


@pytest.mark.parametrize("mode", ["normal_all_zero", "all_none", "all_pass"])
def test_m1_real_masked_gate_empty_and_populated_conditional_sets(mode: str):
    cases = _make_cases(12)  # 12 normal, 12 abnormal
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(101)
    tiny = rng.normal(0.0, 0.001, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": 1.0 + tiny}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    if mode == "normal_all_zero":
        zero_ent = np.array([True] * 12 + [False] * 12, dtype=object)
    elif mode == "all_none":
        zero_ent = np.full(n, None, dtype=object)
    else:
        zero_ent = np.array([i in (0, 12) for i in range(n)], dtype=object)

    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=zero_ent)
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(102)
    idx = T1.family_indices(rb, cases.n_groups, 1000)
    real_gate = _real_masked_gate_for_table(table, cases, DONOR_OPP, idx)

    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=real_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    cond_m = rg["condition"]["these_models"]
    if mode == "normal_all_zero":
        assert cond_m["holds"] is False
        assert cond_m["failing_sets"] == ["normal<-abnormal"]
        assert cond_m["sets"]["normal<-abnormal"]["n"] == 0
        assert cond_m["sets"]["normal<-abnormal"]["gate"]["passed"] is False
        assert rg["wording"]["row"] == "overridden"
    elif mode == "all_none":
        assert cond_m["holds"] is False
        assert cond_m["failing_sets"] == ["pooled", "normal<-abnormal", "abnormal<-normal"]
        assert rg["wording"]["row"] == "overridden"
    else:
        assert cond_m["holds"] is True
        assert rg["wording"]["row"] == "equiv_both"
        assert cond_m["sets"]["normal<-abnormal"]["gate"]["pools_per_seed"][1000]["fp1"] == 12


def test_m1_make_entity_condition_fn_absent_flags_no_crash_and_real_gate():
    cases = _make_cases(12)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(103)
    tiny = rng.normal(0.0, 0.001, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": 1.0 + tiny}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    # Absent rg_ref_zero_entities -> all unknown -> all-False mask must not crash cluster_sums/gate
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, NO_IMAGE: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, _ = _rngs(104)
    idx = T1.family_indices(rb, cases.n_groups, 1000)
    deltas_2d = {
        m: (cmp_m[m] - img[m]) if m == "green_sig_count" else (img[m] - cmp_m[m]) for m in METRICS
    }
    originals = {m: table.values(m, NO_IMAGE) for m in METRICS}
    assign = {
        seed: [
            {
                "uid": cases.ids[i],
                "type": ("fp1", "fn", "lat", "fp2")[i % 4],
                "original": f"text A1 no_image {cases.ids[i]} s{seed}",
            }
            for i in range(0, n, 2)
        ]
        for seed in SEEDS
    }
    prows = [
        {
            "arm": "A1",
            "form": "stripped",
            "label": f"d147-{('fp1', 'fn', 'lat', 'fp2')[i % 4]}",
            "case_id": cases.ids[i],
            "seed": seed,
            "rougeL_f1": 0.1,
            "radgraph_partial": 0.1,
            "green_sig_count": 8.0,
        }
        for seed in SEEDS
        for i in range(0, n, 2)
    ]
    pert = {
        m: G.perturbed_from_rows(
            table,
            prows,
            m,
            rate=0.5,
            form="stripped",
            comparator=NO_IMAGE,
            assignments=assign,
        )
        for m in METRICS
    }
    comp = {m: np.ones(n, dtype=bool) for m in METRICS}
    real_gate = G.make_gate_fn(originals, pert, comp, cases.group, idx, MARGINS)
    cond_gate = lambda mask, lv: G.gate(  # noqa: E731
        "radgraph_partial",
        originals["radgraph_partial"],
        pert["radgraph_partial"],
        mask,
        cases.group,
        idx,
        delta=MARGINS["radgraph_partial"],
        level=lv,
    )
    cond_fn = VW.make_entity_condition_fn(
        table, deltas_2d, cases.group, idx, margins=MARGINS, gate_fn=cond_gate
    )
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=GRIDS,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=rt,
        gate_fn=real_gate,
        condition_fn=cond_fn,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["condition"]["models"]["holds"] is False
    assert rg["wording"]["text"] == VW.ZERO_ENTITY_TEXT


@pytest.mark.parametrize("contrast", ["type_i", "mismatched"])
def test_m2_sig_within_voided_by_wc_superiority_reversal_unclaims_d268(contrast: str):
    cases = _make_cases(16)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(111)
    # Complete cases: cmp-img = +0.5 -> sig_within on δ = 10.0!
    # Missing image on cases 0..2 in seed 0 (comparator=1.0), while cases 3..5 have 120.0 in BOTH
    # arms -> p95 fill = 120.0 flips wc mean negative (same_dir=False, p_combined=1.0) while
    # worst-case mean stays within +/-10.0 so both CC and WC TOSTs pass!
    wide_margins = {**MARGINS, "green_sig_count": 10.0}
    wide_strict = {**STRICT, "green_sig_count": 1.0}
    wide_grids = {**GRIDS, "green_sig_count": (5.0, 10.0)}

    g_img = np.full((n, s), 1.0) + rng.normal(0.0, 0.02, (n, s))
    g_cmp = g_img + 0.5 + rng.normal(0.0, 0.02, (n, s))
    # Moderate high errors on 2 normal + 2 abnormal complete cases so p95=12.0, while 5 normal + 5
    # abnormal cases missing in image seed 0 -> each wc case shifts by -2.2, giving mean_wc < 0
    # with tiny SE so both CC & WC studentized/percentile TOSTs easily pass within ±10.0 at 95%!
    g_img[5:7, :] = 12.0
    g_cmp[5:7, :] = 12.5 + rng.normal(0.0, 0.02, (2, s))
    g_img[21:23, :] = 12.0
    g_cmp[21:23, :] = 12.5 + rng.normal(0.0, 0.02, (2, s))
    g_img[:5, 0] = np.nan
    g_img[16:21, 0] = np.nan

    tiny = rng.normal(0.0, 0.001, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": g_img}
    cmp_m = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": g_cmp,
    }
    cell = NO_IMAGE if contrast == "type_i" else DONOR_OPP
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, cell: cmp_m})
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, rt, rd = _rngs(112)
    if contrast == "type_i":
        res = T1.type_i(
            table,
            METRICS,
            margins=wide_margins,
            strict=wide_strict,
            grids=wide_grids,
            alpha=0.05,
            n_boot=1000,
            n_perm=2000,
            rng_boot=rb,
            rng_perm=rp,
            rng_two_level=rt,
            gate_fn=_always_pass_gate,
            perm_batch=1000,
        )
    else:
        res = Mm.mismatched(
            table,
            METRICS,
            margins=wide_margins,
            epsilon=None,
            alpha=0.05,
            n_boot=1000,
            n_perm=2000,
            rng_boot=rb,
            rng_donor=rd,
            rng_perm=rp,
            gate_fn=_always_pass_gate,
            strict=wide_strict,
            grids=wide_grids,
            perm_batch=1000,
        )
    g = res["metrics"]["green_sig_count"]
    assert g["worst_case"]["complete_case_verdict"]["row"] == "sig_within"
    assert g["worst_case"]["same_direction"] is False
    assert g["these_models"]["significant"] is False
    assert g["wording"]["row"] == "overridden"
    assert g["wording"]["text"] == WC.MISSING_ROBUST_TEXT
    # M-2: must NOT emit a claimed cell!
    assert (
        g["d268_95_column"]["these_models"]["cell"] == "within ±δ at 95% (description, not a claim)"
    )
    assert g["d268_95_column"]["procedure"]["cell"] == "within ±δ at 95% (description, not a claim)"


def test_nc2_differing_steps_in_mismatched():
    cases = _make_cases(24)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(130)
    # Give rougeL_f1 small pooled case variance (models step 1, 96.67%) vs large between-seed
    # variance (MoM TOST p larger than radgraph/green -> procedure step 3, 90.0%!), and
    # radgraph_partial at models step 3 (90%) and procedure step 1 (96.67%).
    rl_d = np.repeat(np.array([0.008, -0.008, 0.008, -0.008, 0.0])[None, :], n, axis=0)
    rl_d += rng.normal(0.0, 0.0002, (n, s))
    rg_d = rng.normal(0.0, 0.005, (n, s))
    g_d = rng.normal(0.0, 0.01, (n, s))
    # Nudge rg case mean on 1 donor cluster while keeping seed means tightly centered at 0.
    rg_d[:2, :] = 0.018
    img = {"rougeL_f1": 0.5 + rl_d, "radgraph_partial": 0.5 + rg_d, "green_sig_count": 1.0 + g_d}
    don = {
        "rougeL_f1": 0.5 + 0 * rl_d,
        "radgraph_partial": 0.5 + 0 * rg_d,
        "green_sig_count": 1.0 + 0 * g_d,
    }
    sr, gr = _score_matrix_to_rows(
        cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=np.zeros(n, dtype=bool)
    )
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(131)

    def step_sensitive_gate(metric: str, level: float, *_a: Any) -> dict[str, Any]:
        # Fail only at the strict 96.67% step (> 0.96), pass at 95% and 90%!
        if metric == "radgraph_partial" and level > 0.96:
            return {
                "passed": False,
                "dose_shortfall": False,
                "fail_wording": "undetermined: insensitive at δ",
            }
        return _always_pass_gate(metric, level)

    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=step_sensitive_gate,
        strict=STRICT,
        grids=GRIDS,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["these_models"]["tost"]["level"] < rg["procedure"]["tost"]["level"]
    assert rg["these_models"]["gates"]["pooled"]["passed"] is True
    assert rg["procedure"]["gates"]["pooled"]["passed"] is False
    assert rg["wording"]["row"] == "equiv_models"
    assert (
        rg["d268_95_column"]["procedure"]["cell"] == "within ±δ at 95% (description, not a claim)"
    )


def test_minor_fixes_m3_m4_m5_nm1():
    # m-5: verdicts.wording sig_within checks within_procedure & gate_procedure for level wording
    w = VD.wording(
        "radgraph_partial",
        delta=0.01,
        sig_models=True,
        sig_procedure=True,
        tost_models="equivalent",
        within_procedure=False,
        gate_models={"passed": True},
        gate_procedure={"passed": True},
    )
    assert w["row"] == "sig_within"
    assert "undetermined for the procedure" in w["text"]

    # N-M1 / m-6: zero_entity_condition with PASSING TOST and gate_fn=None must NOT hold!
    groups = np.arange(12)
    idx = T1.family_indices(np.random.default_rng(1), 12, 1000)
    dbar = np.linspace(-0.002, 0.002, 12)
    z = VW.zero_entity_condition(
        dbar, np.ones(12, dtype=bool), groups, idx, delta=0.02, level=0.90, gate_fn=None
    )
    assert z["tost"]["passed"] is True
    assert z["gate_run"] is False
    assert z["holds"] is False
    assert z["override"] == VW.ZERO_ENTITY_TEXT

    # m-3 & m-4: constant nonzero degenerate GREEN with D-279 reversal, strict=None, D-209 note
    cases = _make_cases(12)
    n, s = cases.n, len(SEEDS)
    g_img = np.full((n, s), 1.0)
    g_cmp = np.full((n, s), 1.5)  # constant +0.5 -> degenerate & sig
    g_img[3:6, :] = 30.0
    g_cmp[3:6, :] = 30.5
    g_img[:3, 0] = np.nan
    rng = np.random.default_rng(140)
    tiny = rng.normal(0.0, 0.001, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": g_img}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": g_cmp,
    }
    sr, gr = _score_matrix_to_rows(
        cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=np.zeros(n, dtype=bool)
    )
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(141)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=_always_pass_gate,
        strict=None,
        perm_batch=1000,
    )
    assert "strict tier: not computed" in res["metrics"]["rougeL_f1"]["wording"]["text"]
    assert "string-identical output pairs" in res["metrics"]["green_sig_count"]["degenerate_note"]
    assert any(
        "superiority statement removed" in n_
        for n_ in res["metrics"]["green_sig_count"]["wording"]["notes"]
    )


def test_opus_m1_d279_stricter_gate_level_never_creates_claim():
    """Opus m-1 (option b): when D-279 max-p shifts GREEN to a laxer Holm step, its gate still runs
    at max(combined_level, cc_level), so a gate failing at the complete-case level never creates a
    sig_within or equiv_* claim."""
    cases = _make_cases(20)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(15)
    # RadGraph far outside delta (p_tost ~ 1); ROUGE-L moderately equivalent (p_tost ~ 0.003);
    # GREEN complete-case very tight (step 1 = 96.67%, where gate fails) while worst-case shifts
    # GREEN past ROUGE-L to step 2 (95.0%, where gate would pass if evaluated at 95.0%!).
    img_r = rng.uniform(0.3, 0.5, (n, s))
    cmp_r = img_r - 0.15
    cmp_r_mid = img_r - 0.0175 + rng.normal(0.0, 0.009, (n, s))
    img_g = 2.0 + rng.normal(0.0, 0.005, (n, s))
    cmp_g_miss = img_g + 0.06 + rng.normal(0.0, 0.005, (n, s))
    # Put high finite comparator tail on cases with missing image so complete-case GREEN is super
    # tight (step 1 = 96.67%) while 95th-pct imputation shifts worst-case GREEN past ROUGE-L!
    cmp_g_miss[-3:, :] = 2.65
    img_g[-3:, :] = np.nan
    cmp_g_miss[:6, :] = np.nan

    sr, gr = _score_matrix_to_rows(
        cases,
        {
            IMAGE: {"rougeL_f1": img_r, "radgraph_partial": img_r, "green_sig_count": img_g},
            NO_IMAGE: {
                "rougeL_f1": cmp_r_mid,
                "radgraph_partial": cmp_r,
                "green_sig_count": cmp_g_miss,
            },
        },
        zero_entity_flags=np.zeros(n, dtype=bool),
    )
    table = Table.build(cases, SEEDS, sr, gr)
    seen_green_levels: list[float] = []

    def strict_gate(m: str, level: float) -> dict[str, Any]:
        if m == "green_sig_count":
            seen_green_levels.append(level)
        # Fails strictly at step-1 level (~0.9667), would pass at step-2 level (0.95)
        passed = level <= 0.96
        return {
            "passed": passed,
            "level": level,
            "dose_shortfall": False,
            "pass_wording": "gate ok" if passed else None,
            "fail_wording": None if passed else "insensitive at δ",
        }

    rb, rp, _, _ = _rngs(202)
    res = T1.type_i(
        table,
        METRICS,
        margins=MARGINS,
        strict=STRICT,
        grids=dict.fromkeys(METRICS, ()),
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_perm=rp,
        rng_two_level=None,
        gate_fn=strict_gate,
        perm_batch=1000,
    )
    g = res["metrics"]["green_sig_count"]
    # Complete-case GREEN was step 1 (96.67%) and worst-case shifted combined GREEN to step 2 (95%),
    # yet combined gate ran at the stricter 96.67% level so no sig_within/equiv claim was created.
    assert g["these_models"]["tost_step"] == 2
    assert g["these_models"]["gate"]["level"] > 0.96
    assert g["wording"]["row"] not in ("sig_within", "equiv_both", "equiv_models")
    assert any(lv > 0.96 for lv in seen_green_levels)


def test_opus_m2_d280_per_subset_dose_denominator():
    """Opus m-2: D-280 conditional gates restrict perturbation N and n_inj to the conditional
    subset (pooled_cond / dir_cond), not the full pooled or full directional set."""
    cases = _make_cases(20)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(303)
    tiny = rng.normal(0.0, 0.0005, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": 1.0 + tiny}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    # Half of cases in each direction have zero-entity refs (10 normal + 10 abnormal = 20 kept)
    zero_flags = np.array([(i % 4) >= 2 for i in range(n)], dtype=bool)
    sr, gr = _score_matrix_to_rows(
        cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=zero_flags
    )
    table = Table.build(cases, SEEDS, sr, gr)
    rb, _rp, _, _rd = _rngs(304)
    idx = T1.family_indices(rb, cases.n_groups, 1000)
    real_gate = _real_masked_gate_for_table(table, cases, DONOR_OPP, idx)
    rb2, rp2, _, rd2 = _rngs(304)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb2,
        rng_donor=rd2,
        rng_perm=rp2,
        gate_fn=real_gate,
        strict=STRICT,
        perm_batch=1000,
    )
    cond = res["metrics"]["radgraph_partial"]["condition"]["these_models"]["sets"]
    # Entity-bearing subset has 20 total (10 per direction), NOT 40 total / 20 per direction!
    assert cond["pooled"]["gate"]["N"] == 20
    assert cond["pooled"]["gate"]["n_inj"] == 10
    assert cond["normal<-abnormal"]["gate"]["N"] == 10
    assert cond["normal<-abnormal"]["gate"]["n_inj"] == 5
    assert cond["abnormal<-normal"]["gate"]["N"] == 10
    assert cond["abnormal<-normal"]["gate"]["n_inj"] == 5


def test_opus_m3_mismatched_absent_entity_flag_fails_closed():
    """Opus m-3: absent rg_ref_zero_entities in mismatched() fails closed (never skips D-280)."""
    cases = _make_cases(16)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(404)
    tiny = rng.normal(0.0, 0.0005, (n, s))
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": 1.0 + tiny}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": 1.0 + 0 * tiny,
    }
    sr, gr = _score_matrix_to_rows(cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=None)
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(405)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=_always_pass_gate,
        strict=STRICT,
        perm_batch=1000,
    )
    rg = res["metrics"]["radgraph_partial"]
    assert rg["condition"]["these_models"]["holds"] is False
    assert rg["condition"]["entity_mask"]["n_unknown"] == n
    assert rg["wording"]["row"] == "overridden"


def test_opus_n9_mismatched_one_sided_degenerate_keeps_passing_d268_legs():
    """Opus n-9: when complete-case pooled GREEN is degenerate (constant zero diff) while
    worst-case imputed GREEN is non-degenerate and within delta, D-268 failing list names only
    the degenerate complete-case keys rather than overwriting passing worst_case_* legs to 1.0."""
    cases = _make_cases(16)
    n, s = cases.n, len(SEEDS)
    rng = np.random.default_rng(505)
    tiny = rng.normal(0.0, 0.0005, (n, s))
    # Complete cases all have img == don == 1.0 (d_cc == 0 -> degenerate); 8 missing donor cases
    # have img = 1.05 and imputed don = 1.0 (d_wc = -0.05 on those 8, non-degenerate & < 0.25).
    g_img = np.full((n, s), 1.0)
    g_don = np.full((n, s), 1.0)
    for i in (0, 1, 2, 3, 16, 17, 18, 19):
        g_img[i, :] = 1.05
        g_don[i, :] = np.nan
    img = {"rougeL_f1": 0.5 + tiny, "radgraph_partial": 0.5 + tiny, "green_sig_count": g_img}
    don = {
        "rougeL_f1": 0.5 + 0 * tiny,
        "radgraph_partial": 0.5 + 0 * tiny,
        "green_sig_count": g_don,
    }
    sr, gr = _score_matrix_to_rows(
        cases, {IMAGE: img, DONOR_OPP: don}, zero_entity_flags=np.zeros(n, dtype=bool)
    )
    table = Table.build(cases, SEEDS, sr, gr)
    rb, rp, _, rd = _rngs(506)
    res = Mm.mismatched(
        table,
        METRICS,
        margins=MARGINS,
        epsilon=None,
        alpha=0.05,
        n_boot=1000,
        n_perm=1000,
        rng_boot=rb,
        rng_donor=rd,
        rng_perm=rp,
        gate_fn=_always_pass_gate,
        strict=STRICT,
        perm_batch=1000,
    )
    g_res = res["metrics"]["green_sig_count"]
    assert g_res["degenerate"] is True and g_res["worst_case"]["degenerate"] is False
    passes = g_res["these_models"]["tost"]["passes"]
    assert passes["pooled_studentized"] is False and passes["pooled_percentile"] is False
    assert passes["worst_case_pooled_percentile"] is True
