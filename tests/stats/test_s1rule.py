"""Rule S-1 (vlsft.stats.s1rule, vlsft.s1; D-114, D-153, D-154; track m6). Light."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vlsft import runs, s1
from vlsft.refpool import PRIMARIES
from vlsft.stats.s1power import PowerLookup
from vlsft.stats.s1rule import choose_split, seed_pair, weighted_sd_rho
from vlsft.train import load_cfg


def test_seed_pair_recovers_the_variance_model() -> None:
    rng = np.random.default_rng(0)
    n, sa, se = 200_000, 0.06, 0.08
    a = rng.normal(0, sa, n)
    d9, d8 = a + rng.normal(0, se, n), a + rng.normal(0, se, n)
    p = seed_pair(d9, d8)
    assert p["sigma_w_sq"] == pytest.approx(se**2, rel=0.02)
    assert p["sd_case"] ** 2 == pytest.approx(
        sa**2 + se**2 / 5, rel=0.02
    )  # variance of a 5-seed mean
    assert p["rho"] == pytest.approx((se**2 / 5) / (sa**2 + se**2 / 5), rel=0.03)
    assert not p["floor_fired"]


def test_tau_sq_and_its_chi2_bound() -> None:
    d9 = np.array([0.1, 0.2, 0.3, 0.4])
    p = seed_pair(d9, d9 - 0.1)  # seed means differ by 0.1, sigma_w^2 = 0
    assert p["tau_sq"] == pytest.approx(0.01 / 2)
    assert p["tau_sq_chi2_80_upper"] == pytest.approx(0.005 / 0.0642, rel=0.01)


def test_weighted_form_equals_the_point_form_at_unit_weights() -> None:
    rng = np.random.default_rng(1)
    d9, d8 = rng.normal(size=50), rng.normal(size=50)
    sd, rho = weighted_sd_rho(d9, d8, np.ones((1, 50)))
    p = seed_pair(d9, d8)
    assert sd[0] == pytest.approx(p["sd_case"]) and rho[0] == pytest.approx(p["rho"])


def test_choose_split_needs_a_counted_primary_in_the_window() -> None:
    pm = {"rougeL_f1": {"M_in_window": True}, "radgraph_partial": {"M_in_window": False}}
    assert choose_split(pm, {"rougeL_f1": True, "radgraph_partial": True}) == "60/10/30"
    assert choose_split(pm, {"rougeL_f1": False, "radgraph_partial": True}) == "70/10/20"


# ----- the job, end to end on synthetic folders -----

V = list(range(1000, 1400))  # 400 V cases
SPLIT = (
    {u: ("V", u // 2) for u in V}
    | {u: ("T20", u) for u in range(40)}
    | {u: ("T10", u) for u in range(40, 60)}
)  # n70 = 40, n60 = 60
SD = {
    "rougeL_f1": 0.0084,
    "radgraph_partial": 0.001,
    "green_sig_count": 0.5,
}  # per-case SD of Delta


def _done(folder: Path) -> None:
    runs.set_status(folder, runs.DONE)


def _fixture(root: Path, *, rouge_counts: bool, s4: bool = False) -> dict[str, str]:
    ana = root / "analysis"
    (ana / "gates").mkdir(parents=True)
    gates = {"empty_pass": True, "s4_fires": s4, "gated_arms": ["A1"]}
    (ana / "gates" / "gates.json").write_text(json.dumps(gates), "utf-8")
    _done(ana / "gates")
    (ana / "grid").mkdir()
    u = np.round(np.arange(0, 0.61, 0.01), 10)
    rho = np.array([0.0, 0.5, 1.0])
    table = np.repeat(np.clip(1 - u / 0.6, 0, 1)[:, None], 3, axis=1)  # P >= 0.8 iff u <= 0.12
    np.savez(
        ana / "grid" / "power_table.npz",
        u_grid=u,
        rho_grid=rho,
        n_values=np.array([40, 60]),
        power_n70=table,
        power_n60=table,
    )
    sha = s1._sha(ana / "grid" / "power_table.npz")
    (ana / "grid" / "power_table.json").write_text(
        json.dumps({"table_sha256": sha, "draws": 1}), "utf-8"
    )
    _done(ana / "grid")
    (ana / "refpool").mkdir()
    preds = {m: {"verdict": "not_predicted", "counts": True} for m in PRIMARIES}
    if not rouge_counts:
        preds["rougeL_f1"] = {"verdict": "fail", "counts": False, "c_bar": 0.05, "delta": 0.01}
    (ana / "refpool" / "refpool.json").write_text(json.dumps({"predictions": preds}), "utf-8")
    _done(ana / "refpool")
    rng = np.random.default_rng(7)
    a = {m: rng.normal(0, SD[m], len(V)) for m in PRIMARIES}
    rows = []
    for seed in (9000, 8000):
        for cond in ("real", "no_image"):
            for i, u in enumerate(V):
                row = {
                    "arm": "A1",
                    "split": "V",
                    "donor_pass": None,
                    "form": "stripped",
                    "seed": seed,
                    "input_condition": cond,
                    "case_id": str(u),
                    "run_id": "sc",
                }
                for m in PRIMARIES:
                    row[m] = 0.5 + (a[m][i] if cond == "real" else 0.0)
                rows.append(row)
    rows[0]["green_sig_count"] = None  # a GREEN parse failure: missing, never 0 (D-080)
    (root / "runs" / "sc").mkdir(parents=True)
    (root / "runs" / "sc" / "scores.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), "utf-8"
    )
    _done(root / "runs" / "sc")
    return {"score_ids": ["sc"], "gates_id": "gates", "grid_id": "grid", "refpool_id": "refpool"}


def _run(root: Path, ids: dict, **kw):
    return s1.s1_job(load_cfg("A1"), root, split=SPLIT, split_sha="x", **ids, **kw)


def test_rouge_in_the_window_switches_when_it_counts(tmp_path: Path) -> None:
    folder, res = _run(tmp_path, _fixture(tmp_path, rouge_counts=True))
    r = res["per_metric"]["rougeL_f1"]
    assert not r["n70"]["M"]["reachable"] and r["n60"]["M"]["reachable"]
    assert res["per_metric"]["radgraph_partial"]["n70"]["M"]["reachable"]
    assert not res["per_metric"]["green_sig_count"]["n60"]["M"]["reachable"]
    assert res["split"] == "60/10/30"
    assert len(res["grid"]["table_sha256"]) == 64
    assert res["per_metric"]["green_sig_count"]["n_complete_V"] == len(V) - 1
    reps = np.load(folder / "s1_replicates.npz")
    assert reps["rougeL_f1__sd_case"].shape == (10_000,) and float(reps["rougeL_f1__delta"]) == 0.01
    assert int(reps["bootstrap_seed"][0]) == 7003


def test_a_predicted_gate_failure_keeps_70_10_20(tmp_path: Path) -> None:
    _, res = _run(tmp_path, _fixture(tmp_path, rouge_counts=False))
    assert res["per_metric"]["rougeL_f1"]["M_in_window"]
    assert res["split"] == "70/10/20"
    assert "refpool_at_realised_n60" in res["per_metric"]["rougeL_f1"]


def test_s4_fire_refuses_until_the_bug_hunt_is_done(tmp_path: Path) -> None:
    ids = _fixture(tmp_path, rouge_counts=True, s4=True)
    with pytest.raises(s1.S1Error, match="S4 fired"):
        _run(tmp_path, ids)
    _, res = _run(tmp_path, ids, s4_cleared=True)
    assert res["gates"]["s4_bug_hunt_done"]


def test_a_changed_power_table_refuses(tmp_path: Path) -> None:
    ids = _fixture(tmp_path, rouge_counts=True)
    meta = tmp_path / "analysis" / "grid" / "power_table.json"
    meta.write_text(json.dumps({"table_sha256": "0" * 64, "draws": 1}), "utf-8")
    with pytest.raises(s1.S1Error, match="hash"):
        _run(tmp_path, ids)


def test_lookup_is_monotone_on_a_real_shape() -> None:
    look = PowerLookup(
        np.array([0.0, 0.3, 0.6]),
        np.array([0.0, 1.0]),
        np.array([[1.0, 1.0], [0.8, 0.7], [0.0, 0.0]]),
    )
    p, _ = look(np.array([0.1, 0.2, 0.4]), np.array([0.5, 0.5, 0.5]))
    assert p[0] > p[1] > p[2]
