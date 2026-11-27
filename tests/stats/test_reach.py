"""D-231 "reachable" read: simulation at the realised n (s1power), estimators and rows (reach),
and the job (vlsft.d023_read). Track m6, 2026-11-27. Light: the anchors use 20,000 draws."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from vlsft import d023_read, runs
from vlsft.config import MissingValueError
from vlsft.stats.reach import (
    bilinear_sd_rho,
    chi2_bound_factor,
    five_seed_point,
    five_seed_weighted,
    k_power,
    labels,
    m_margin,
    round_half_up,
    sd_grid,
    seed_shift_power,
    two_seed_point,
)
from vlsft.stats.s1power import (
    STAT_KEYS,
    RealisedNPower,
    draw_stats,
    pass_rate,
    seed_shift_table,
    self_check,
    two_part,
    w_shifted,
    w_stat,
)
from vlsft.stats.s1rule import seed_pair
from vlsft.train import load_cfg

ALPHA = 0.0167  # split_rule.alpha_step (Holm step 1)
N = 962
RHO = np.round(np.arange(21) * 0.05, 10)
U_K = 1 / 3.41  # K's edge in u = SD_case / (delta sqrt n)


@pytest.fixture(scope="module")
def st962() -> dict[str, np.ndarray]:
    return draw_stats(N, 20_000, np.random.default_rng(11), shift_rng=np.random.default_rng(12))


@pytest.fixture(scope="module")
def pw962(st962) -> RealisedNPower:
    return RealisedNPower.build(st962, N, RHO, ALPHA, effects=(0.0, 0.25, 0.5))


def _u_star(pw: RealisedNPower, j: int) -> float:
    w = pw.columns[0.0][j]
    return 1 / (w[int(0.8 * len(w)) - 1] * math.sqrt(N))


# ----- s1power additions -----


def test_label_draws_are_untouched_by_the_seed_shift_stream() -> None:
    a = draw_stats(50, 700, np.random.default_rng(3))
    b = draw_stats(50, 700, np.random.default_rng(3), shift_rng=np.random.default_rng(4))
    for k in STAT_KEYS:
        assert np.array_equal(a[k], b[k])
    assert {"bbar", "Vb", "Seb"} <= set(b) and not {"bbar", "Vb", "Seb"} & set(a)


def test_two_part_is_w_stat_at_no_shift(st962) -> None:
    for rho in (0.0, 0.35, 1.0):
        g, L = two_part(st962, N, rho, ALPHA)
        assert np.allclose(np.abs(g) + L, w_stat(st962, N, rho, ALPHA))


def test_shifted_statistic_is_the_exact_pass_condition(st962) -> None:
    g, L = two_part(st962, N, 0.5, ALPHA)
    for c in (0.0, 0.25, -0.5, 0.9):
        w = w_shifted(g, L, c)
        for x in (0.05, 0.1, 0.2):
            assert np.array_equal(w <= x, np.abs(g + c * x) + L <= x)


def test_effect_columns_leave_the_label_column_unchanged(st962, pw962) -> None:
    alone = RealisedNPower.build(st962, N, RHO, ALPHA)
    assert np.array_equal(alone.columns[0.0], pw962.columns[0.0])


def test_lookup_is_exact_at_grid_rho_and_linear_between(st962, pw962) -> None:
    x = 1 / (0.27 * math.sqrt(N))
    for j in (0, 10, 20):
        g, L = two_part(st962, N, float(RHO[j]), ALPHA)
        assert pw962.power([x], [RHO[j]])[0] == pytest.approx(pass_rate(g, L, x))
    mid = pw962.power([x], [0.525])[0]
    assert mid == pytest.approx((pw962.power([x], [0.5])[0] + pw962.power([x], [0.55])[0]) / 2)


def test_anchors_from_the_simulation_file(pw962) -> None:
    # research/reachable_formula_fixed_n_sims.md §1: u*_M 0.2927 (rho 0), 0.2630 (0.5), 0.2090 (1)
    assert _u_star(pw962, 0) == pytest.approx(0.2927, abs=0.003)
    assert _u_star(pw962, 10) == pytest.approx(0.2630, abs=0.003)
    assert _u_star(pw962, 20) == pytest.approx(0.2090, abs=0.003)
    x_k = 1 / (U_K * math.sqrt(N))
    assert pw962.power([x_k], [0.5])[0] == pytest.approx(0.655, abs=0.015)  # M at K's edge


def test_true_effect_rows_match_k_at_its_edge(pw962) -> None:
    # synthesis §6 item 5: at K's edge, 0.80 / 0.65 / 0.33 at mu = 0 / delta/4 / delta/2
    se = 1 / 3.41
    assert k_power(1.0, se, 0.0, ALPHA) == pytest.approx(0.80, abs=0.005)
    assert k_power(1.0, se, 0.25, ALPHA) == pytest.approx(0.65, abs=0.01)
    assert k_power(1.0, se, 0.5, ALPHA) == pytest.approx(0.33, abs=0.01)
    x_k = 1 / (U_K * math.sqrt(N))  # rho 0: M and K agree
    assert pw962.power([x_k], [0.0], 0.25)[0] == pytest.approx(0.65, abs=0.015)
    assert pw962.power([x_k], [0.0], 0.5)[0] == pytest.approx(0.33, abs=0.015)


def test_self_check_is_near_alpha_at_rho0_and_below_it_with_seed_noise(st962) -> None:
    x = 1 / (U_K * math.sqrt(N))
    rows = self_check(
        st962, N, ALPHA, x_values=[x, 4 * x], rho_values=[0.0, 1.0], effects=[1, -1], max_rate=1
    )
    assert len(rows) == 8
    for r in rows:
        if r["rho"] == 0.0:
            assert r["pass_rate"] == pytest.approx(ALPHA, abs=0.003)
        else:
            assert r["pass_rate"] < ALPHA


def test_seed_shift_zero_is_the_label_and_a_shift_costs_power(st962, pw962) -> None:
    sd = np.array([0.08, 0.085, 0.09])
    pts = np.linspace(0.08, 0.09, 5)
    t0 = seed_shift_table(
        st962, N, ALPHA, delta=0.01, sigma_s=0.0, sd_points=pts, rho_grid=RHO, rho_cols=[10]
    )
    assert t0[:, 10] == pytest.approx(pw962.power(0.01 / pts, np.full(5, 0.5)))
    t1 = seed_shift_table(
        st962, N, ALPHA, delta=0.01, sigma_s=0.004, sd_points=pts, rho_grid=RHO, rho_cols=[10]
    )
    assert np.all(t1[:, 10] < t0[:, 10])
    assert np.isnan(t1[:, 0]).all()
    assert sd.min() >= pts[0]


def test_seed_shift_interpolation_matches_brute_force(st962, pw962) -> None:
    rng = np.random.default_rng(5)
    sd_b = rng.uniform(0.075, 0.09, 40)
    rho_b = rng.uniform(0.3, 0.6, 40)
    got = seed_shift_power(
        st962, pw962, 0.003, alpha=ALPHA, delta=0.01, sd_b=sd_b, rho_b=rho_b, sd_points=41
    )
    for i in range(0, 40, 8):  # direct count at the exact SD_case, linear in rho
        j = int(np.floor(rho_b[i] / 0.05))
        t = (rho_b[i] - RHO[j]) / 0.05
        p = []
        for jj in (j, j + 1):
            g, L = two_part(st962, N, float(RHO[jj]), ALPHA, q=0.003 / sd_b[i])
            p.append(pass_rate(g, L, 0.01 / sd_b[i]))
        assert got[i] == pytest.approx((1 - t) * p[0] + t * p[1], abs=0.01)


# ----- estimators and rows -----


def _five_seed_data(n: int, rho: float, sigma_s: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    case = rng.normal(0, math.sqrt(1 - rho), n)
    resid = rng.normal(0, math.sqrt(rho * 5), (n, 5))
    shift = rng.normal(0, sigma_s, 5)
    return 0.01 * (case[:, None] + resid) + shift[None, :]


def test_five_seed_estimator_recovers_sd_case_and_rho() -> None:
    p = five_seed_point(_five_seed_data(200_000, 0.4, 0.0), level=0.8)
    assert p["sd_case"] == pytest.approx(0.01, rel=0.01)
    assert p["rho"] == pytest.approx(0.4, abs=0.01)
    assert p["resid_ms"] == pytest.approx(0.4 * 5 * 1e-4, rel=0.01)


def test_seed_effect_formula_and_the_2_43_factor() -> None:
    assert chi2_bound_factor(5, 0.8) == pytest.approx(2.43, abs=0.005)
    d = _five_seed_data(300, 0.5, 0.004, seed=2)
    p = five_seed_point(d, level=0.8)
    s_m2 = d.mean(axis=0).var(ddof=1)
    assert p["s_m_sq"] == pytest.approx(s_m2)
    assert p["sigma_s_sq"] == pytest.approx(max(0.0, s_m2 - p["resid_ms"] / 300))
    assert p["sigma_s_sq_bound"] == pytest.approx(
        max(0.0, 2.4256 * s_m2 - p["resid_ms"] / 300), rel=1e-3
    )
    assert p["sigma_s_sq_bound"] >= p["sigma_s_sq"]


def test_seed_main_effect_stays_out_of_rho() -> None:
    d = _five_seed_data(5000, 0.3, 0.0, seed=4)
    shifted = d + np.array([0.0, 0.05, -0.05, 0.1, 0.02])[None, :]
    a, b = five_seed_point(d, 0.8), five_seed_point(shifted, 0.8)
    assert a["rho"] == pytest.approx(b["rho"]) and a["sd_case"] == pytest.approx(b["sd_case"])
    assert b["sigma_s_sq"] > a["sigma_s_sq"]


def test_weighted_five_seed_equals_point_at_unit_weights() -> None:
    d = _five_seed_data(60, 0.5, 0.0, seed=6)
    sd, rho = five_seed_weighted(d, np.ones((1, 60)))
    p = five_seed_point(d, 0.8)
    assert sd[0] == pytest.approx(p["sd_case"]) and rho[0] == pytest.approx(p["rho"])
    w = np.zeros((1, 60))
    w[0, :30] = 2.0  # drawing the first 30 cases twice = those 30 cases, duplicated
    sd2, rho2 = five_seed_weighted(d, w)
    dup = np.vstack([d[:30], d[:30]])
    p2 = five_seed_point(dup, 0.8)
    assert sd2[0] == pytest.approx(p2["sd_case"]) and rho2[0] == pytest.approx(p2["rho"])


def test_p8_mode_projects_like_seed_pair() -> None:
    rng = np.random.default_rng(8)
    d = rng.normal(0, 0.01, (100, 2))
    p, sp = two_seed_point(d, 0.8), seed_pair(d[:, 0], d[:, 1])
    assert p["sd_case"] == pytest.approx(sp["sd_case"]) and p["rho"] == pytest.approx(sp["rho"])
    assert p["sigma_s_sq"] == pytest.approx(sp["tau_sq"])
    assert p["bound_factor"] == pytest.approx(1 / 0.0642, rel=0.01)


def test_round_half_up_and_margin_search() -> None:
    assert [round_half_up(x) for x in (913.5, 913.49, 962.0)] == [914, 913, 962]
    assert m_margin(lambda d: min(1.0, d / 4), 0.8, 0.01) == pytest.approx(3.2, abs=1e-9)


def test_labels_m_implies_k_at_rho0(pw962) -> None:
    rng = np.random.default_rng(9)
    for u in (0.25, 0.27, 0.285, 0.30):
        sd = 0.01 * math.sqrt(N) * u * (1 + 0.03 * rng.standard_normal(2000))
        lab = labels(sd, np.zeros(2000), delta=0.01, n=N, power=pw962, multiplier=3.41)
        assert lab["K"]["reachable"] or not lab["M"]["reachable"]


def test_bilinear_rejects_spread_outside_the_grid() -> None:
    from vlsft.stats.errors import StatsError

    tab = np.ones((3, 21))
    with pytest.raises(StatsError):
        bilinear_sd_rho(tab, np.array([1.0, 2.0, 3.0]), RHO, np.array([3.5]), np.array([0.0]))
    assert sd_grid(np.array([0.2, 0.2]), 41).tolist() == [0.2]


# ----- the job, end to end on synthetic folders -----

V = list(range(1000, 1200))  # 200 V cases
SPLIT = (
    {u: ("V", u // 2) for u in V}
    | {u: ("T20", u) for u in range(40)}
    | {u: ("T10", u) for u in range(40, 60)}
)  # n_test = 60
SD = {"rougeL_f1": 0.004, "radgraph_partial": 0.05, "green_sig_count": 0.05}  # delta .01/.01/.05


def _cfg(*, pin: bool | dict = False, max_rate: float | None = None):
    """The test config; ``pin=True`` pins the fingerprint of this very config (final mode)."""
    cfg = load_cfg("A1")

    def put(key: str, value, status: str = "candidate") -> None:
        cfg.entries[key] = dataclasses.replace(cfg.entries[key], value=value, status=status)

    put("split_rule.power_grid_draws", 10_000, "decided")
    if max_rate is not None:
        sc = dict(cfg.entries["split_rule.d023.self_check"].value, max_pass_rate=max_rate)
        put("split_rule.d023.self_check", sc, "decided")
    if pin is True:
        put("split_rule.d023.code_sha256", d023_read.code_sha256(cfg), "decided")
    elif isinstance(pin, dict):
        put("split_rule.d023.code_sha256", pin, "decided")
    return cfg


def _scores(
    root: Path,
    seeds: list[int],
    *,
    missing: bool = True,
    constant: str = "",
    jitter: float = 0.0,
    unscored: str = "",
) -> list[str]:
    """Synthetic V scores. ``constant``: that metric's Delta is 0 (+ ``jitter`` float noise);
    ``unscored``: that metric is missing in every real-image row but two."""
    rng = np.random.default_rng(7)
    case = {m: rng.normal(0, SD[m] * 0.8, len(V)) for m in SD}
    rows = []
    for seed in seeds:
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
                for m in SD:
                    noise = rng.normal(0, SD[m] * 0.6 * math.sqrt(5))
                    row[m] = 0.5 + (case[m][i] + noise if cond == "real" and m != constant else 0.0)
                    if m == constant and cond == "real":
                        row[m] += jitter * rng.standard_normal()
                    if m == unscored and cond == "real" and i >= 2:
                        row[m] = None
                rows.append(row)
    if missing:
        rows[0]["green_sig_count"] = None  # a GREEN parse failure: missing, never 0 (D-080)
    (root / "runs" / "sc").mkdir(parents=True)
    (root / "runs" / "sc" / "scores.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), "utf-8"
    )
    runs.set_status(root / "runs" / "sc", runs.DONE)
    (root / "analysis").mkdir()
    return ["sc"]


def _run(root: Path, cfg, mode: str):
    return d023_read.d023_job(cfg, root, mode=mode, score_ids=["sc"], split=SPLIT, split_sha="x")


def test_final_mode_refuses_while_the_code_is_not_frozen(tmp_path: Path) -> None:
    _scores(tmp_path, [1000, 2000, 3000, 4000, 5000])
    unfrozen = _cfg()
    unfrozen.entries["split_rule.d023.code_sha256"] = dataclasses.replace(
        unfrozen.entries["split_rule.d023.code_sha256"], value="???", status="open"
    )
    with pytest.raises(MissingValueError):
        _run(tmp_path, unfrozen, "final")
    good = d023_read.code_sha256(_cfg())
    for key, value in (
        ("src/vlsft/stats/reach.py", "0" * 64),  # a code change
        ("numpy", "2.0.0"),  # another library version
        ("seed_uses", "{}"),  # another seed stream
    ):
        with pytest.raises(d023_read.D023Error, match=f"freeze.*{key}"):
            _run(tmp_path, _cfg(pin=dict(good, **{key: value})), "final")
    # a changed config value the read uses (here the draws) also refuses
    changed = _cfg(pin=good)
    changed.entries["split_rule.power_grid_draws"] = dataclasses.replace(
        changed.entries["split_rule.power_grid_draws"], value=20_000
    )
    with pytest.raises(d023_read.D023Error, match="config_values"):
        _run(tmp_path, changed, "final")
    assert not any((tmp_path / "analysis").iterdir())


def test_final_mode_reads_binding_labels(tmp_path: Path) -> None:
    _scores(tmp_path, [1000, 2000, 3000, 4000, 5000])
    folder, res = _run(tmp_path, _cfg(pin=True), "final")
    assert res["binding"] and not res["report_only"] and res["mode"] == "final"
    r = res["per_metric"]
    assert r["rougeL_f1"]["M"]["reachable"] and r["rougeL_f1"]["K"]["reachable"]
    assert not r["radgraph_partial"]["M"]["reachable"]
    g = r["green_sig_count"]
    assert g["n_complete_V"] == len(V) - 1 and g["n_unrounded"] == pytest.approx(60 * 199 / 200)
    assert g["n_realised"] == 60  # 59.7 rounds half-up
    ro = r["rougeL_f1"]["report_only"]
    assert set(ro["planned_margin"]["M"]) == {"0.80", "0.90", "0.95"}
    assert ro["planned_margin"]["K"]["0.80"] == pytest.approx(3.41 * r["rougeL_f1"]["K"]["se_p90"])
    m80, m95 = ro["planned_margin"]["M"]["0.80"], ro["planned_margin"]["M"]["0.95"]
    assert m80 <= 0.01 and m80 < m95
    te = g["report_only"]["true_effect"]  # GREEN sits near its edge in this fixture
    assert te["0.5"]["M_power_p10"] < te["0.25"]["M_power_p10"] <= g["M"]["power_p10"] + 1e-12
    se = ro["seed_effect"]
    assert se["sigma_s_sq_bound"]["M_power_p10"] <= se["sigma_s_sq"]["M_power_p10"] + 1e-12
    assert runs.read_status(folder) == runs.DONE
    sc = json.loads((folder / "self_check.json").read_text("utf-8"))["rougeL_f1"]
    assert sc["ok"] and len(sc["rows"]) == 3 * 3 * 2  # rho x (two spreads + fixed x) x +-delta
    assert res["versions"]["numpy"] == np.__version__ and res["code_frozen"]
    reps = np.load(folder / "d023_replicates.npz")
    assert reps["rougeL_f1__sd_case"].shape == (10_000,)
    # every file the job writes travels to the results repo (scripts/push_results.sh allow-list)
    from test_prepare_data import _would_push

    names = sorted(p.name for p in folder.iterdir())
    assert {"d023_result.json", "self_check.json", "d023_summary.txt"} <= set(names)
    assert [n for n in names if not _would_push(n)] == []


def test_p8_mode_is_report_only_and_needs_no_freeze(tmp_path: Path) -> None:
    _scores(tmp_path, [9000, 8000])
    folder, res = _run(tmp_path, _cfg(), "p8")
    assert res["report_only"] and not res["binding"] and not res["code_frozen"]
    assert res["per_metric"]["rougeL_f1"]["point"]["projected_to"] == 5
    assert folder.name.startswith("pilot-d023read-")


def test_a_failed_self_check_stops_before_any_label(tmp_path: Path) -> None:
    _scores(tmp_path, [9000, 8000])
    with pytest.raises(d023_read.D023Error, match="self-check failed"):
        _run(tmp_path, _cfg(max_rate=0.0), "p8")
    (folder,) = list((tmp_path / "analysis").iterdir())
    assert runs.read_status(folder).startswith("failed: D023Error")
    assert (folder / "self_check.json").exists() and not (folder / "d023_result.json").exists()


def test_a_degenerate_primary_is_undetermined_and_the_others_are_read(tmp_path: Path) -> None:
    # check F4 (D-209's reading): one constant metric doesn't stop the read of the others
    _scores(tmp_path, [9000, 8000], constant="radgraph_partial")
    folder, res = _run(tmp_path, _cfg(), "p8")
    r = res["per_metric"]["radgraph_partial"]
    assert r["degenerate"] and r["label"] == "undetermined (degenerate)"
    assert "M" in res["per_metric"]["rougeL_f1"]
    assert "UNDETERMINED" in (folder / "d023_summary.txt").read_text("utf-8")
    assert res["self_check_ran_for"] == ["green_sig_count", "rougeL_f1"] and res["self_check_ok"]


def test_float_noise_counts_as_degenerate_in_final_mode(tmp_path: Path) -> None:
    # re-check N3/N7: D-209's scale-relative zero, in the binding mode
    _scores(tmp_path, [1000, 2000, 3000, 4000, 5000], constant="rougeL_f1", jitter=1e-16)
    _, res = _run(tmp_path, _cfg(pin=True), "final")
    assert res["per_metric"]["rougeL_f1"]["degenerate"]
    assert res["binding"] and not res["per_metric"]["radgraph_partial"].get("degenerate")


def test_missing_scores_stop_the_read(tmp_path: Path) -> None:
    # re-check N1: missing scores are an input failure, never a label
    _scores(tmp_path, [9000, 8000], unscored="green_sig_count")
    with pytest.raises(d023_read.D023Error, match="scores missing"):
        _run(tmp_path, _cfg(), "p8")
    (folder,) = list((tmp_path / "analysis").iterdir())
    assert runs.read_status(folder).startswith("failed: D023Error")


def test_weighted_five_seed_equals_explicit_resamples() -> None:
    # check F5: the weighted bootstrap form against redrawn rows
    from vlsft.stats.s1rule import case_weights

    d = _five_seed_data(40, 0.5, 0.0, seed=10)
    idx = np.random.default_rng(3).integers(0, 40, (5, 40))
    sd, rho = five_seed_weighted(d, case_weights(40, idx))
    for b in range(5):
        p = five_seed_point(d[idx[b]], 0.8)
        assert sd[b] == pytest.approx(p["sd_case"], rel=1e-12)
        assert rho[b] == pytest.approx(p["rho"], rel=1e-12)


def test_the_config_pin_matches_the_frozen_files() -> None:
    # D-231 item 8: a change to any frozen file must come with a new pin (and a dated note).
    cfg = load_cfg("A1")
    pin = cfg.entries["split_rule.d023.code_sha256"].value
    now = d023_read.code_sha256(cfg)
    bad = sorted(k for k in set(pin) | set(now) if pin.get(k) != now.get(k))
    assert not bad, (
        f"{bad} changed after the D-231 freeze. Only track m6 may change these, before the final "
        "models' V scores are read: re-pin split_rule.d023.code_sha256 and add a dated note "
        "(planning/memory/short_term/tracks/m6.md). Otherwise revert the change."
    )
