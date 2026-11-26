"""D-153 power simulation, table and lookup (vlsft.stats.s1power, vlsft.s1_grid; track m6)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from vlsft import runs, s1_grid
from vlsft.config import MissingValueError
from vlsft.stats.errors import StatsError
from vlsft.stats.s1power import PowerLookup, draw_stats, grid_values, power_table, w_stat
from vlsft.train import load_cfg

ALPHA = 0.05 / 3


@pytest.fixture(scope="module")
def st639() -> dict[str, np.ndarray]:
    return draw_stats(639, 20_000, np.random.default_rng(12345))


@pytest.mark.parametrize(("rho", "expected"), [(0.0, 0.862), (0.5, 0.738), (0.9, 0.576)])
def test_reproduces_e1_power_at_n639_r7(st639, rho: float, expected: float) -> None:
    # research/d153_power_grid_values_choice.md §3.1 table (E1 / sufficient-statistics rewrite)
    w = w_stat(st639, 639, rho, ALPHA)
    assert np.mean(w <= 1 / 7) == pytest.approx(expected, abs=0.015)


def test_u_star_at_rho0_is_about_0292(st639) -> None:
    # the grid file §3.2: the 0.80 contour sits at u* ~ 0.292 for rho 0
    w = w_stat(st639, 639, 0.0, ALPHA)
    r = 0.292 * np.sqrt(639)
    assert np.mean(w <= 1 / r) == pytest.approx(0.80, abs=0.015)


def test_table_is_one_at_u0_and_falls_in_u() -> None:
    u = grid_values({"start": 0.0, "stop": 0.6, "step": 0.1})
    r = grid_values({"start": 0.0, "stop": 1.0, "step": 0.5})
    t = power_table(200, u, r, 4000, np.random.default_rng(1), ALPHA)
    assert np.all(t[0] == 1.0)
    assert np.all(np.diff(t, axis=0) <= 1e-12)
    assert np.all(t[-1] < 0.01)


def test_grid_values_and_bad_specs() -> None:
    assert len(grid_values({"start": 0.0, "stop": 0.6, "step": 0.005})) == 121
    assert len(grid_values({"start": 0.0, "stop": 1.0, "step": 0.05})) == 21
    with pytest.raises(StatsError):
        grid_values({"start": 0.0, "stop": 1.0, "step": 0.3})


def test_bilinear_lookup_hits_grid_points_and_clamps() -> None:
    u = np.array([0.0, 0.1, 0.2])
    r = np.array([0.0, 1.0])
    table = np.array([[1.0, 1.0], [0.8, 0.6], [0.2, 0.0]])
    look = PowerLookup(u, r, table)
    p, beyond = look(np.array([0.1, 0.05, 0.15, 0.5]), np.array([1.0, 0.5, 0.0, 0.0]))
    assert p[0] == pytest.approx(0.6)
    assert p[1] == pytest.approx((1.0 + 1.0 + 0.8 + 0.6) / 4)
    assert p[2] == pytest.approx(0.5)
    assert p[3] == pytest.approx(0.2) and beyond.tolist() == [False, False, False, True]
    with pytest.raises(StatsError):
        look(np.array([0.1]), np.array([1.5]))


def _with_grid(cfg, draws: int = 10_000):
    def put(key: str, value) -> None:
        cfg.entries[key] = dataclasses.replace(cfg.entries[key], value=value, status="candidate")

    put(
        "split_rule.power_grid.sd_case",
        {"unit": s1_grid.U_UNIT, "start": 0.0, "stop": 0.6, "step": 0.1},
    )
    put("split_rule.power_grid.resid_share", {"start": 0.0, "stop": 1.0, "step": 0.5})
    put("split_rule.power_grid_draws", draws)
    return cfg


def _split() -> dict[int, tuple[str, int]]:
    out = {i: ("T20", i) for i in range(40)}
    out |= {i: ("T10", i) for i in range(40, 60)}
    out |= {i: ("V", i) for i in range(60, 80)}
    return out


def test_grid_job_refuses_while_the_grid_is_open(tmp_path: Path) -> None:
    (tmp_path / "analysis").mkdir()
    with pytest.raises(MissingValueError):
        s1_grid.grid_job(
            load_cfg("A1"), tmp_path, split=_split(), split_sha="x", split_source="pilot-p0b-x"
        )
    assert not any((tmp_path / "analysis").iterdir())


def test_grid_job_writes_a_hashed_table_at_nominal_n(tmp_path: Path) -> None:
    (tmp_path / "analysis").mkdir()
    folder, res = s1_grid.grid_job(
        _with_grid(load_cfg("A1")),
        tmp_path,
        split=_split(),
        split_sha="x",
        split_source="pilot-p0b-x",
    )
    assert (res["n70"], res["n60"]) == (40, 60)
    data = np.load(folder / s1_grid.TABLE)
    assert data["power_n70"].shape == (7, 3) and data["power_n60"].shape == (7, 3)
    assert data["n_values"].tolist() == [40, 60]
    assert runs.read_status(folder) == runs.DONE
    assert (
        json.loads((folder / "power_table.json").read_text("utf-8"))["table_sha256"]
        == res["table_sha256"]
    )


def test_grid_job_refuses_too_few_draws(tmp_path: Path) -> None:
    (tmp_path / "analysis").mkdir()
    with pytest.raises(StatsError, match="minimum"):
        s1_grid.grid_job(
            _with_grid(load_cfg("A1"), draws=500),
            tmp_path,
            split=_split(),
            split_sha="x",
            split_source="pilot-p0b-x",
        )
