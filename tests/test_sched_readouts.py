"""D-220 schedule readouts (a)-(d): synthetic F5 tables with a known slope and known duplicate
groups, so every number can be checked by hand (track readout-c, 2026-11-27)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vlsft import runs
from vlsft import sched_readouts as SR
from vlsft.stats.intervals import percentile_interval
from vlsft.train import load_cfg

SPE = 4  # steps per epoch
CKPTS = tuple(range(2, 21, 2))  # 10 half-epoch checkpoints: e0.5 ... e5
EPOCHS = [s / SPE for s in CKPTS]
UIDS = list(range(101, 113))  # 12 V cases
GROUP = {u: (u - 101) // 2 for u in UIDS}  # 6 duplicate groups of 2 cases
TOK = {u: 5 + u % 4 for u in UIDS}  # every group holds 13 target tokens (6+7, 8+5, ...)
NOISE = {u: 0.01 * ((u * 7) % 5 - 2) for u in UIDS}  # per-case offset, the same at every step


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def split() -> dict[int, tuple[str, int]]:
    return {u: ("V", GROUP[u]) for u in UIDS} | {u: ("R", 100 + u) for u in range(1, 9)}


def base_curve(best_epoch: float, level: float = 1.5) -> dict[int, float]:
    """A V-loss curve (per token) with a single minimum at ``best_epoch``."""
    return {0: 2.5} | {s: level + 0.02 * abs(s / SPE - best_epoch) for s in CKPTS}


def make_train(
    root: Path, arm: str, sched: str, *, seed: int = 9000, lr: float = 2e-4, n: int = 1
) -> str:
    tag = "lr2e-4" if lr == 2e-4 else "lr1e-4"
    run_id = f"pilot-train-{arm}-s{seed}-{tag}{'-const' if sched == 'constant' else ''}"
    run_id += f"-20261127-00000{n}-abcdef"
    f = root / "runs" / run_id
    f.mkdir(parents=True)
    _json(
        f / "train_meta.json",
        {
            "run_id": run_id,
            "arm": arm,
            "seed": seed,
            "phase": "pilot",
            "lr": lr,
            "sched": sched,
            "n_train": 8,
            "steps_per_epoch": SPE,
            "save_steps": 2,
            "max_steps": 20,
        },
    )
    _json(f / "train_summary.json", {"checkpoints": [f"checkpoint-{s}" for s in CKPTS]})
    runs.set_status(f, runs.DONE)
    return run_id


def make_nll(
    root: Path,
    train: str,
    rate: dict[int, dict[int, float]],
    *,
    noimg: bool = False,
    status: str = runs.DONE,
    tok_bump: int = 0,
) -> Path:
    """F5 job: per-case summed NLL = tokens x rate[step][uid]."""
    parts = train.split("-")
    name = f"pilot-nll-{parts[2]}-{parts[3]}-V{'-noimg' if noimg else ''}-{parts[-3]}"
    k = len(list((root / "runs").iterdir()))  # unique per folder made in this tree
    name += f"-{parts[-2]}{k:02d}-abcdef"
    f = root / "runs" / name
    f.mkdir()
    with (f / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        for s in (0, *CKPTS):
            for u in UIDS:
                t = TOK[u] + (tok_bump if u == UIDS[0] else 0)
                w.writerow([s, u, repr(t * rate[s][u]), t])
    meta = {"run_id": name, "parent_run": train}
    if noimg:
        meta |= {"arm_own_condition": False, "input_condition": "no_image"}
    _json(f / "run_meta.json", meta)
    _json(f / "nll_summary.json", {"slice": "V", "condition": "no_image" if noimg else "real"})
    runs.set_status(f, status)
    return f


def rates(curve: dict[int, float], shift: Any = 0.0) -> dict[int, dict[int, float]]:
    """rate[step][uid] = curve[step] + case noise + shift(step, uid) (or a constant shift)."""
    f = shift if callable(shift) else (lambda _s, _u: shift)
    return {s: {u: curve[s] + NOISE[u] + f(s, u) for u in UIDS} for s in (0, *CKPTS)}


def linear_effect(a: float, b: float):
    """The X-ray withheld adds a + b * epoch per token, the same for every case."""
    return lambda s, _u: 0.0 if s == 0 else a + b * s / SPE


def build(
    root: Path,
    *,
    eff_cos: Any,
    eff_con: Any,
    best_cos: float = 2.0,
    best_con: float = 2.0,
    con_shift: float = 0.0,
    bt_shift: tuple[float, float] = (0.0, 0.0),
    bt_best: float = 2.0,
    s8000_shift: float | None = None,
) -> dict[str, str]:
    """A fake runs tree: A1 cosine + constant (with and without image), Bt cosine + constant,
    optionally A1 cosine seed 8000. Returns the training run IDs."""
    (root / "analysis").mkdir(parents=True, exist_ok=True)
    ids = {}
    for n, (sched, best, shift, eff) in enumerate(
        (("cosine", best_cos, 0.0, eff_cos), ("constant", best_con, con_shift, eff_con)), start=1
    ):
        t = make_train(root, "A1", sched, n=n)
        r = rates(base_curve(best), shift)
        make_nll(root, t, r)
        make_nll(root, t, {s: {u: r[s][u] + eff(s, u) for u in UIDS} for s in r}, noimg=True)
        ids[f"a1_{sched}"] = t
    for n, (sched, shift) in enumerate(zip(("cosine", "constant"), bt_shift, strict=True), 3):
        t = make_train(root, "Bt", sched, n=n)
        make_nll(root, t, rates(base_curve(bt_best), shift))
        ids[f"bt_{sched}"] = t
    if s8000_shift is not None:
        t = make_train(root, "A1", "cosine", seed=8000, n=5)
        make_nll(root, t, rates(base_curve(best_cos), s8000_shift))
        ids["a1_cosine_s8000"] = t
    return ids


def job(root: Path, ids: dict[str, str]) -> tuple[Path, dict[str, Any]]:
    return SR.readout_job(
        load_cfg("A1"),
        root,
        a1_cosine=ids["a1_cosine"],
        a1_constant=ids["a1_constant"],
        bt_cosine=ids["bt_cosine"],
        bt_constant=ids["bt_constant"],
        a1_cosine_s8000=ids.get("a1_cosine_s8000"),
        split=split(),
        split_sha="0" * 64,
    )


# ----- pure functions: the fixed wording and the slope -----


def test_case_wording_covers_every_case() -> None:
    assert SR.c_case({"cosine": 1, "constant": 1}) == SR.C_BOTH_SAME
    assert SR.c_case({"cosine": -1, "constant": -1}) == SR.C_BOTH_SAME
    assert SR.c_case({"cosine": 1, "constant": -1}) == SR.C_OPPOSITE
    assert SR.c_case({"cosine": 1, "constant": 0}) == "trend seen under cosine only (one seed)"
    assert SR.c_case({"cosine": 0, "constant": -1}) == "trend seen under constant only (one seed)"
    assert SR.c_case({"cosine": 0, "constant": 0}) == SR.C_NEITHER
    # "clear" iff the interval EXCLUDES 0: an end point on 0 is not clear
    assert SR.side(0.0, 0.3) == 0 and SR.side(-0.2, 0.0) == 0
    assert SR.side(1e-9, 0.3) == 1 and SR.side(-0.2, -1e-9) == -1


def test_epoch_pick_cells() -> None:
    assert SR.pick_cell(2.0, 2.5, 2.0)["wording"].startswith("No sign of schedule sensitivity")
    assert SR.pick_cell(2.5, 3.5, 2.0)["wording"].startswith("A1's pick is schedule-sensitive")
    assert SR.pick_cell(3.0, 3.5, 2.0)["wording"].startswith("The arms pick different epochs")
    assert SR.pick_cell(3.0, 1.5, 2.0)["wording"].startswith("The Bt-vs-A1 epoch difference")


def test_ols_slope_matches_polyfit() -> None:
    y = np.array([[0.1, 0.3, 0.2, 0.6, 0.5], [1.0, 0.8, 0.9, 0.4, 0.2]])
    x = [0.5, 1.0, 1.5, 2.0, 2.5]
    assert np.allclose(SR.ols_slope(y, x), [np.polyfit(x, row, 1)[0] for row in y])


# ----- (c) on the job -----


def test_known_slope_noise_free_gives_a_point_interval(tmp_path: Path) -> None:
    """Every case gets +0.05 + 0.02 x epoch without the image (cosine) and +0.05 - 0.01 x epoch
    (constant). The effect is then exactly that line at every checkpoint in every resample, so the
    slope is 0.02 / -0.01 with a zero-width interval: both clear, opposite signs."""
    ids = build(tmp_path, eff_cos=linear_effect(0.05, 0.02), eff_con=linear_effect(0.05, -0.01))
    folder, res = job(tmp_path, ids)
    c = res["c_image_effect"]
    for s, b in (("cosine", 0.02), ("constant", -0.01)):
        sl = c[s]["slope_per_epoch"]
        assert sl["point"] == pytest.approx(b, abs=1e-12)
        assert sl["low"] == pytest.approx(b, abs=1e-12) and sl["high"] == pytest.approx(
            b, abs=1e-12
        )
        assert sl["clear"]
        for e, x in c[s]["effect_by_epoch"].items():
            assert x == pytest.approx(0.05 + b * float(e), abs=1e-12)
        # best epoch 2 (with-image curve), effect there 0.05 + 2b > 0
        assert c[s]["best_epoch"] == 2.0
        assert c[s]["effect_at_best"] == pytest.approx(0.05 + 2 * b, abs=1e-12)
        assert c[s]["sign_at_best"].startswith("positive")
    assert c["case"] == "trend is schedule-dependent (one seed)"
    # the files
    assert runs.read_status(folder) == runs.DONE
    rows = list(csv.DictReader((folder / "image_effect.csv").open(encoding="utf-8")))
    assert len(rows) == 20 and rows[0]["sched"] == "cosine" and rows[0]["epoch"] == "0.5"
    assert float(rows[0]["image_effect"]) == pytest.approx(0.05 + 0.02 * 0.5, abs=1e-12)
    sources = (folder / "SOURCES").read_text(encoding="utf-8").split()
    assert len(sources) == 4 + 6  # 4 training runs, 4 own F5 jobs, 2 no-image F5 jobs
    assert json.loads((folder / "seed_uses.json").read_text("utf-8")) == {
        "bootstrap": ["sched_readouts"]
    }
    assert "trend is schedule-dependent (one seed)" in (folder / "readouts.txt").read_text("utf-8")
    # every file the job writes travels to the results repo (scripts/push_results.sh allow-list)
    from test_prepare_data import _would_push

    names = sorted(p.name for p in folder.iterdir())
    assert {"readouts.json", "readouts.txt", "image_effect.csv"} <= set(names)
    assert [n for n in names if not _would_push(n)] == []


def test_group_trends_that_cancel_are_not_clear_and_match_a_brute_force_bootstrap(
    tmp_path: Path,
) -> None:
    """Groups 0, 2, 4 gain +0.03 x (epoch - 2.75) without the image, groups 1, 3, 5 lose it.
    Every group holds 13 tokens, so the full-sample slope is exactly 0; a resample tilts it
    toward whichever half it drew more of, so the interval straddles 0 -> "not clear".
    The interval is recomputed by brute force: expand each resample's drawn GROUPS into their
    cases, take ratio-of-sums losses per checkpoint, the effect, then np.polyfit's slope."""

    def tilt(s: int, u: int) -> float:
        return 0.0 if s == 0 else 0.1 + (1 if GROUP[u] % 2 == 0 else -1) * 0.03 * (s / SPE - 2.75)

    def tilt2(s: int, u: int) -> float:  # the same pattern, half the size
        return 0.5 * tilt(s, u)

    ids = build(tmp_path, eff_cos=tilt, eff_con=tilt2)
    _, res = job(tmp_path, ids)
    c = res["c_image_effect"]
    sl = c["cosine"]["slope_per_epoch"]
    assert sl["point"] == pytest.approx(0.0, abs=1e-12)
    assert sl["low"] < 0 < sl["high"] and not sl["clear"]
    assert res["n_groups"] == 6 and res["n_val_cases"] == 12

    # brute force on the same stream: the draw is the first thing taken from it
    from vlsft import seeds

    rng = seeds.stream(load_cfg("A1"), "bootstrap", "sched_readouts")
    idx = rng.integers(0, 6, (2000, 6))
    labels = sorted(set(GROUP.values()))
    w = np.array([TOK[u] for u in UIDS], dtype=float)
    r_img = rates(base_curve(2.0))
    r_ni = {s: {u: r_img[s][u] + tilt(s, u) for u in UIDS} for s in r_img}
    slopes = []
    for row in idx:
        cases = [u for g in row for u in UIDS if GROUP[u] == labels[g]]
        tw = sum(TOK[u] for u in cases)
        eff = [sum(TOK[u] * (r_ni[s][u] - r_img[s][u]) for u in cases) / tw for s in CKPTS]
        slopes.append(np.polyfit(EPOCHS, eff, 1)[0])
    lo, hi = percentile_interval(np.array(slopes), 0.95)
    assert sl["low"] == pytest.approx(lo, abs=1e-12) and sl["high"] == pytest.approx(hi, abs=1e-12)
    assert w.sum() == 78  # 6 groups x 13 tokens
    assert c["constant"]["slope_per_epoch"]["point"] == pytest.approx(0.0, abs=1e-12)
    assert not c["constant"]["slope_per_epoch"]["clear"]
    assert c["case"] == SR.C_NEITHER == "no clear trend under either schedule (one seed)"


# ----- (b), (d) and the epoch picks -----


def test_b_d_and_picks(tmp_path: Path) -> None:
    """Constant's with-image loss is +0.01 per token in every case -> cosine - constant = -0.01
    exactly. Seed 8000 sits 0.004 above seed 9000 -> gap 0.004 < 0.01 -> clearly different
    (cosine better: nothing to raise). Bt: cosine +0.02 above A1, constant 0.03 below ->
    A1 - Bt = -0.02 and +0.03, opposite sides -> schedule-fragile. Picks: A1 cosine e2,
    constant e3, Bt e2 -> 'A1's pick is schedule-sensitive'."""
    ids = build(
        tmp_path,
        eff_cos=linear_effect(0.05, 0.0),
        eff_con=linear_effect(0.05, 0.0),
        best_con=3.0,
        con_shift=0.01,
        bt_shift=(0.02, -0.02),
        s8000_shift=0.004,
    )
    _, res = job(tmp_path, ids)
    a = res["a_best_epoch"]
    assert [a[k]["epoch"] for k in ("A1 cosine", "A1 constant", "Bt cosine", "Bt constant")] == [
        2.0,
        3.0,
        2.0,
        2.0,
    ]
    b = res["b_cosine_minus_constant"]
    iv = b["cosine_minus_constant"]
    assert iv["point"] == pytest.approx(-0.01, abs=1e-12)
    assert iv["low"] == pytest.approx(-0.01, abs=1e-12) and iv["high"] == pytest.approx(-0.01)
    assert b["seed_gap"] == pytest.approx(0.004, abs=1e-12)
    assert b["clearly_different"] and b["label"] == "clearly different"
    assert "raise_with_user" not in b
    d = res["d_a1_minus_bt"]
    assert d["cosine"]["point"] == pytest.approx(-0.02, abs=1e-12)
    # A1 constant best = 1.5 + 0.01 (at e3); Bt constant best = 1.5 - 0.02 (at e2)
    assert d["constant"]["point"] == pytest.approx(0.03, abs=1e-12)
    assert d["schedule_fragile"]
    assert res["epoch_picks"]["wording"].startswith("A1's pick is schedule-sensitive")


def test_b_without_seed8000_is_case_noise_only_and_constant_win_is_raised(tmp_path: Path) -> None:
    ids = build(
        tmp_path,
        eff_cos=linear_effect(0.05, 0.0),
        eff_con=linear_effect(0.05, 0.0),
        con_shift=-0.01,
    )
    _, res = job(tmp_path, ids)
    b = res["b_cosine_minus_constant"]
    assert b["seed_gap"] is None and b["label"].startswith("case noise only")
    assert b["interval_excludes_0"]
    ids2 = build(
        tmp_path / "x",
        eff_cos=linear_effect(0.05, 0.0),
        eff_con=linear_effect(0.05, 0.0),
        con_shift=-0.01,
        s8000_shift=0.001,
    )
    _, res2 = job(tmp_path / "x", ids2)
    assert res2["b_cosine_minus_constant"]["raise_with_user"].startswith("clearly different")
    assert not res2["d_a1_minus_bt"]["schedule_fragile"]


# ----- refusals -----


def test_refuses_missing_no_image_f5(tmp_path: Path) -> None:
    ids = build(tmp_path, eff_cos=linear_effect(0.1, 0.0), eff_con=linear_effect(0.1, 0.0))
    for f in (tmp_path / "runs").glob("pilot-nll-A1-*-noimg-*"):
        if json.loads((f / "run_meta.json").read_text("utf-8"))["parent_run"] == ids["a1_constant"]:
            runs.set_status(f, "failed: boom")
    with pytest.raises(SR.ReadoutError, match=r"no_image.*0 finished V F5 jobs"):
        job(tmp_path, ids)


def test_refuses_running_f5_and_token_mismatch(tmp_path: Path) -> None:
    ids = build(tmp_path, eff_cos=linear_effect(0.1, 0.0), eff_con=linear_effect(0.1, 0.0))
    extra = make_nll(
        tmp_path, ids["a1_cosine"], rates(base_curve(2.0)), noimg=True, status=runs.RUNNING
    )
    with pytest.raises(SR.ReadoutError, match="still running"):
        job(tmp_path, ids)
    runs.set_status(extra, "failed: killed")  # a failed extra job is skipped, not counted
    job(tmp_path, ids)

    other = tmp_path / "t"
    ids2 = build(other, eff_cos=linear_effect(0.1, 0.0), eff_con=linear_effect(0.1, 0.0))
    for f in (other / "runs").glob("pilot-nll-A1-*-noimg-*"):
        runs.set_status(f, "failed: replaced")
    make_nll(other, ids2["a1_cosine"], rates(base_curve(2.0)), noimg=True, tok_bump=1)
    make_nll(other, ids2["a1_constant"], rates(base_curve(2.0)), noimg=True)
    with pytest.raises(SR.ReadoutError, match="target tokens differ"):
        job(other, ids2)


def test_refuses_a_constant_run_at_another_lr_or_swapped_ids(tmp_path: Path) -> None:
    ids = build(tmp_path, eff_cos=linear_effect(0.1, 0.0), eff_con=linear_effect(0.1, 0.0))
    with pytest.raises(SR.ReadoutError, match="sched is 'constant', expected 'cosine'"):
        job(tmp_path, ids | {"a1_cosine": ids["a1_constant"]})
    t = make_train(tmp_path, "A1", "constant", lr=1e-4, n=7)
    make_nll(tmp_path, t, rates(base_curve(2.0)))
    make_nll(tmp_path, t, rates(base_curve(2.0), 0.1), noimg=True)
    with pytest.raises(SR.ReadoutError, match=r"lr is 0\.0001, expected 0\.0002"):
        job(tmp_path, ids | {"a1_constant": t})
    with pytest.raises(SR.ReadoutError, match="no such training run"):
        job(tmp_path, ids | {"bt_cosine": "pilot-train-Bt-s9000-nope"})
