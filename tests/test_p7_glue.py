"""P7 glue (track p7-glue): the LR-check analysis job, the D-113 monitor job and the D-071
same-seed-twice check.

Light tests build synthetic run folders (no torch). The ``train_env`` tests run the monitor and
the same-seed check on the tiny Qwen2.5-VL on the CPU (CI and server only).
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vlsft import p7, runs, ssd
from vlsft.train import load_cfg, lr_tag

GRID = (5.0e-5, 1.0e-4, 2.0e-4)
SPE = 4  # steps per epoch
CKPTS = (2, 4, 6, 8)  # half epochs: 0.5, 1, 1.5, 2
UIDS = list(range(101, 113))  # 12 V cases
GROUP = {u: (u - 101) // 2 for u in UIDS}  # 6 duplicate groups of 2


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def make_split() -> dict[int, tuple[str, int]]:
    out = {u: ("V", GROUP[u]) for u in UIDS}
    out |= {u: ("R", 100 + u) for u in range(1, 9)}
    return out


def make_train(
    root: Path,
    lr: float,
    *,
    n: int,
    losses: list[float] | None = None,
    grad_norms: list[float] | None = None,
    status: str = runs.DONE,
    sched: str = "cosine",
    seed: int = 9000,
) -> Path:
    run_id = f"pilot-train-Bt-s{seed}-{lr_tag(lr)}-20261125-00000{n}-abcdef"
    folder = root / "runs" / run_id
    folder.mkdir(parents=True)
    _write_json(
        folder / "train_meta.json",
        {
            "run_id": run_id,
            "arm": "Bt",
            "seed": seed,
            "phase": "pilot",
            "variant": lr_tag(lr),
            "stage": "pilot",
            "pilot": True,
            "lr": lr,
            "sched": sched,
            "n_train": 8,
            "steps_per_epoch": SPE,
            "save_steps": 2,
            "max_steps": 8,
        },
    )
    _write_json(folder / "train_summary.json", {"checkpoints": [f"checkpoint-{s}" for s in CKPTS]})
    losses = losses or [2.0 - 0.1 * i for i in range(8)]
    grad_norms = grad_norms or [0.5] * len(losses)
    with (folder / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for i, (x, g) in enumerate(zip(losses, grad_norms, strict=True), start=1):
            rec = {"step": i, "epoch": i / SPE, "loss": x, "grad_norm": g, "learning_rate": lr}
            fh.write(json.dumps({**rec, "target_tokens": 40}) + "\n")
        fh.write(json.dumps({"step": 8, "epoch": 2.0, "train_loss": 1.5}) + "\n")
    resolved = {
        "sched": {"warmup_steps": {"value": 0, "status": "decided"}},
        "optim": {"max_grad_norm": {"value": 1.0, "status": "candidate"}},
    }
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    runs.set_status(folder, status)
    return folder


def make_nll(
    root: Path,
    train: Path,
    curve: dict[int, float],
    *,
    rng: random.Random,
    tok_bump: int = 0,
    status: str = runs.DONE,
    steps: tuple[int, ...] = (0, *CKPTS),
) -> Path:
    """Per-case NLL = tokens x (curve[step] + small case noise); rows shuffled."""
    stamp = train.name.split("-")[-2]
    folder = (
        root
        / "runs"
        / f"pilot-nll-Bt-s9000-V-{train.name.split('-')[4]}-20261125-1{stamp[1:]}-abcdef"
    )
    folder.mkdir()
    noise = {u: 0.02 * ((u * 7) % 5 - 2) for u in UIDS}
    rows = []
    for s in steps:
        for u in UIDS:
            tok = 5 + u % 4 + (tok_bump if u == UIDS[0] else 0)
            rows.append([s, u, repr(tok * (curve[s] + noise[u])), tok])
    rng.shuffle(rows)
    with (folder / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        w.writerows(rows)
    _write_json(folder / "run_meta.json", {"run_id": folder.name, "parent_run": train.name})
    _write_json(folder / "nll_summary.json", {"slice": "V"})
    runs.set_status(folder, status)
    return folder


def curve(e05: float, e1: float, e15: float, e2: float, base: float = 2.0) -> dict[int, float]:
    return {0: base, 2: e05, 4: e1, 6: e15, 8: e2}


def setup_three(
    root: Path, curves: dict[float, dict[int, float]], train_kw: dict | None = None
) -> None:
    train_kw = train_kw or {}
    (root / "analysis").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for i, lr in enumerate(GRID, start=1):
        t = make_train(root, lr, n=i, **train_kw.get(lr, {}))
        make_nll(root, t, curves[lr], rng=rng)


def run_job(root: Path, **kw: Any) -> tuple[Path, dict[str, Any]]:
    return p7.p7_job(
        load_cfg("Bt"),
        root,
        arm="Bt",
        sched="cosine",
        seed=9000,
        phase="pilot",
        split=make_split(),
        split_sha="0" * 64,
        **kw,
    )


# ----- D-067 flags -----

FLAG_KW = {
    "ma_window": 20,
    "rise_run": 20,
    "strict": True,
    "window_after_warmup": True,
    "clip_share": 0.5,
    "spike_sd": 3.2,
    "spike_window": 50,
    "spike_min_deviations": 2,
    "spike_max_gap": 9,
}


def _recs(losses: list[float], norms: list[float] | None = None) -> list[dict[str, Any]]:
    norms = norms or [0.5] * len(losses)
    return [
        {"step": i, "loss": x, "grad_norm": g}
        for i, (x, g) in enumerate(zip(losses, norms, strict=True), start=1)
    ]


def test_flags_quiet_on_a_falling_loss() -> None:
    flags, d = p7.flags_from_log(
        _recs([3.0 - 0.01 * i for i in range(200)]), warmup_steps=25, max_grad_norm=1.0, **FLAG_KW
    )
    assert flags == frozenset() and d["rising_ma_longest_run"] == 0 and d["clipped_share"] == 0


def test_rising_ma_needs_twenty_rises_in_a_row_after_warmup() -> None:
    down = [2.0] * 60  # flat: equal averages are not "rising" (strict)
    up19 = [2.0 + 0.01 * i for i in range(1, 20)]  # 19 rising averages: no flag
    flags, d = p7.flags_from_log(_recs(down + up19), warmup_steps=25, max_grad_norm=1.0, **FLAG_KW)
    assert "rising_ma" not in flags and d["rising_ma_longest_run"] == 19
    up20 = [*up19, up19[-1] + 0.01]
    flags, d = p7.flags_from_log(_recs(down + up20), warmup_steps=25, max_grad_norm=1.0, **FLAG_KW)
    assert "rising_ma" in flags and d["rising_ma_longest_run"] == 20
    # the same rise inside warm-up is ignored
    flags, _ = p7.flags_from_log(_recs(down + up20), warmup_steps=200, max_grad_norm=1.0, **FLAG_KW)
    assert "rising_ma" not in flags


def test_strict_rise_ignores_flat_logged_losses() -> None:
    losses = [2.0] * 80
    strict, _ = p7.flags_from_log(_recs(losses), warmup_steps=0, max_grad_norm=1.0, **FLAG_KW)
    loose, _ = p7.flags_from_log(
        _recs(losses), warmup_steps=0, max_grad_norm=1.0, **{**FLAG_KW, "strict": False}
    )
    assert "rising_ma" not in strict and "rising_ma" in loose


def test_nan_clip_and_spike_flags() -> None:
    losses = [2.0 + 0.01 * ((i * 7) % 3) for i in range(60)]
    losses[50] = 9.0  # one deviation: printed, but not a spike event (D-207)
    norms = [2.0] * 40 + [0.5] * 20  # 40/60 clipped
    kw = {**FLAG_KW, "spike_window": 20}
    flags, d = p7.flags_from_log(_recs(losses, norms), warmup_steps=5, max_grad_norm=1.0, **kw)
    assert "clip_gt_50" in flags and "spike" not in flags and "nan_inf" not in flags
    assert d["spike_deviation_steps"] == [51] and d["n_spike_events"] == 0
    assert d["clipped_share"] == pytest.approx(40 / 60)
    losses[55] = 9.5  # a second deviation 5 steps later: one spike event at its first step
    flags, d = p7.flags_from_log(_recs(losses, norms), warmup_steps=5, max_grad_norm=1.0, **kw)
    assert "spike" in flags and d["spike_event_steps"] == [51]
    losses[10] = float("nan")
    flags, d = p7.flags_from_log(_recs(losses), warmup_steps=5, max_grad_norm=1.0, **kw)
    assert "nan_inf" in flags and d["nan_inf_steps"] == [11]


def test_spike_cluster_rule() -> None:
    """D-207: deviations at most 9 steps apart chain; a cluster needs 2; 10 apart don't chain."""
    rng = np.random.default_rng(3)
    base = list(2.0 + 0.05 * rng.standard_normal(200))
    for k in (120, 130):  # 10 steps apart: two lone deviations, no event
        base[k] = 4.0
    ev, devs = p7.spike_events(
        _recs(base), warmup_steps=0, spike_sd=3.2, spike_window=50, min_deviations=2, max_gap=9
    )
    assert ev == [] and {121, 131} <= set(devs)
    base[131] = 4.0  # step 132 chains with 131 (1 apart); 121 stays alone (10 apart)
    ev, _ = p7.spike_events(
        _recs(base), warmup_steps=0, spike_sd=3.2, spike_window=50, min_deviations=2, max_gap=9
    )
    assert ev == [131]


def _old_rising(recs, *, warmup_steps, ma_window, strict, window_after_warmup):
    """The pre-D-206 code (two np.convolve averages), kept as the test oracle."""
    keep = [r for r in recs if r["step"] > warmup_steps] if window_after_warmup else list(recs)
    loss = np.array([float(r["loss"]) for r in keep], dtype=float)
    steps = [r["step"] for r in keep]
    best_run, run_len = 0, 0
    if loss.size >= ma_window + 1:
        ma = np.convolve(loss, np.ones(ma_window) / ma_window, mode="valid")
        for k in range(1, ma.size):
            step = steps[k + ma_window - 1]
            up = ma[k] > ma[k - 1] if strict else ma[k] >= ma[k - 1]
            run_len = run_len + 1 if (up and step > warmup_steps) else 0
            best_run = max(best_run, run_len)
    return best_run


def test_tie_fix_matches_the_old_rule_off_ties() -> None:
    """D-206: same answer as the convolve rule on data without ties, both window settings."""
    rng = np.random.default_rng(11)
    for _ in range(30):
        walk = np.cumsum(rng.standard_normal(300) * 0.01) + 2.0  # no exact ties
        recs = _recs([float(x) for x in walk])
        for strict in (True, False):
            for after in (True, False):
                kw = {"warmup_steps": 25, "ma_window": 20, "strict": strict}
                new, _ = p7.rising_run(recs, window_after_warmup=after, **kw)
                assert new == _old_rising(recs, window_after_warmup=after, **kw)


def test_tie_fix_is_exact_on_ties() -> None:
    """D-206: an exact tie of logged (rounded) losses is never a strict rise."""
    up = [round(2.0 + 0.0001 * i, 4) for i in range(60)]
    tie = [*up[:40], up[20], *up[41:]]  # step 41 equals the loss 20 steps before it
    tie[40] = tie[20]
    strict, _ = p7.rising_run(
        _recs(tie), warmup_steps=0, ma_window=20, strict=True, window_after_warmup=True
    )
    loose, _ = p7.rising_run(
        _recs(tie), warmup_steps=0, ma_window=20, strict=False, window_after_warmup=True
    )
    assert strict < loose
    _, d = p7.flags_from_log(_recs(tie), warmup_steps=0, max_grad_norm=1.0, **FLAG_KW)
    assert set(d["rising_ma_readings"]) == {
        f"strict={a},after_warmup={b}" for a in (True, False) for b in (True, False)
    }


def test_burst_readout_reports_the_largest_post_warmup_norm_and_val_peaks() -> None:
    """D-226: report-only. Warm-up steps are ignored; groups appear when D-213 logged them;
    a val-loss checkpoint above both neighbours is listed (step 0 is the first one's left
    neighbour); the last checkpoint is never listed."""
    norms = [50.0] * 5 + [2.0] * 40 + [9.0] + [2.0] * 14  # 50.0 only inside warm-up
    recs = _recs([1.0] * 60, norms)
    recs[45]["grad_norm_lora"], recs[45]["grad_norm_merger"] = 8.5, 3.0  # step 46
    recs[10]["grad_norm_lora"] = 1.0
    b = p7.burst_readout(
        recs,
        warmup_steps=5,
        epochs=[0.5, 1.0, 1.5, 2.0, 2.5],
        losses=[1.2, 1.0, 1.1, 0.9, 1.3],
        step0_loss=2.0,
    )
    assert b["max_post_warmup_grad_norm"] == 9.0 and b["max_post_warmup_grad_norm_step"] == 46
    assert b["median_post_warmup_grad_norm"] == 2.0 and b["max_over_median"] == 4.5
    assert b["max_post_warmup_grad_norm_lora"] == 8.5
    assert b["max_post_warmup_grad_norm_merger"] == 3.0
    assert b["val_loss_local_peaks"] == [{"epoch": 1.5, "loss": 1.1}]  # 2.5 is last: never
    line = p7._burst_line(b)
    assert "9 at step 46 (4.5x median 2)" in line and "lora 8.5, merger 3" in line
    assert "e1.5 (1.1000)" in line
    nogroups = p7.burst_readout(
        _recs([1.0] * 10), warmup_steps=0, epochs=[1.0, 2.0], losses=[1.5, 1.0], step0_loss=2.0
    )
    assert "max_post_warmup_grad_norm_lora" not in nogroups
    assert nogroups["val_loss_local_peaks"] == []
    assert "val-loss peaks: none" in p7._burst_line(nogroups)


def test_flag_settings_come_from_the_config() -> None:
    s = p7.flag_settings(load_cfg("Bt"))
    assert s == FLAG_KW  # D-067 values with the D-206 / D-207 readings


# ----- the analysis job -----


def test_clear_winner_is_chosen_with_groups_and_sources(tmp_path: Path) -> None:
    setup_three(
        tmp_path,
        {
            5.0e-5: curve(1.9, 1.8, 1.75, 1.7),
            1.0e-4: curve(1.7, 1.5, 1.45, 1.4),
            2.0e-4: curve(1.3, 1.0, 0.9, 0.95),
        },
    )
    folder, res = run_job(tmp_path)
    assert res["outcome"] == "decided" and res["chosen_lr"] == 2.0e-4
    assert res["reason"] == "rule6_winner" and res["extend_edge"] == 4.0e-4  # edge rule
    assert res["lowest_val_loss_lr"] == 2.0e-4  # D-087's seed-8000 LR
    assert res["resample_unit"] == "duplicate_group" and res["n_groups"] == 6
    assert res["best"]["0.0002"]["epoch"] == 1.5
    assert res["final"] is False and res["seed_leg"]["state"] == "none"  # no seed leg yet
    assert all(v != "fail" for r in res["per_lr"] for v in r["fault_checks"].values())
    assert all("val_loss_local_peaks" in r["burst"] for r in res["per_lr"])  # D-226
    assert res["chosen_lr"] == 2.0e-4  # the readout never moves the choice
    assert "burst readout (D-226, report-only)" in p7.box(res)
    sources = (folder / "SOURCES").read_text("utf-8").split()
    assert len(sources) == 6 and all(s.startswith("pilot-") for s in sources)
    assert runs.read_status(folder) == runs.DONE
    on_disk = json.loads((folder / "p7_result.json").read_text("utf-8"))
    assert on_disk["chosen_lr"] == 2.0e-4
    rows = list(csv.DictReader((folder / "p7_curves.csv").open(encoding="utf-8")))
    assert len(rows) == 3 * 5
    assert folder.name.startswith("pilot-p7btcos-")
    assert (folder / "config.resolved.yaml").is_file() and (folder / "keys_read.json").is_file()


def test_all_tied_keeps_the_default(tmp_path: Path) -> None:
    c = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, dict.fromkeys(GRID, c))
    _, res = run_job(tmp_path)
    assert (res["outcome"], res["chosen_lr"], res["reason"]) == ("decided", 1.0e-4, "default")
    assert any("no seed gap" in n for n in res["notes"])


def test_no_learning_default_between_learning_values_stops(tmp_path: Path) -> None:
    """D-201: 1e-4 fails 'no learning' while 5e-5 and 2e-4 learn -> stop, exit 4."""
    flat = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, {5.0e-5: flat, 1.0e-4: curve(2.1, 2.05, 2.0, 1.9), 2.0e-4: flat})
    folder, res = run_job(tmp_path)
    assert res["outcome"] == "stop" and res["stop"]["lr"] == 1.0e-4
    assert runs.read_status(folder) == runs.DONE  # the job ran; the rule stopped
    assert "chosen_lr" not in res and p7.EXIT["stop"] == 4
    assert res["per_lr"][1]["best_loss"] == pytest.approx(1.9, abs=0.05)


def test_no_learning_rerun_reproduced_becomes_a_veto(tmp_path: Path) -> None:
    """D-201 exit 3: the first run is named; the re-run failed again -> lowest val loss."""
    flat = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, {5.0e-5: flat, 1.0e-4: curve(2.1, 2.05, 2.0, 1.9), 2.0e-4: flat})
    first = next(
        f.name
        for f in (tmp_path / "runs").iterdir()
        if "-lr1e-4-" in f.name and "-train-" in f.name
    )
    t = make_train(tmp_path, 1.0e-4, n=7)
    make_nll(tmp_path, t, curve(2.1, 2.05, 2.0, 1.9), rng=random.Random(3))
    _, res = run_job(tmp_path, nolearn_rerun=[first])
    assert res["outcome"] == "decided" and res["reason"] == "g1_argmin"
    assert res["chosen_lr"] == 5.0e-5 and any("reproduced" in n for n in res["notes"])
    with pytest.raises(p7.P7Error, match="did not fail"):
        run_job(
            tmp_path,
            nolearn_rerun=[
                next(
                    f.name
                    for f in (tmp_path / "runs").iterdir()
                    if "-lr5e-5-" in f.name and "-train-" in f.name
                )
            ],
        )


def test_training_loss_check_is_report_only() -> None:
    """D-216: a failed 'training loss fell' check is printed but never stops P7."""
    row = {
        "lr": 2.0e-4,
        "fault_checks": {"train_loss_fell_epoch1": "fail", "weights_moved": "pass"},
    }
    assert p7.stopping_faults([(9000, [row])]) == []
    row["fault_checks"]["weights_moved"] = "fail"
    assert p7.stopping_faults([(9000, [row])]) == ["seed 9000 lr 0.0002 weights_moved"]


def test_fault_check_failure_is_a_bug(tmp_path: Path) -> None:
    """D-201: an adapter that never moved gives exactly the step-0 val loss -> fault, exit 3."""
    setup_three(
        tmp_path,
        {
            5.0e-5: curve(2.0, 2.0, 2.0, 2.0),  # identical to the base at every checkpoint
            1.0e-4: curve(1.7, 1.5, 1.45, 1.4),
            2.0e-4: curve(1.3, 1.0, 0.9, 0.95),
        },
    )
    _, res = run_job(tmp_path)
    assert res["outcome"] == "bug" and "weights_moved" in res["bug"]
    assert res["per_lr"][0]["fault_checks"]["weights_moved"] == "fail"
    assert res["per_lr"][0]["fault_checks"]["train_loss_fell_epoch1"] == "not checked"


def test_every_lr_vetoed_is_a_bug(tmp_path: Path) -> None:
    bad = curve(2.2, 2.1, 2.0, 1.9)
    setup_three(tmp_path, dict.fromkeys(GRID, bad))
    _, res = run_job(tmp_path)
    assert res["outcome"] == "bug" and "every LR value was vetoed" in res["bug"]
    assert p7.EXIT[res["outcome"]] == 3


def test_nan_run_is_vetoed_from_its_training_log(tmp_path: Path) -> None:
    losses = [2.0 - 0.1 * i for i in range(8)]
    losses[3] = float("nan")
    setup_three(
        tmp_path,
        {
            5.0e-5: curve(1.9, 1.8, 1.75, 1.7),
            1.0e-4: curve(1.7, 1.5, 1.45, 1.4),
            2.0e-4: curve(1.3, 1.0, 0.9, 0.95),
        },
        train_kw={2.0e-4: {"losses": losses}},
    )
    _, res = run_job(tmp_path)
    assert res["vetoed"] == {"0.0002": "nan_inf"} and res["chosen_lr"] == 1.0e-4
    assert res["lowest_val_loss_lr"] == 1.0e-4  # a vetoed LR is never the seed-8000 LR
    assert res["per_lr"][2]["flags"] == ["nan_inf"]


def _seed8000(root: Path, lr: float, c: dict[int, float], n: int, **kw: Any) -> Path:
    t = make_train(root, lr, n=n, seed=8000, **kw)
    make_nll(root, t, c, rng=random.Random(n))
    return t


WIN = {
    5.0e-5: curve(1.9, 1.8, 1.75, 1.7),
    1.0e-4: curve(1.7, 1.5, 1.45, 1.4),
    2.0e-4: curve(1.3, 1.0, 0.9, 0.95),
}


def test_seed_leg_gap_makes_the_result_final(tmp_path: Path) -> None:
    """D-205/D-208: the gap at the lowest-val-loss LR; FINAL needs the seed leg."""
    setup_three(tmp_path, WIN)
    _seed8000(tmp_path, 2.0e-4, curve(1.3, 1.02, 0.92, 0.97), n=5)
    _, res = run_job(tmp_path, with_seed_gap=True)
    leg = res["seed_leg"]
    assert leg["state"] == "gap" and leg["seed_gap"] == pytest.approx(0.02, abs=1e-6)
    assert res["outcome"] == "decided" and res["chosen_lr"] == 2.0e-4
    assert res["final"] is (not res["open_keys"])
    assert res["comparisons"]["0.0001 vs 0.0002"]["seed_gap"] == pytest.approx(0.02, abs=1e-6)


def test_seed_leg_missing_run_names_it(tmp_path: Path) -> None:
    setup_three(tmp_path, WIN)
    _, res = run_job(tmp_path, with_seed_gap=True)
    assert res["outcome"] == "needs_run" and res["needs_run"]["lr"] == 2.0e-4
    assert p7.EXIT["needs_run"] == 5 and res["final"] is False


def test_seed8000_nan_vetoes_that_lr_and_asks_for_one_repeat(tmp_path: Path) -> None:
    """D-205: a NaN seed-8000 run takes its LR out; the repeat runs at the next lowest LR; a
    second failure leaves case noise only."""
    setup_three(tmp_path, WIN)
    nan = [2.0 - 0.1 * i for i in range(8)]
    nan[2] = float("nan")
    _seed8000(tmp_path, 2.0e-4, WIN[2.0e-4], n=5, losses=nan)
    first, res = run_job(tmp_path, with_seed_gap=True)
    assert res["outcome"] == "needs_run" and res["needs_run"]["lr"] == 1.0e-4
    first.rename(first.with_name(first.name + "-first"))  # two jobs in one second share an ID
    _seed8000(tmp_path, 1.0e-4, WIN[1.0e-4], n=6, losses=list(nan))
    _, res = run_job(tmp_path, with_seed_gap=True)
    leg = res["seed_leg"]
    assert leg["state"] == "case_noise_fallback" and leg["seed_gap"] is None
    assert leg["extra_vetoes"] == {"0.0002": "nan_inf_seed8000", "0.0001": "nan_inf_seed8000"}
    assert res["outcome"] == "decided" and res["chosen_lr"] == 5.0e-5  # lone original survivor
    assert any("second seed-8000 failure" in n for n in leg["notes"])


def test_no_learning_stop_comes_before_the_seed_leg(tmp_path: Path) -> None:
    """Review F3 / D-201: the seed-9000 bug signature stops before any seed-8000 run is asked."""
    flat = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, {5.0e-5: flat, 1.0e-4: curve(2.1, 2.05, 2.0, 1.9), 2.0e-4: flat})
    _, res = run_job(tmp_path, with_seed_gap=True)
    assert res["outcome"] == "stop" and res["stop"]["lr"] == 1.0e-4


def test_seed8000_failure_at_the_edge_value_vetoes_it(tmp_path: Path) -> None:
    """Review F1 / D-205: a NaN seed-8000 run at the extension value takes that value out (no
    repeat); the original-grid choice stands."""
    setup_three(tmp_path, WIN)
    t = make_train(tmp_path, 4.0e-4, n=4)
    make_nll(tmp_path, t, curve(1.0, 0.7, 0.6, 0.65), rng=random.Random(4))
    _seed8000(tmp_path, 2.0e-4, curve(1.3, 1.02, 0.92, 0.97), n=5)
    nan = [2.0 - 0.1 * i for i in range(8)]
    nan[2] = float("nan")
    _seed8000(tmp_path, 4.0e-4, curve(1.0, 0.7, 0.6, 0.65), n=6, losses=nan)
    _, res = run_job(tmp_path, with_seed_gap=True, edge_labels={4.0e-4: "this_check"})
    assert res["seed_leg"]["extra_vetoes"] == {"0.0004": "nan_inf_seed8000"}
    assert res["outcome"] == "decided" and res["chosen_lr"] == 2.0e-4
    assert res["extend_edge"] is None  # 4e-4 already ran


def test_seed8000_at_the_edge_value_is_required_and_no_learning_there_stops(
    tmp_path: Path,
) -> None:
    """D-087/D-205: the edge value is the lowest-loss LR -> its seed-8000 run is required; a
    no-learning failure there (seed 9000 learned) stops (D-201)."""
    setup_three(tmp_path, WIN)
    t = make_train(tmp_path, 4.0e-4, n=4)
    make_nll(tmp_path, t, curve(1.0, 0.7, 0.6, 0.65), rng=random.Random(4))
    _seed8000(tmp_path, 2.0e-4, curve(1.3, 1.02, 0.92, 0.97), n=5)
    first, res = run_job(tmp_path, with_seed_gap=True, edge_labels={4.0e-4: "this_check"})
    assert res["outcome"] == "needs_run" and res["needs_run"]["lr"] == 4.0e-4
    first.rename(first.with_name(first.name + "-first"))
    _seed8000(tmp_path, 4.0e-4, curve(2.1, 2.05, 2.0, 1.9), n=6)
    _, res = run_job(tmp_path, with_seed_gap=True, edge_labels={4.0e-4: "this_check"})
    assert res["outcome"] == "stop" and res["stop"]["lr"] == 4.0e-4


def test_seed8000_no_learning_stops(tmp_path: Path) -> None:
    setup_three(tmp_path, WIN)
    _seed8000(tmp_path, 2.0e-4, curve(2.1, 2.05, 2.0, 1.9), n=5)
    _, res = run_job(tmp_path, with_seed_gap=True)
    assert res["outcome"] == "stop" and res["stop"]["lr"] == 2.0e-4


def test_refuses_a_missing_grid_lr(tmp_path: Path) -> None:
    (tmp_path / "analysis").mkdir()
    rng = random.Random(0)
    for i, lr in enumerate(GRID[:2], start=1):
        make_nll(tmp_path, make_train(tmp_path, lr, n=i), curve(1.5, 1.4, 1.3, 1.2), rng=rng)
    with pytest.raises(p7.P7Error, match="grid LR"):
        run_job(tmp_path)
    assert not list((tmp_path / "analysis").iterdir())  # refused before any folder


def test_refuses_two_finished_runs_for_one_lr_but_skips_failed(tmp_path: Path) -> None:
    c = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, dict.fromkeys(GRID, c))
    make_train(tmp_path, 1.0e-4, n=7, status="failed: OOM")
    pairs, skipped = p7.find_runs(
        tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot"
    )
    assert len(pairs) == 3 and any("failed: OOM" in s for s in skipped)
    dup = make_train(tmp_path, 1.0e-4, n=8)
    with pytest.raises(p7.P7Error, match="2 finished training runs"):
        p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")
    pairs, _ = p7.find_runs(
        tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot", exclude=[dup.name]
    )
    assert len(pairs) == 3


def test_other_schedule_and_seed_are_not_mixed_in(tmp_path: Path) -> None:
    c = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, dict.fromkeys(GRID, c))
    const = make_train(tmp_path, 1.0e-4, n=7, sched="constant")
    make_train(tmp_path, 1.0e-4, n=8, seed=8000)
    # the other schedule's F5 job still running never blocks this check
    make_nll(tmp_path, const, c, rng=random.Random(1), status=runs.RUNNING)
    pairs, _ = p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")
    assert sorted(p.lr for p in pairs) == list(GRID)


def test_no_image_f5_pass_never_counts_as_the_runs_f5_job(tmp_path: Path) -> None:
    """D-056: a report-only ``--condition no_image`` F5 job on a selected run (done or still
    running) is skipped by its run_meta flag; without the flag it would be a second F5 job."""
    import shutil

    c = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, dict.fromkeys(GRID, c))
    before, _ = p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")
    own = before[1].nll
    extra = []
    for i, status in enumerate((runs.DONE, runs.RUNNING)):
        f = own.with_name(own.name.replace("-V-", "-V-noimg-").replace("abcdef", f"abcde{i}"))
        shutil.copytree(own, f)
        meta = json.loads((f / "run_meta.json").read_text("utf-8"))
        _write_json(f / "run_meta.json", meta | {"run_id": f.name, "arm_own_condition": False})
        runs.set_status(f, status)
        extra.append(f)
    after, _ = p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")
    assert [p.nll.name for p in after] == [p.nll.name for p in before]
    meta = json.loads((extra[0] / "run_meta.json").read_text("utf-8"))
    _write_json(
        extra[0] / "run_meta.json", {k: v for k, v in meta.items() if k != "arm_own_condition"}
    )
    shutil.rmtree(extra[1])
    with pytest.raises(p7.P7Error, match="2 finished F5"):  # the flag is what keeps P7 working
        p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")


def test_running_f5_of_a_selected_run_refuses(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    t = make_train(tmp_path, 1.0e-4, n=1)
    make_nll(tmp_path, t, curve(1.5, 1.4, 1.3, 1.2), rng=random.Random(0), status=runs.RUNNING)
    with pytest.raises(p7.P7Error, match="still running"):
        p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")


def test_refuses_missing_f5_steps_and_token_drift(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    rng = random.Random(0)
    c = curve(1.5, 1.4, 1.3, 1.2)

    def pair(lr: float, n: int, **kw: Any) -> p7.Pair:
        t = make_train(tmp_path, lr, n=n)
        nll = make_nll(tmp_path, t, c, rng=rng, **kw)
        meta = json.loads((t / "train_meta.json").read_text("utf-8"))
        return p7.Pair(lr=lr, train=t, nll=nll, meta=meta)

    with pytest.raises(p7.P7Error, match="checkpoints"):
        p7.build_runs([pair(1.0e-4, 1, steps=(0, 2, 4))], UIDS, FLAG_KW)
    good, bumped = pair(2.0e-4, 2), pair(5.0e-5, 3, tok_bump=1)
    with pytest.raises(p7.P7Error, match="token counts differ"):
        p7.build_runs([good, bumped], UIDS, FLAG_KW)
    with pytest.raises(p7.P7Error, match="cases differ"):
        p7.build_runs([good], UIDS[:-1], FLAG_KW)


def test_case_order_does_not_depend_on_row_order(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    t = make_train(tmp_path, 1.0e-4, n=1)
    make_nll(tmp_path, t, curve(1.5, 1.4, 1.3, 1.2), rng=random.Random(5))
    pairs, _ = p7.find_runs(tmp_path / "runs", arm="Bt", sched="cosine", seed=9000, phase="pilot")
    (run,), uids, table, _ = p7.build_runs(pairs, list(reversed(UIDS)), FLAG_KW)
    assert uids == UIDS
    tok = np.array([5 + u % 4 for u in UIDS], dtype=float)
    assert np.array_equal(run.tok[0], tok)
    assert list(run.epochs) == [0.5, 1.0, 1.5, 2.0] and run.step0_loss == pytest.approx(
        2.0, abs=0.03
    )
    assert table[0]["best_epoch"] == 2.0


def test_edge_values_need_provenance_labels() -> None:
    """D-208: every extra value says where it came from."""
    edges = {"above": 4.0e-4, "below": 2.5e-5}
    assert p7.check_grid(GRID, GRID, edges, {}) is False
    with pytest.raises(p7.P7Error, match="--edge VALUE"):
        p7.check_grid([*GRID, 4.0e-4], GRID, edges, {})
    assert p7.check_grid([*GRID, 4.0e-4], GRID, edges, {4.0e-4: "this_check"}) is True
    assert p7.check_grid([*GRID, 4.0e-4], GRID, edges, {4.0e-4: "other_schedule"}) is False
    five = [2.5e-5, *GRID, 4.0e-4]
    labels = {4.0e-4: "this_check", 2.5e-5: "other_arm"}
    assert p7.check_grid(five, GRID, edges, labels) is True
    with pytest.raises(p7.P7Error, match="unknown --edge label"):
        p7.check_grid([*GRID, 4.0e-4], GRID, edges, {4.0e-4: "this_arm"})
    with pytest.raises(p7.P7Error, match="neither"):
        p7.check_grid([*GRID, 3.0e-4], GRID, edges, {3.0e-4: "this_check"})
    with pytest.raises(p7.P7Error, match="no such edge value"):
        p7.check_grid(GRID, GRID, edges, {4.0e-4: "this_check"})
    assert p7.parse_edges(["4e-4:this_check", "2.5e-5:other_arm"]) == labels
    with pytest.raises(p7.P7Error, match="VALUE:LABEL"):
        p7.parse_edges(["4e-4"])


def test_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vlsft import model as M

    split_folder = tmp_path / "split-v1"
    split_folder.mkdir()
    with (split_folder / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["uid", "slice", "group_id"])
        w.writerows([u, s, g] for u, (s, g) in make_split().items())
    monkeypatch.setattr(M, "frozen_split", lambda *_: split_folder)
    flat = curve(1.5, 1.4, 1.35, 1.3)
    setup_three(tmp_path, {5.0e-5: flat, 1.0e-4: curve(2.1, 2.05, 2.0, 1.9), 2.0e-4: flat})
    argv = ["--arm", "Bt", "--server-root", str(tmp_path)]
    assert p7.main(argv) == 4  # D-201 stop
    assert p7.main([*argv, "--sched", "constant"]) == 1  # no runs: stopped, clear message


# ----- D-113 monitor (light parts) -----


def test_monitor_variant_fits_the_run_id_rule_at_its_longest() -> None:
    from vlsft import monitor_gen

    rid = runs.build_run_id(
        phase="pilot",
        stage="gen",
        arm="A1",
        seed=9000,
        variant=monitor_gen.variant("lr2p5e-5-const", 600),
        cfg6="abcdef",
    )
    assert len(rid) <= runs.MAX_ID_LENGTH and "-lr2p5e-5-const-m600-" in rid


def test_monitor_cases_must_be_64_v_cases() -> None:
    from vlsft import monitor_gen

    class C:
        def __init__(self, uid: int) -> None:
            self.uid = uid

    cfg = load_cfg("Bt")
    v = [C(u) for u in range(1, 101)]
    got = monitor_gen.monitor_cases(cfg, list(range(64, 0, -1)), v)
    assert [c.uid for c in got] == list(range(1, 65))
    with pytest.raises(monitor_gen.MonitorJobError, match="need 64"):
        monitor_gen.monitor_cases(cfg, list(range(1, 64)), v)
    with pytest.raises(monitor_gen.MonitorJobError, match="not in V"):
        monitor_gen.monitor_cases(cfg, list(range(50, 114)), v)


def test_monitor_resume_skips_only_finished_passes(tmp_path: Path) -> None:
    from vlsft import monitor_gen

    def gen(name: str, parent: str, ckpt: str, status: str, monitor: str | None = "D-113") -> None:
        f = tmp_path / name
        f.mkdir()
        _write_json(f / "run_meta.json", {"parent_run": parent, "checkpoint": ckpt})
        _write_json(f / "gen_summary.json", {"monitor": monitor} if monitor else {})
        runs.set_status(f, status)

    gen("g1", "T", "checkpoint-60", runs.DONE)
    gen("g2", "T", "checkpoint-120", "failed: OOM")  # died: redone
    gen("g3", "T", "checkpoint-180", runs.RUNNING)  # killed: redone
    gen("g4", "T", "checkpoint-240", runs.DONE, monitor=None)  # a P6/P8 pass, not D-113
    gen("g5", "U", "checkpoint-300", runs.DONE)  # another training run
    assert monitor_gen.already_done(tmp_path, "T") == {"checkpoint-60"}


# ----- D-071 same-seed-twice (light parts) -----


def _ssd_folder(root: Path, name: str, losses: list[float], adapter: bytes) -> Path:
    f = root / name
    (f / "checkpoints" / "checkpoint-3").mkdir(parents=True)
    (f / "checkpoints" / "checkpoint-3" / "adapter_model.safetensors").write_bytes(adapter)
    with (f / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for i, x in enumerate(losses, start=1):
            rec = {"step": i, "loss": round(x, 4), "grad_norm": x / 3, "learning_rate": 1e-4}
            fh.write(json.dumps({**rec, "target_tokens": 30}) + "\n")
    return f


def test_same_seed_compare_passes_only_on_identical_runs(tmp_path: Path) -> None:
    a = _ssd_folder(tmp_path, "a", [2.0, 1.5, 1.2], b"x")
    b = _ssd_folder(tmp_path, "b", [2.0, 1.5, 1.2], b"x")
    assert all(ok for ok, _ in ssd.compare(a, b).values())
    c = _ssd_folder(tmp_path, "c", [2.0, 1.5, 1.20000001], b"x")  # same rounded loss
    res = ssd.compare(a, c)
    assert res["identical per-step loss"][0] is True
    assert res["identical per-step grad_norm"][0] is False  # the unrounded norm differs
    assert res["identical per-step grad_norm"][1]["step"] == 3
    d = _ssd_folder(tmp_path, "d", [2.0, 1.5, 1.2], b"y")
    assert ssd.compare(a, d)["identical final adapter file (sha256)"][0] is False


# ----- train_env: tiny model -----


@pytest.fixture
def cases(tmp_path: Path) -> list:
    """The same synthetic cases as tests/test_m3m4.py's fixture."""
    pytest.importorskip("PIL")
    pytest.importorskip("pyarrow")
    from fixtures import synth
    from vlsft.data import cohort, source

    rows = [
        synth.row(
            uid,
            f"Finding {uid}: heart size normal, lungs clear.",
            f"No acute disease {uid}." if uid % 2 == 0 else f"Impression {uid}.",
        )
        for uid in range(1, 13)
    ]
    sums = synth.write_shards(rows, tmp_path / "shards")
    return cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases


@pytest.mark.train_env
def test_monitor_job_writes_one_pass_per_checkpoint(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    import conftest
    from test_m3m4 import tiny_cfg, train_tiny
    from vlsft import monitor_gen, schema

    folder, _, _, _ = train_tiny(tmp_path, hf_assets, "A1", cases)
    meta = json.loads((folder / "train_meta.json").read_text("utf-8"))
    out = monitor_gen.monitor_job(
        tiny_cfg("A1"),
        tmp_path,
        train_run=folder,
        meta=meta,
        arm="A1",
        seed=8000,
        model_dir=hf_assets(conftest.TINY),
        cases=cases[8:10],
        inputs={"synthetic": "0" * 64},
        device="cpu",
        dtype=torch.float32,
    )
    assert [f.name.split("-")[5] for f in out] == ["m2", "m4"]
    for f, step in zip(out, (2, 4), strict=True):
        rows = list(schema.read_generations(f / "generations.jsonl"))
        assert len(rows) == 2 and {r["checkpoint"] for r in rows} == {f"checkpoint-{step}"}
        assert {r["input_condition"] for r in rows} == {"real"}
        assert {r["parent_run"] for r in rows} == {folder.name}
        summ = json.loads((f / "gen_summary.json").read_text("utf-8"))
        assert summ["monitor"] == "D-113" and summ["merger_fix"] == "fix1"

    def again() -> list[Path]:
        return monitor_gen.monitor_job(
            tiny_cfg("A1"),
            tmp_path,
            train_run=folder,
            meta=meta,
            arm="A1",
            seed=8000,
            model_dir=hf_assets(conftest.TINY),
            cases=cases[8:9],
            inputs={"synthetic": "0" * 64},
            steps=[4],
            device="cpu",
            dtype=torch.float32,
        )

    assert again() == []  # checkpoint-4 already monitored: a re-run resumes, never repeats
    runs.set_status(out[1], "failed: test")
    stamps = iter(["20990101-000001", "20990101-000002"])
    import vlsft.runs as R

    orig = R.utc_stamp
    R.utc_stamp = lambda *_: next(stamps)
    try:
        assert len(again()) == 1
    finally:
        R.utc_stamp = orig


@pytest.mark.train_env
def test_trainer_logs_nan_losses_unfiltered(tmp_path):
    from test_m3m4 import tiny_cfg
    from vlsft.train import sft_args

    plan = {"steps_per_epoch": 4, "save_steps": 2, "max_steps": 4}
    args = sft_args(
        tiny_cfg("Bt"),
        tmp_path,
        run_id="x",
        seed=1,
        plan=plan,
        has_eval=False,
        report_to=[],
        cuda=False,
    )
    assert args.logging_nan_inf_filter is False  # D-067's NaN veto must see a NaN loss


@pytest.mark.train_env
def test_same_seed_twice_on_the_tiny_model(tmp_path, hf_assets, cases):
    torch = pytest.importorskip("torch")
    import conftest
    from test_m3m4 import tiny_cfg

    (tmp_path / "runs").mkdir()
    folders = [
        ssd.ssd_train(
            tiny_cfg("Bt"),
            tmp_path,
            "Bt",
            8000,
            rep=rep,
            model_dir=hf_assets(conftest.TINY),
            train_cases=cases[:8],
            inputs={"synthetic": "0" * 64},
            report_to=[],
            warn_only=False,
            steps=3,
            device="cpu",
            dtype=torch.float32,
        )
        for rep in (1, 2)
    ]
    assert folders[0].name.split("-")[4] == "detlean" and "-detlean-r2-" in folders[1].name
    assert ssd.judge(tiny_cfg("Bt"), tmp_path, "Bt", 8000, *folders, inputs={})
    (judge,) = (tmp_path / "runs").glob("pilot-ssdjudge-*")
    res = json.loads((judge / "ssdjudge_result.json").read_text("utf-8"))
    assert res["overall"] == "PASS" and len(res["criteria"]) == 7
