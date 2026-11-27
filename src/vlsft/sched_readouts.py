"""D-220's schedule readouts (a)-(d) and the epoch-pick cell, all descriptive
(``research/schedule_choice_gate56.md`` v1.3.1 §9.3-§9.4; D-056, D-057, D-163).

An analysis job (rule 27; D-144 ``analysis/<ID>/`` with a ``SOURCES`` file). It reads the F5 jobs
(``nll.csv``: step, case_id, nll_sum, n_tokens) of five training runs, found by ``parent_run``:

- A1 cosine at A1's chosen LR, seed 9000: with-image F5 and the ``--condition no_image`` F5;
- the A1 constant diagnostic run (same LR, seed 9000): with-image and no-image F5;
- Bt cosine and Bt constant (2e-4, seed 9000): their own F5;
- optionally A1 cosine at the same LR, seed 8000 (the yardstick for (b)).

Readouts (none changes the schedule, A1's LR, the checkpoint rule or the headline):

- (a) best epoch per schedule: lowest with-image val loss, ties -> the earlier checkpoint;
- (b) A1 cosine - constant best val loss: duplicate-group interval; "clearly different" iff it
  excludes 0 and |difference| > A1's cosine seed gap at that LR; no seed-8000 run -> case noise
  only;
- (c) D-056's image effect per checkpoint (no-image - with-image token-averaged V loss, same
  weights), the OLS slope over e0.5-e5 per schedule with a duplicate-group bootstrap interval,
  "clear" iff it excludes 0, the four-case wording, and the sign at each schedule's best checkpoint;
- (d) A1 - Bt best val loss per schedule; "schedule-fragile" iff the two intervals lie on opposite
  sides of 0;
- §9.4: the epoch-pick cell (A1 cosine vs Bt cosine pick; A1 constant vs A1 cosine pick).

Every interval comes from ONE draw of duplicate groups (``lrcheck.compare_resamples`` resamples,
``lrcheck.compare_ci_level`` percentile; D-163 unit) on the seeded stream
``bootstrap/sched_readouts`` (D-158).

    python -m vlsft.sched_readouts --a1-cosine <ID> --a1-constant <ID> \
        --bt-cosine <ID> --bt-constant <ID> [--a1-cosine-s8000 <ID>]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs, seeds
from vlsft.config import Config
from vlsft.p7 import _sha, groups_of, read_nll
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import percentile_interval
from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("sched_readouts")
SCHEDS = ("cosine", "constant")
PLAN_KEYS = ("steps_per_epoch", "save_steps", "max_steps", "n_train")

# §9.3 (c): the wording is fixed (v1.3.1); never reworded here.
C_BOTH_SAME = "trend seen under both schedules (one seed)"
C_OPPOSITE = "trend is schedule-dependent (one seed)"
C_ONLY = "trend seen under {sched} only (one seed)"
C_NEITHER = "no clear trend under either schedule (one seed)"
# §9.4 cells, (A1 cosine pick within 0.5 epoch of Bt's pick, A1 constant within 0.5 of A1 cosine)
PICK_CELLS = {
    (True, True): "No sign of schedule sensitivity in the epoch picks (one seed)",
    (True, False): (
        "A1's pick is schedule-sensitive (one seed), reported, though it matches Bt under cosine"
    ),
    (False, True): (
        "The arms pick different epochs, not driven by the schedule (one seed): reported as an "
        "arm property"
    ),
    (False, False): (
        "The Bt-vs-A1 epoch difference is schedule-sensitive (one seed), with both curves reported"
    ),
}
D_CAVEAT = (
    "under constant, A1 runs at its cosine-chosen LR while Bt runs at its own constant LR, so the "
    "LR mismatch alone could move the sign"
)


class ReadoutError(RuntimeError):
    """An input is missing, ambiguous or inconsistent; nothing is computed."""


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


# ----- inputs -----


@dataclass
class Curves:
    """One training run's F5 losses at its checkpoints (cases in uid order)."""

    train: str
    meta: dict[str, Any]
    epochs: list[float]
    nll_run: str
    nll: np.ndarray  # C x n summed NLL, with the run's own input
    tok: np.ndarray  # n target tokens (the same at every checkpoint)
    noimg_run: str | None = None
    nll_noimg: np.ndarray | None = None  # C x n, the X-ray withheld (A1 only)

    def loss(self, noimg: bool = False) -> np.ndarray:
        x = self.nll_noimg if noimg else self.nll
        assert x is not None
        return x.sum(axis=1) / self.tok.sum()

    def best(self) -> int:
        """Index of the lowest with-image val loss; ties -> the earlier checkpoint (as P7)."""
        curve = self.loss()
        if not np.all(np.isfinite(curve)):
            raise ReadoutError(f"{self.train}: non-finite val loss")
        return int(np.argmin(curve))


def f5_jobs(runs_dir: Path, train: str) -> dict[bool, list[Path]]:
    """Finished V-slice F5 jobs of one training run, keyed by ``arm_own_condition``."""
    out: dict[bool, list[Path]] = {True: [], False: []}
    for rm in sorted(runs_dir.glob("*/run_meta.json")):
        folder = rm.parent
        if folder.name.split("-")[1] != "nll":
            continue
        meta = json.loads(rm.read_text(encoding="utf-8"))
        if meta.get("parent_run") != train:
            continue
        status = runs.read_status(folder)
        if status == runs.RUNNING:
            raise ReadoutError(f"{folder.name} is still running")
        if status != runs.DONE:
            continue
        summ = json.loads((folder / "nll_summary.json").read_text(encoding="utf-8"))
        if summ.get("slice") != "V":
            continue
        own = bool(meta.get("arm_own_condition", True))
        if not own and meta.get("input_condition", summ.get("condition")) != "no_image":
            raise ReadoutError(f"{folder.name}: not the arm's own condition, and not no_image")
        out[own].append(folder)
    return out


def _one(found: list[Path], what: str) -> Path:
    if len(found) != 1:
        names = ", ".join(f.name for f in found) or "none"
        raise ReadoutError(f"{what}: {len(found)} finished V F5 jobs ({names}); need exactly one")
    return found[0]


def _table(folder: Path, steps: list[int], uids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    data = read_nll(folder / "nll.csv")
    if sorted(data) != [0, *steps]:
        raise ReadoutError(f"{folder.name}: steps {sorted(data)} != step 0 + checkpoints {steps}")
    for s, per in data.items():
        if sorted(per) != uids:
            raise ReadoutError(f"{folder.name} step {s}: cases differ from V in the split")
    nll = np.array([[data[s][u][0] for u in uids] for s in steps], dtype=float)
    tok = np.array([[data[s][u][1] for u in uids] for s in [0, *steps]], dtype=float)
    if not np.all(tok == tok[0]):
        raise ReadoutError(f"{folder.name}: target-token counts change between steps")
    return nll, tok[0]


def load_run(
    runs_dir: Path, train: str, uids: list[int], *, want_noimg: bool, expect: Mapping[str, Any]
) -> Curves:
    folder = runs_dir / train
    if not (folder / "train_meta.json").is_file():
        raise ReadoutError(f"{train}: no such training run in {runs_dir}")
    if runs.read_status(folder) != runs.DONE:
        raise ReadoutError(f"{train}: the training run is not finished")
    meta = json.loads((folder / "train_meta.json").read_text(encoding="utf-8"))
    for k, v in expect.items():
        got = float(meta[k]) if k == "lr" else meta[k]
        if got != v:
            raise ReadoutError(f"{train}: {k} is {meta[k]!r}, expected {v!r}")
    summary = json.loads((folder / "train_summary.json").read_text(encoding="utf-8"))
    steps = sorted(int(c.split("-")[1]) for c in summary["checkpoints"])
    epochs = [s / int(meta["steps_per_epoch"]) for s in steps]
    jobs = f5_jobs(runs_dir, train)
    own = _one(jobs[True], f"{train} (with its own input)")
    nll, tok = _table(own, steps, uids)
    c = Curves(train=train, meta=meta, epochs=epochs, nll_run=own.name, nll=nll, tok=tok)
    if want_noimg:
        ni = _one(jobs[False], f"{train} (--condition no_image)")
        c.noimg_run = ni.name
        c.nll_noimg, tok_ni = _table(ni, steps, uids)
        if not np.array_equal(tok_ni, tok):
            raise ReadoutError(f"{ni.name}: target tokens differ from {own.name} (same targets)")
    return c


# ----- statistics -----


def ols_slope(y: np.ndarray, x: Sequence[float]) -> np.ndarray:
    """OLS slope of ``y`` (last axis = checkpoints) on ``x``: sum (x - x̄)(y - ȳ) / sum (x - x̄)²."""
    xc = np.asarray(x, dtype=float) - float(np.mean(x))
    yy = np.asarray(y, dtype=float)
    return (yy - yy.mean(axis=-1, keepdims=True)) @ xc / float(xc @ xc)


def side(low: float, high: float) -> int:
    """+1 if the interval lies above 0, -1 below, 0 if it contains 0 ("not clear")."""
    return 1 if low > 0 else -1 if high < 0 else 0


def c_case(sides: Mapping[str, int]) -> str:
    """§9.3 (c)'s fixed wording from the two slope intervals' sides."""
    cos, con = sides["cosine"], sides["constant"]
    if cos and con:
        return C_BOTH_SAME if cos == con else C_OPPOSITE
    if cos or con:
        return C_ONLY.format(sched="cosine" if cos else "constant")
    return C_NEITHER


def pick_cell(a1_cos: float, a1_con: float, bt_cos: float) -> dict[str, Any]:
    near_bt = abs(a1_cos - bt_cos) <= 0.5
    near_cos = abs(a1_con - a1_cos) <= 0.5
    return {
        "a1_cosine_within_half_epoch_of_bt": near_bt,
        "a1_constant_within_half_epoch_of_a1_cosine": near_cos,
        "wording": PICK_CELLS[(near_bt, near_cos)],
    }


def _iv(point: float, draws: np.ndarray, level: float) -> dict[str, float]:
    lo, hi = percentile_interval(draws, level)
    return {"point": float(point), "low": lo, "high": hi}


def readouts(
    a1: Mapping[str, Curves],
    bt: Mapping[str, Curves],
    *,
    groups: Sequence[Any],
    n_resamples: int,
    level: float,
    rng: np.random.Generator,
    a1_s8000: Curves | None = None,
) -> dict[str, Any]:
    """(a)-(d) and the epoch-pick cell from the loaded runs (one shared bootstrap draw)."""
    epochs = a1["cosine"].epochs
    if a1["constant"].epochs != epochs:
        raise ReadoutError("A1 cosine and constant have different checkpoints")
    if len(epochs) < 3:
        raise ReadoutError(f"need at least 3 checkpoints for a slope, got {epochs}")
    tok = a1["cosine"].tok
    for c in [*a1.values(), *bt.values(), *([a1_s8000] if a1_s8000 else [])]:
        if not np.array_equal(c.tok, tok):
            raise ReadoutError(f"{c.train}: target tokens differ from {a1['cosine'].train}")
    C = len(epochs)
    best = {f"A1 {s}": a1[s].best() for s in SCHEDS} | {f"Bt {s}": bt[s].best() for s in SCHEDS}

    # columns: per A1 schedule C with-image + C no-image; then the 4 best checkpoints (b, d)
    cols = []
    for s in SCHEDS:
        assert a1[s].nll_noimg is not None
        cols += [a1[s].nll, a1[s].nll_noimg]
    cols += [a1[s].nll[best[f"A1 {s}"]][None] for s in SCHEDS]
    cols += [bt[s].nll[best[f"Bt {s}"]][None] for s in SCHEDS]
    num = np.concatenate(cols, axis=0).T  # n x k
    den = np.broadcast_to(tok[:, None], num.shape)
    sums = cluster_sums(num, den, np.asarray(groups))
    d = bootstrap_draws(sums, draw_indices(rng, sums.n_clusters, n_resamples))
    m, r = d.m_hat, d.rstar  # (k,), (B, k)
    if np.isnan(r).any():
        raise StatsError("a resample had no target tokens")

    out: dict[str, Any] = {"n_val_cases": int(tok.size), "n_groups": int(sums.n_clusters)}
    runs_by = {f"A1 {s}": a1[s] for s in SCHEDS} | {f"Bt {s}": bt[s] for s in SCHEDS}
    out["a_best_epoch"] = {
        k: {"epoch": runs_by[k].epochs[i], "loss": float(runs_by[k].loss()[i])}
        for k, i in best.items()
    }

    # (c) the image effect per checkpoint and its slope
    c_out: dict[str, Any] = {}
    sides = {}
    for j, s in enumerate(SCHEDS):
        w, ni = slice(2 * j * C, (2 * j + 1) * C), slice((2 * j + 1) * C, (2 * j + 2) * C)
        eff_hat, eff_star = m[ni] - m[w], r[:, ni] - r[:, w]
        slope = _iv(ols_slope(eff_hat, epochs), ols_slope(eff_star, epochs), level)
        sides[s] = side(slope["low"], slope["high"])
        b = best[f"A1 {s}"]
        c_out[s] = {
            "effect_by_epoch": {f"{e:g}": float(x) for e, x in zip(epochs, eff_hat, strict=True)},
            "slope_per_epoch": slope | {"clear": bool(sides[s])},
            "best_epoch": epochs[b],
            "effect_at_best": float(eff_hat[b]),
            "sign_at_best": (
                "positive (no-image loss higher)"
                if eff_hat[b] > 0
                else "negative (no-image loss lower)"
                if eff_hat[b] < 0
                else "zero"
            ),
        }
    c_out["case"] = c_case(sides)
    out["c_image_effect"] = c_out

    k0 = 4 * C  # A1 cos best, A1 con best, Bt cos best, Bt con best
    col = {"A1 cosine": k0, "A1 constant": k0 + 1, "Bt cosine": k0 + 2, "Bt constant": k0 + 3}

    def diff(x: str, y: str) -> dict[str, float]:
        return _iv(m[col[x]] - m[col[y]], r[:, col[x]] - r[:, col[y]], level)

    # (b) cosine - constant, A1
    b_iv = diff("A1 cosine", "A1 constant")
    excl = side(b_iv["low"], b_iv["high"]) != 0
    b_out: dict[str, Any] = {"cosine_minus_constant": b_iv, "interval_excludes_0": excl}
    if a1_s8000 is None:
        b_out |= {"seed_gap": None, "label": "case noise only (no seed-8000 run at this LR)"}
    else:
        gap = abs(float(a1["cosine"].loss()[best["A1 cosine"]] - a1_s8000.loss()[a1_s8000.best()]))
        clearly = excl and abs(b_iv["point"]) > gap
        b_out |= {
            "seed_gap": gap,
            "seed8000_run": a1_s8000.train,
            "clearly_different": clearly,
            "label": "clearly different" if clearly else "not clearly different",
        }
        if clearly and b_iv["point"] > 0:  # cosine worse: D-032 convention, raise it with the user
            b_out["raise_with_user"] = "clearly different in favour of constant (§9.3 (b))"
    out["b_cosine_minus_constant"] = b_out

    # (d) A1 - Bt per schedule
    d_out: dict[str, Any] = {s: diff(f"A1 {s}", f"Bt {s}") for s in SCHEDS}
    sd = [side(d_out[s]["low"], d_out[s]["high"]) for s in SCHEDS]
    d_out["schedule_fragile"] = sd[0] * sd[1] == -1
    d_out["caveat"] = D_CAVEAT
    out["d_a1_minus_bt"] = d_out

    out["epoch_picks"] = pick_cell(
        a1["cosine"].epochs[best["A1 cosine"]],
        a1["constant"].epochs[best["A1 constant"]],
        bt["cosine"].epochs[best["Bt cosine"]],
    )
    out["n_resamples"], out["level"] = n_resamples, level
    return out


def _fmt(iv: Mapping[str, float]) -> str:
    return f"{iv['point']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}]"


def box(res: Mapping[str, Any]) -> str:
    a, b, c, d = (
        res["a_best_epoch"],
        res["b_cosine_minus_constant"],
        res["c_image_effect"],
        res["d_a1_minus_bt"],
    )
    pct = f"{res['level']:.0%}"
    lines = [
        f"D-220 schedule readouts (descriptive; one seed; {res['n_val_cases']} V cases, "
        f"{res['n_groups']} duplicate groups, B={res['n_resamples']}, {pct} percentile)",
        "(a) best epoch: "
        + "; ".join(f"{k} e{v['epoch']:g} ({v['loss']:.4f})" for k, v in a.items()),
        f"(b) A1 cosine - constant best val loss: {_fmt(b['cosine_minus_constant'])}; "
        + (
            f"seed gap {b['seed_gap']:.4f}; {b['label']}"
            if b["seed_gap"] is not None
            else b["label"]
        ),
    ]
    if "raise_with_user" in b:
        lines.append(f"    RAISE WITH THE USER: {b['raise_with_user']}")
    lines.append("(c) image effect (no-image - with-image V loss) by epoch:")
    for s in SCHEDS:
        eff = " ".join(f"e{e}:{x:+.4f}" for e, x in c[s]["effect_by_epoch"].items())
        sl = c[s]["slope_per_epoch"]
        lines += [
            f"    {s}: {eff}",
            f"    {s}: slope {_fmt(sl)} per epoch, {'clear' if sl['clear'] else 'not clear'}; "
            f"at best e{c[s]['best_epoch']:g}: {c[s]['effect_at_best']:+.4f}, "
            f"{c[s]['sign_at_best']}",
        ]
    lines.append(f"    case: {c['case']}")
    lines.append(
        f"(d) A1 - Bt best val loss: cosine {_fmt(d['cosine'])}; constant {_fmt(d['constant'])}; "
        + ("schedule-fragile" if d["schedule_fragile"] else "not schedule-fragile")
    )
    lines.append(f"    caveat: {d['caveat']}")
    lines.append(f"epoch picks (gate56 9.4): {res['epoch_picks']['wording']}")
    lines.append(
        "None of these changes the schedule, A1's LR, the checkpoint rule or the headline."
    )
    w = max(len(x) for x in lines)
    return "\n".join(["=" * w, *lines, "=" * w])


# ----- the job -----


def readout_job(
    cfg: Config,
    root: Path,
    *,
    a1_cosine: str,
    a1_constant: str,
    bt_cosine: str,
    bt_constant: str,
    a1_cosine_s8000: str | None,
    split: Mapping[int, tuple[str, int]],
    split_sha: str,
    phase: str = "pilot",
) -> tuple[Path, dict[str, Any]]:
    runs_dir = root / "runs"
    uids = sorted(u for u, (s, _) in split.items() if s == "V")
    s8, s9 = (int(x) for x in cfg.get("seeds.pilot"))
    a1c = load_run(
        runs_dir,
        a1_cosine,
        uids,
        want_noimg=True,
        expect={"arm": "A1", "sched": "cosine", "seed": s9, "phase": phase},
    )
    lr = float(a1c.meta["lr"])
    plan = {k: a1c.meta[k] for k in PLAN_KEYS}
    a1 = {
        "cosine": a1c,
        "constant": load_run(
            runs_dir,
            a1_constant,
            uids,
            want_noimg=True,
            expect={"arm": "A1", "sched": "constant", "seed": s9, "phase": phase, "lr": lr, **plan},
        ),
    }
    btc = load_run(
        runs_dir,
        bt_cosine,
        uids,
        want_noimg=False,
        expect={"arm": "Bt", "sched": "cosine", "seed": s9, "phase": phase},
    )
    bt = {
        "cosine": btc,
        "constant": load_run(
            runs_dir,
            bt_constant,
            uids,
            want_noimg=False,
            expect={
                "arm": "Bt",
                "sched": "constant",
                "seed": s9,
                "phase": phase,
                "lr": float(btc.meta["lr"]),
            },
        ),
    }
    s8000 = None
    if a1_cosine_s8000:
        s8000 = load_run(
            runs_dir,
            a1_cosine_s8000,
            uids,
            want_noimg=False,
            expect={"arm": "A1", "sched": "cosine", "seed": s8, "phase": phase, "lr": lr, **plan},
        )
    if cfg.get("lrcheck.resample_unit") != "duplicate_group":
        raise ReadoutError("lrcheck.resample_unit is not duplicate_group (D-163)")
    every = [*a1.values(), *bt.values(), *([s8000] if s8000 else [])]
    analysis_id = runs.build_analysis_id(phase=phase, what="schedro")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        inputs = {"split/SHA256SUMS": split_sha}
        for c in every:
            for n in (c.nll_run, c.noimg_run):
                if n:
                    inputs[f"{n}/nll.csv"] = _sha(runs_dir / n / "nll.csv")
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="bootstrap stream bootstrap/sched_readouts (D-158)",
        )
        runs.write_sources(
            folder,
            [c.train for c in every] + [n for c in every for n in (c.nll_run, c.noimg_run) if n],
        )
        res = readouts(
            a1,
            bt,
            groups=[split[u][1] for u in uids],
            n_resamples=int(cfg.get("lrcheck.compare_resamples")),
            level=float(cfg.get("lrcheck.compare_ci_level")),
            rng=seeds.stream(cfg, "bootstrap", "sched_readouts"),
            a1_s8000=s8000,
        )
        res = {
            "check": "d220_schedule_readouts",
            "analysis_id": analysis_id,
            "spec": "research/schedule_choice_gate56.md v1.3.1 §9.3-§9.4 (D-220)",
            "lr_a1": lr,
            "lr_bt": float(btc.meta["lr"]),
            "runs": {
                **{
                    f"A1 {s}": {
                        "train": a1[s].train,
                        "f5": a1[s].nll_run,
                        "f5_no_image": a1[s].noimg_run,
                    }
                    for s in SCHEDS
                },
                **{f"Bt {s}": {"train": bt[s].train, "f5": bt[s].nll_run} for s in SCHEDS},
                "A1 cosine s8000": ({"train": s8000.train, "f5": s8000.nll_run} if s8000 else None),
            },
            **res,
        }
        with (folder / "image_effect.csv").open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["sched", "epoch", "loss_with_image", "loss_no_image", "image_effect"])
            for s in SCHEDS:
                lw, ln = a1[s].loss(), a1[s].loss(noimg=True)
                for e, x, y in zip(a1[s].epochs, lw, ln, strict=True):
                    w.writerow([s, f"{e:g}", repr(float(x)), repr(float(y)), repr(float(y - x))])
        (folder / "readouts.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        text = box(res)
        (folder / "readouts.txt").write_text(text + "\n", encoding="utf-8")
        say(text)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.sched_readouts", description=__doc__.splitlines()[0]
    )
    p.add_argument("--a1-cosine", required=True, help="A1 cosine train run at the chosen LR, s9000")
    p.add_argument("--a1-constant", required=True, help="the A1 constant diagnostic run (D-220)")
    p.add_argument("--bt-cosine", required=True, help="Bt cosine 2e-4 train run, s9000")
    p.add_argument("--bt-constant", required=True, help="Bt constant 2e-4 train run, s9000")
    p.add_argument("--a1-cosine-s8000", default=None, help="A1 cosine, same LR, s8000 (for (b))")
    p.add_argument("--phase", default="pilot")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        readout_job(
            cfg,
            root,
            a1_cosine=a.a1_cosine,
            a1_constant=a.a1_constant,
            bt_cosine=a.bt_cosine,
            bt_constant=a.bt_constant,
            a1_cosine_s8000=a.a1_cosine_s8000,
            split=groups_of(M.frozen_split(cfg, root)),
            split_sha=cfg.get("frozen.split")["sha256"],
            phase=a.phase,
        )
    except (ReadoutError, StatsError) as e:
        print(f"READOUTS STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
