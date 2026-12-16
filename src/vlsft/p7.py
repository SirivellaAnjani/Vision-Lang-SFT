"""P7: the LR-check decision from finished runs (guide §4; D-057, D-067, D-087, D-098, D-163;
Ask 2: D-201-D-208).

An analysis job (rule 27; D-144 ``analysis/<ID>/`` with a ``SOURCES`` file). For one arm, one
schedule and one seed it finds every finished LR-check training run (``train_meta.json``) and its
F5 job (``nll.csv``: step, case_id, nll_sum, n_tokens; step 0 = the base reference), computes the
D-067 flags from the training run's ``metrics.jsonl`` (D-206, D-207), runs the D-201 fault checks on
every run, builds one ``LRRun`` per LR and calls M2's rule through ``vlsft.stats.params.lr_check``
(``lrcheck.*`` keys, D-037 duplicate groups from the frozen split as the resampling unit, D-163).

With ``--with-seed-gap`` it also reads the seed-8000 runs (D-087, D-205): the gap at the
lowest-val-loss LR with no veto of either kind; a NaN/inf seed-8000 run vetoes that LR and the
run is repeated once at the next one; a second failure leaves case noise only.

Outcomes, each written to ``p7_result.json`` and printed in a box:
- ``decided``: the chosen LR (exit 0). ``final`` is true only when no ``lrcheck.*`` key is open
  AND the seed leg was applied (D-208);
- ``needs_decision``: a branch no decision covers (exit 2);
- ``bug``: every LR vetoed (D-067) or a D-201 fault check failed (exit 3);
- ``stop``: D-201's no-learning bug signature (exit 4);
- ``needs_run``: a seed-8000 run the rule needs is missing; the box names it (exit 5).

    python -m vlsft.p7 --arm Bt --sched cosine                       # seed 9000 only (NOT FINAL)
    python -m vlsft.p7 --arm Bt --sched cosine --with-seed-gap       # + seed 8000 (D-205)
    python -m vlsft.p7 --arm Bt --sched cosine --with-seed-gap --edge 4e-4:this_check
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs
from vlsft.config import Config, MissingValueError
from vlsft.stats.errors import LRCheckBug, LRCheckStop, NeedsDecision, StatsError
from vlsft.stats.lrcheck import LRRun, no_learning_stop, veto_of

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p7")
GAP_KEYS = (  # M2 spec §4.3: the LR-rule gaps, decided in Ask 2 (D-201-D-205)
    "lrcheck.vetoed_default",
    "lrcheck.single_survivor",
    "lrcheck.edge_value_loses",
    "lrcheck.step_down_no_unflagged_lower",
    "lrcheck.step_down_extended_grid",
    "lrcheck.seed_gap_definition",
)
EXIT = {"decided": 0, "needs_decision": 2, "bug": 3, "stop": 4, "needs_run": 5}
EDGE_LABELS = ("this_check", "other_schedule", "other_arm")  # D-208 provenance of an extra value
EDGE_RULE = "r1_both_bt_schedules_frozen_verdict_wait_final_seedleg"  # D-208, what this code does
FIRST_STEPS = 20  # D-201 fault check "training loss fell": first logged steps vs last of epoch 1
STEP0_RTOL = (
    1e-3  # D-201 "same step-0 loss" across LRs: a fault moves it by >1%; set before any P7 data
)


class P7Error(RuntimeError):
    """The run folders don't make one clean LR check (missing, duplicate or mismatched runs)."""


class NeedsRun(RuntimeError):
    """D-205: a seed-8000 run the rule needs has not been run (or isn't finished)."""

    def __init__(self, lr: float, why: str) -> None:
        super().__init__(f"run seed 8000 at lr {lr:g}: {why}")
        self.lr = lr


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


def _value(entry: Any) -> Any:
    return entry["value"] if isinstance(entry, Mapping) and "value" in entry else entry


# ----- D-067 flags from the training log -----


def train_records(metrics: Path) -> list[dict[str, Any]]:
    """The Trainer's per-step training log lines (those with ``loss``), in step order."""
    recs = []
    for line in metrics.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "loss" in r:
                recs.append(r)
    recs.sort(key=lambda r: r["step"])
    if not recs:
        raise P7Error(f"{metrics}: no training loss lines")
    return recs


def _finite(x: Any) -> bool:
    return isinstance(x, int | float) and math.isfinite(x)


def rising_run(
    recs: Sequence[Mapping[str, Any]],
    *,
    warmup_steps: int,
    ma_window: int,
    strict: bool,
    window_after_warmup: bool,
) -> tuple[int, int | None]:
    """Longest run of logged steps (after warm-up) where the ``ma_window``-step moving average
    rises. The average rises exactly when loss[i] > loss[i - ma_window], so the code compares those
    two logged values: exact on ties, where two float averages are not (D-206)."""
    keep = [r for r in recs if r["step"] > warmup_steps] if window_after_warmup else list(recs)
    loss = [float(r["loss"]) for r in keep]
    steps = [r["step"] for r in keep]
    best_run, run_len, run_end = 0, 0, None
    if len(loss) >= ma_window + 1:
        for i in range(ma_window, len(loss)):
            a, b = loss[i], loss[i - ma_window]
            up = a > b if strict else a >= b  # NaN compares False: a NaN step resets the run
            run_len = run_len + 1 if (up and steps[i] > warmup_steps) else 0
            if run_len > best_run:
                best_run, run_end = run_len, steps[i]
    return best_run, run_end


def spike_events(
    recs: Sequence[Mapping[str, Any]],
    *,
    warmup_steps: int,
    spike_sd: float,
    spike_window: int,
    min_deviations: int,
    max_gap: int,
) -> tuple[list[int], list[int]]:
    """D-207: (event start steps, raw deviation steps). A deviation is a post-warm-up loss above
    the mean + ``spike_sd`` SD (ddof 1) of the previous ``spike_window`` post-warm-up losses
    (flagged points stay in the window); deviations at most ``max_gap`` steps apart chain into one
    cluster; a cluster with ``min_deviations`` or more is a spike event, dated at its first
    deviation."""
    post = np.array([float(r["loss"]) for r in recs if r["step"] > warmup_steps], dtype=float)
    post_steps = [r["step"] for r in recs if r["step"] > warmup_steps]
    devs: list[int] = []
    for i in range(spike_window, post.size):
        prev = post[i - spike_window : i]
        if not (np.all(np.isfinite(prev)) and math.isfinite(post[i])):
            continue
        sd = float(prev.std(ddof=1))
        if sd > 0 and post[i] > prev.mean() + spike_sd * sd:
            devs.append(post_steps[i])
    clusters: list[list[int]] = []
    for s in devs:
        if clusters and s - clusters[-1][-1] <= max_gap:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    events = [c[0] for c in clusters if len(c) >= min_deviations]
    return events, devs


def flags_from_log(
    recs: Sequence[Mapping[str, Any]],
    *,
    warmup_steps: int,
    max_grad_norm: float,
    ma_window: int,
    rise_run: int,
    strict: bool,
    window_after_warmup: bool,
    clip_share: float,
    spike_sd: float,
    spike_window: int,
    spike_min_deviations: int,
    spike_max_gap: int,
) -> tuple[frozenset[str], dict[str, Any]]:
    """D-067's four flags (guide §4 item 4; D-206, D-207). Only ``nan_inf`` vetoes; ``rising_ma``
    can move the LR through D-098; ``clip_gt_50`` and ``spike`` are report-only."""
    flags: set[str] = set()
    detail: dict[str, Any] = {"n_logged_steps": len(recs)}
    bad = [r["step"] for r in recs if not _finite(r["loss"]) or not _finite(r.get("grad_norm", 0))]
    if bad:
        flags.add("nan_inf")
    detail["nan_inf_steps"] = bad[:10]

    kw = {"warmup_steps": warmup_steps, "ma_window": ma_window}
    best_run, run_end = rising_run(
        recs, strict=strict, window_after_warmup=window_after_warmup, **kw
    )
    if best_run >= rise_run:
        flags.add("rising_ma")
    detail["rising_ma_longest_run"] = best_run
    detail["rising_ma_run_ends_at_step"] = run_end
    detail["rising_ma_readings"] = {  # all four key-1 x key-2 readings, report-only (D-206)
        f"strict={s},after_warmup={w}": rising_run(recs, strict=s, window_after_warmup=w, **kw)[0]
        for s in (True, False)
        for w in (True, False)
    }

    # clip_gt_50: share of logged steps whose pre-clip grad norm exceeds max_grad_norm
    norms = [float(r["grad_norm"]) for r in recs if _finite(r.get("grad_norm"))]
    share = sum(g > max_grad_norm for g in norms) / len(norms) if norms else None
    if share is not None and share > clip_share:
        flags.add("clip_gt_50")
    detail["clipped_share"] = share

    events, devs = spike_events(
        recs,
        warmup_steps=warmup_steps,
        spike_sd=spike_sd,
        spike_window=spike_window,
        min_deviations=spike_min_deviations,
        max_gap=spike_max_gap,
    )
    if events:
        flags.add("spike")
    detail["spike_event_steps"] = events[:20]
    detail["n_spike_events"] = len(events)
    detail["spike_deviation_steps"] = devs[:20]  # raw single deviations, still printed (D-207)
    detail["n_spike_deviations"] = len(devs)
    detail["train_loss_first100"] = [
        [r["step"], r["loss"]] for r in recs if r["step"] <= 100
    ]  # D-206: a short early overshoot stays visible
    return frozenset(flags), detail


def burst_readout(
    recs: Sequence[Mapping[str, Any]],
    *,
    warmup_steps: int,
    epochs: Sequence[float],
    losses: Sequence[float],
    step0_loss: float,
) -> dict[str, Any]:
    """D-226's report-only burst readout for one run; it never feeds the LR rule.

    - the largest post-warm-up pre-clip gradient norm (the Trainer's logged ``grad_norm``), its
      step, and the post-warm-up median for scale; the same maximum per optimizer group where
      D-213's ``grad_norm_lora`` / ``grad_norm_merger`` are logged;
    - every val-loss checkpoint that sits above both its neighbours (step 0 is the first one's
      left neighbour; the last checkpoint has no right neighbour, so it is never listed).
    """
    post = [r for r in recs if int(r["step"]) > warmup_steps]
    out: dict[str, Any] = {}
    for key in ("grad_norm", "grad_norm_lora", "grad_norm_merger"):
        vals = [(float(r[key]), int(r["step"])) for r in post if _finite(r.get(key))]
        if not vals:
            continue
        top, at = max(vals)
        name = "max_post_warmup_" + key
        out[name] = top
        out[name + "_step"] = at
        if key == "grad_norm":
            med = float(np.median([v for v, _ in vals]))
            out["median_post_warmup_grad_norm"] = med
            out["max_over_median"] = top / med if med > 0 else None
    pts = [(float(e), float(x)) for e, x in zip(epochs, losses, strict=True)]
    series = [(0.0, float(step0_loss)), *pts]
    out["val_loss_local_peaks"] = [
        {"epoch": e, "loss": x}
        for (_, a), (e, x), (_, b) in zip(series[:-2], series[1:-1], series[2:], strict=True)
        if all(map(math.isfinite, (a, x, b))) and x > a and x > b
    ]
    return out


def _burst_line(b: Mapping[str, Any]) -> str:
    if "max_post_warmup_grad_norm" in b:
        ratio = b.get("max_over_median")
        norm = (
            f"max post-warm-up grad norm {b['max_post_warmup_grad_norm']:.3g} at step "
            f"{b['max_post_warmup_grad_norm_step']}"
            + (f" ({ratio:.1f}x median {b['median_post_warmup_grad_norm']:.3g})" if ratio else "")
        )
    else:
        norm = "no post-warm-up grad norm logged"
    groups = [
        f"{g} {b[f'max_post_warmup_grad_norm_{g}']:.3g}"
        for g in ("lora", "merger")
        if f"max_post_warmup_grad_norm_{g}" in b
    ]
    if groups:
        norm += " [max by group: " + ", ".join(groups) + "]"
    peaks = ", ".join(f"e{p['epoch']:g} ({p['loss']:.4f})" for p in b["val_loss_local_peaks"])
    return f"    burst readout (D-226, report-only): {norm}; val-loss peaks: {peaks or 'none'}"


def flag_settings(cfg: Config) -> dict[str, Any]:
    return {
        "ma_window": cfg.get("lrcheck.flags.ma_window"),
        "rise_run": cfg.get("lrcheck.flags.ma_rise_run"),
        "strict": cfg.get("lrcheck.flags.ma_rise_strict"),
        "window_after_warmup": cfg.get("lrcheck.flags.ma_window_after_warmup"),
        "clip_share": cfg.get("lrcheck.flags.clip_share"),
        "spike_sd": cfg.get("lrcheck.flags.spike_sd"),
        "spike_window": cfg.get("lrcheck.flags.spike_window"),
        "spike_min_deviations": cfg.get("lrcheck.flags.spike_min_deviations"),
        "spike_max_gap": cfg.get("lrcheck.flags.spike_max_gap"),
    }


# ----- F5 output -----


def read_nll(path: Path) -> dict[int, dict[int, tuple[float, int]]]:
    """step -> case uid -> (summed NLL, target tokens)."""
    out: dict[int, dict[int, tuple[float, int]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != ["step", "case_id", "nll_sum", "n_tokens"]:
            raise P7Error(f"{path}: unexpected header {rd.fieldnames}")
        for r in rd:
            per = out.setdefault(int(r["step"]), {})
            uid = int(r["case_id"])
            if uid in per:
                raise P7Error(f"{path}: case {uid} twice at step {r['step']}")
            per[uid] = (float(r["nll_sum"]), int(r["n_tokens"]))
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----- finding the runs -----


@dataclass
class Pair:
    lr: float
    train: Path
    nll: Path
    meta: dict[str, Any]


def _stage(run_id: str) -> str:
    return run_id.split("-")[1]


def find_runs(
    runs_dir: Path, *, arm: str, sched: str, seed: int, phase: str, exclude: Sequence[str] = ()
) -> tuple[list[Pair], list[str]]:
    """One (train run, F5 run) pair per LR, found through ``train_meta.json`` and the F5 job's
    ``parent_run``. Failed runs are skipped and listed; anything ambiguous refuses."""
    skipped: list[str] = []
    trains: dict[float, list[Path]] = {}
    for meta_path in sorted(runs_dir.glob("*/train_meta.json")):
        folder = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if _stage(meta["run_id"]) != "train":
            continue
        if (meta["arm"], meta["sched"], int(meta["seed"]), meta["phase"]) != (
            arm,
            sched,
            seed,
            phase,
        ):
            continue
        if folder.name in exclude:
            skipped.append(f"{folder.name}: excluded (--exclude / --nolearn-rerun)")
            continue
        status = runs.read_status(folder)
        if status == runs.RUNNING:
            raise P7Error(f"{folder.name} is still running")
        if status != runs.DONE:
            skipped.append(f"{folder.name}: {status}")
            continue
        trains.setdefault(float(meta["lr"]), []).append(folder)
    selected = {f.name for folders in trains.values() for f in folders}
    nlls = _nll_jobs(runs_dir, selected, exclude, skipped)
    pairs = []
    for lr, folders in sorted(trains.items()):
        if len(folders) > 1:
            names = ", ".join(f.name for f in folders)
            raise P7Error(
                f"LR {lr}: {len(folders)} finished training runs ({names}); --exclude one"
            )
        pairs.append(_pair(folders[0], lr, nlls))
    return pairs, skipped


def _nll_jobs(
    runs_dir: Path, parents: set[str], exclude: Sequence[str], skipped: list[str]
) -> dict[str, list[Path]]:
    nlls: dict[str, list[Path]] = {}
    for rm in sorted(runs_dir.glob("*/run_meta.json")):
        folder = rm.parent
        if _stage(folder.name) != "nll" or folder.name in exclude:
            continue
        meta = json.loads(rm.read_text(encoding="utf-8"))
        parent = meta.get("parent_run")
        if parent not in parents:  # another arm, schedule or seed: never blocks this check
            continue
        if not meta.get("arm_own_condition", True):  # a report-only no-image pass (D-056)
            continue
        status = runs.read_status(folder)
        if status != runs.DONE:
            if status == runs.RUNNING:
                raise P7Error(f"{folder.name} is still running (or was killed: --exclude it)")
            skipped.append(f"{folder.name}: {status}")
            continue
        summ = json.loads((folder / "nll_summary.json").read_text(encoding="utf-8"))
        if summ.get("slice") != "V":
            continue
        nlls.setdefault(parent, []).append(folder)
    return nlls


def _pair(train: Path, lr: float, nlls: Mapping[str, list[Path]]) -> Pair:
    found = nlls.get(train.name, [])
    if len(found) != 1:
        raise P7Error(
            f"{train.name}: {len(found)} finished F5 (V) jobs; need exactly one "
            f"(run python -m vlsft.nll --train-run, or --exclude a duplicate)"
        )
    meta = json.loads((train / "train_meta.json").read_text(encoding="utf-8"))
    return Pair(lr=lr, train=train, nll=found[0], meta=meta)


def pair_of(runs_dir: Path, run_id: str) -> Pair:
    """The (train run, F5 run) pair of one named training run (for ``--nolearn-rerun``)."""
    folder = runs_dir / run_id
    if not (folder / "train_meta.json").is_file():
        raise P7Error(f"--nolearn-rerun {run_id}: no such training run in {runs_dir}")
    if runs.read_status(folder) != runs.DONE:
        raise P7Error(f"--nolearn-rerun {run_id}: the run is not finished")
    meta = json.loads((folder / "train_meta.json").read_text(encoding="utf-8"))
    nlls = _nll_jobs(runs_dir, {run_id}, (), [])
    return _pair(folder, float(meta["lr"]), nlls)


def check_grid(
    lrs: Sequence[float],
    grid: Sequence[float],
    edges: Mapping[str, float],
    edge_labels: Mapping[float, str],
) -> bool:
    """The LRs cover the grid, extras are edge values only, and each extra value says where it came
    from (D-208); returns ``extended_by_this_arm`` (this check's own edge win added a value)."""
    have, want = {float(x) for x in lrs}, {float(x) for x in grid}
    if missing := sorted(want - have):
        raise P7Error(f"no finished run for grid LR(s) {missing}; the rule needs every one")
    extra = sorted(have - want)
    if bad := [x for x in extra if x not in {float(v) for v in edges.values()}]:
        raise P7Error(f"LR(s) {bad} are neither in lrcheck.grid nor lrcheck.edge_values")
    labels = {float(k): v for k, v in edge_labels.items()}
    if bad_l := sorted(v for v in labels.values() if v not in EDGE_LABELS):
        raise P7Error(f"unknown --edge label(s) {bad_l}; allowed {EDGE_LABELS}")
    if unlabelled := [x for x in extra if x not in labels]:
        raise P7Error(
            f"edge value(s) {unlabelled} present: say where each came from "
            f"(--edge VALUE:{'|'.join(EDGE_LABELS)}; guide §4 item 7, D-208)"
        )
    if not_run := sorted(x for x in labels if x not in extra):
        raise P7Error(f"--edge given for {not_run}, but no such edge value was run")
    return any(v == "this_check" for v in labels.values())


def parse_edges(items: Sequence[str]) -> dict[float, str]:
    out: dict[float, str] = {}
    for it in items:
        value, sep, label = it.partition(":")
        if not sep:
            raise P7Error(f"--edge {it!r}: expected VALUE:LABEL, e.g. 4e-4:this_check")
        if float(value) in out:
            raise P7Error(f"--edge names {value} twice")
        out[float(value)] = label
    return out


# ----- building the LRRuns -----


def build_runs(
    pairs: Sequence[Pair], v_uids: Sequence[int], settings: Mapping[str, Any]
) -> tuple[list[LRRun], list[int], list[dict[str, Any]], list[dict[str, Any]]]:
    """LRRun per pair (cases in uid order), the case order, a per-LR table and curve rows."""
    uids = sorted(int(u) for u in v_uids)
    plan_keys = ("steps_per_epoch", "save_steps", "max_steps", "n_train", "arm", "seed", "sched")
    ref_plan = {k: pairs[0].meta[k] for k in plan_keys}
    ref_tok: np.ndarray | None = None
    out, table, curves = [], [], []
    for p in pairs:
        if (plan := {k: p.meta[k] for k in plan_keys}) != ref_plan:
            raise P7Error(f"{p.train.name}: plan {plan} differs from {ref_plan}")
        parent = json.loads((p.nll / "run_meta.json").read_text("utf-8"))["parent_run"]
        if parent != p.train.name:
            raise P7Error(f"{p.nll.name}: parent_run {parent} is not {p.train.name}")
        data = read_nll(p.nll / "nll.csv")
        summary = json.loads((p.train / "train_summary.json").read_text("utf-8"))
        ckpt_steps = sorted(int(c.split("-")[1]) for c in summary["checkpoints"])
        if sorted(data) != [0, *ckpt_steps]:
            raise P7Error(
                f"{p.nll.name}: steps {sorted(data)} != step 0 + checkpoints {ckpt_steps}"
            )
        for step, per in data.items():
            if sorted(per) != uids:
                raise P7Error(f"{p.nll.name} step {step}: cases differ from V in the split")
        nll = np.array([[data[s][u][0] for u in uids] for s in ckpt_steps], dtype=float)
        tok = np.array([[data[s][u][1] for u in uids] for s in [0, *ckpt_steps]], dtype=float)
        if not np.all(tok == tok[0]):
            raise P7Error(f"{p.nll.name}: target-token counts change between steps")
        if ref_tok is None:
            ref_tok = tok[0]
        elif not np.array_equal(ref_tok, tok[0]):
            raise P7Error(f"{p.nll.name}: target-token counts differ from the other LRs")
        s0 = np.array([data[0][u][0] for u in uids], dtype=float)
        step0 = float(s0.sum() / tok[0].sum())
        per_epoch = int(p.meta["steps_per_epoch"])
        epochs = [s / per_epoch for s in ckpt_steps]
        resolved = manifest.load_resolved(p.train)
        recs = train_records(p.train / "metrics.jsonl")
        flags, detail = flags_from_log(
            recs,
            warmup_steps=int(_value(resolved["sched.warmup_steps"])),
            max_grad_norm=float(_value(resolved["optim.max_grad_norm"])),
            **settings,
        )
        out.append(
            LRRun(lr=p.lr, epochs=epochs, nll=nll, tok=tok[1:], step0_loss=step0, flags=flags)
        )
        losses = nll.sum(axis=1) / tok[1:].sum(axis=1)
        curves.append({"lr": p.lr, "step": 0, "epoch": 0.0, "token_loss": step0})
        curves += [
            {"lr": p.lr, "step": s, "epoch": e, "token_loss": float(x)}
            for s, e, x in zip(ckpt_steps, epochs, losses, strict=True)
        ]
        finite = np.isfinite(losses)
        i = int(np.argmin(np.where(finite, losses, np.inf))) if finite.any() else None
        table.append(
            {
                "lr": p.lr,
                "train_run": p.train.name,
                "nll_run": p.nll.name,
                "flags": sorted(flags),
                "flag_detail": detail,
                "step0_loss": step0,
                "best_epoch": epochs[i] if i is not None else None,
                "best_loss": float(losses[i]) if i is not None else None,
                "loss_by_epoch": {str(e): float(x) for e, x in zip(epochs, losses, strict=True)},
                "fault_checks": _fault_checks(p, recs, resolved, epochs, losses, step0),
                "burst": burst_readout(
                    recs,
                    warmup_steps=int(_value(resolved["sched.warmup_steps"])),
                    epochs=epochs,
                    losses=[float(x) for x in losses],
                    step0_loss=step0,
                ),
            }
        )
    _step0_check(table)
    return out, uids, table, curves


def _fault_checks(
    p: Pair,
    recs: Sequence[Mapping[str, Any]],
    resolved: Mapping[str, Any],
    epochs: Sequence[float],
    losses: np.ndarray,
    step0: float,
) -> dict[str, str]:
    """D-201's scripted fault checks for one run, run on every LR-check run (pass / fail /
    not checked; a check that can't be computed never reads as a pass)."""
    out: dict[str, str] = {}
    e1 = [i for i, e in enumerate(epochs) if float(e) == 1.0]
    if len(e1) != 1 or not math.isfinite(float(losses[e1[0]])):
        out["weights_moved"] = "not checked"
    else:  # LoRA starts with B = 0: unchanged weights give exactly the step-0 val loss
        out["weights_moved"] = "pass" if float(losses[e1[0]]) != step0 else "fail"
    per_epoch = int(p.meta["steps_per_epoch"])
    ep1 = [float(r["loss"]) for r in recs if r["step"] <= per_epoch]
    if len(ep1) < 2 * FIRST_STEPS or not all(math.isfinite(x) for x in ep1):
        out["train_loss_fell_epoch1"] = "not checked"
    else:
        first, last = np.mean(ep1[:FIRST_STEPS]), np.mean(ep1[-FIRST_STEPS:])
        out["train_loss_fell_epoch1"] = "pass" if last < first else "fail"
    lr_ok = math.isclose(float(_value(resolved.get("optim.lr", p.meta["lr"]))), p.lr)
    out["config_matches"] = "pass" if lr_ok and float(p.meta["lr"]) == p.lr else "fail"
    out["own_checkpoint"] = "pass"  # build_runs refuses an F5 job whose parent is another run
    return out


def _step0_check(table: list[dict[str, Any]]) -> None:
    """D-201: every LR's step-0 val loss is the base model's, so they agree across LRs."""
    ref = float(np.median([r["step0_loss"] for r in table]))
    for r in table:
        same = math.isclose(r["step0_loss"], ref, rel_tol=STEP0_RTOL)
        r["fault_checks"]["same_step0_loss"] = "pass" if same else "fail"


def train_ids_check(pairs: Sequence[Pair], table: list[dict[str, Any]]) -> None:
    """D-201 "data hash": every LR trained on the same cases."""
    ref = pairs[0].meta.get("train_case_ids")
    for p, r in zip(pairs, table, strict=True):
        ids = p.meta.get("train_case_ids")
        r["fault_checks"]["same_train_cases"] = (
            "not checked" if ids is None or ref is None else ("pass" if ids == ref else "fail")
        )


REPORT_ONLY_FAULT_CHECKS = frozenset({"train_loss_fell_epoch1"})  # D-216 (amends D-201)


def stopping_faults(tables: Sequence[tuple[int, Sequence[Mapping[str, Any]]]]) -> list[str]:
    """D-201 fault checks that failed and stop P7; D-216's report-only check is printed in the
    table but never stops it."""
    return [
        f"seed {s} lr {r['lr']:g} {name}"
        for s, tab in tables
        for r in tab
        for name, v in r["fault_checks"].items()
        if v == "fail" and name not in REPORT_ONLY_FAULT_CHECKS
    ]


def groups_of(split_folder: Path) -> dict[int, tuple[str, int]]:
    """uid -> (slice, D-037 group id) from a frozen ``split.csv``."""
    with (split_folder / "split.csv").open(encoding="utf-8") as fh:
        return {int(r["uid"]): (r["slice"], int(r["group_id"])) for r in csv.DictReader(fh)}


# ----- the seed leg (D-087, D-205) -----


def _best(run: LRRun) -> float:
    nll, tok = np.asarray(run.nll, dtype=float), np.asarray(run.tok, dtype=float)
    curve = nll.sum(axis=1) / tok.sum(axis=1)
    return float(np.min(curve))


def lowest_val_loss_lr(
    lr_runs: Sequence[LRRun],
    no_learning_epoch: float,
    *,
    pool: Sequence[float] | None = None,
    extra_vetoes: Mapping[float, str] | None = None,
) -> float | None:
    """D-087/D-205: the lowest-val-loss LR among values with no veto of either kind (tie ->
    lower), optionally within ``pool``."""
    extra = extra_vetoes or {}
    ok = [
        r
        for r in lr_runs
        if veto_of(r, no_learning_epoch) is None
        and float(r.lr) not in extra
        and (pool is None or float(r.lr) in pool)
    ]
    return min(ok, key=lambda r: (_best(r), float(r.lr))).lr if ok else None


def seed_leg(
    lr_runs9: Sequence[LRRun],
    runs8: Mapping[float, LRRun],
    *,
    original_grid: Sequence[float],
    no_learning_epoch: float,
    nolearn8_reproduced: Sequence[float] = (),
) -> dict[str, Any]:
    """D-205. Returns the original-pair gap, the extension-pair gap, the seed-8000 vetoes for
    ``choose_lr`` and the state: ``gap`` or ``case_noise_fallback``. Raises ``NeedsRun`` when a
    seed-8000 run the rule needs is missing, ``LRCheckStop`` on a seed-8000 no-learning failure
    where seed 9000 learned (unless ``nolearn8_reproduced`` names its LR)."""
    orig = [float(v) for v in original_grid]
    extra: dict[float, str] = {}
    notes: list[str] = []
    used: list[float] = []
    by9 = {float(r.lr): r for r in lr_runs9}
    reproduced = {float(x) for x in nolearn8_reproduced}
    gap = None
    state = "case_noise_fallback"
    lr = lowest_val_loss_lr(lr_runs9, no_learning_epoch, pool=orig)
    for attempt in range(2):  # the first run, then at most one repeat
        if lr is None:
            notes.append("no LR left for a seed-8000 run: rule 5 rests on case noise only")
            break
        if lr not in runs8:
            raise NeedsRun(
                lr,
                "the lowest-val-loss LR with no veto of either kind (D-087, D-205)"
                + (" (repeat after a seed-8000 veto)" if attempt else ""),
            )
        used.append(lr)
        v8 = veto_of(runs8[lr], no_learning_epoch)
        if v8 is None:
            gap = abs(_best(by9[lr]) - _best(runs8[lr]))
            state = "gap"
            break
        if v8 == "no_learning" and lr not in reproduced:
            raise LRCheckStop(
                lr,
                f"seed 8000 at lr {lr:g} failed 'no learning' where seed 9000 learned (D-205 -> "
                "D-201): run the fault checks; fix and re-run, or re-run it once and pass "
                "--nolearn-rerun",
            )
        extra[lr] = "nan_inf_seed8000" if v8 == "nan_inf" else "no_learning_seed8000"
        notes.append(f"seed 8000 at {lr:g} vetoed ({v8}): {lr:g} is out of this check (D-205)")
        lr = lowest_val_loss_lr(lr_runs9, no_learning_epoch, pool=orig, extra_vetoes=extra)
    else:
        notes.append("second seed-8000 failure: rule 5 rests on case noise only (D-205 warning)")
    # D-087 "one more run if the edge rule moves that LR": the gap for extension pairs
    gap_ext = None
    l_all = lowest_val_loss_lr(lr_runs9, no_learning_epoch, extra_vetoes=extra)
    if l_all is not None and l_all not in orig:
        if l_all not in runs8:  # D-087: "one more run if the edge rule moves that LR"
            raise NeedsRun(l_all, "the edge value is now the lowest-val-loss LR (D-087, D-205)")
        else:
            used.append(l_all)
            v8 = veto_of(runs8[l_all], no_learning_epoch)
            if v8 is None:
                gap_ext = abs(_best(by9[l_all]) - _best(runs8[l_all]))
            elif v8 == "no_learning" and l_all not in reproduced:
                raise LRCheckStop(
                    l_all,
                    f"seed 8000 at edge value {l_all:g} failed 'no learning' where seed 9000 "
                    "learned (D-205 -> D-201): run the fault checks; fix and re-run, or re-run it "
                    "once and pass --nolearn-rerun",
                )
            else:  # vetoed like any seed-8000 failure, but no repeat; the original gap stands
                extra[l_all] = "nan_inf_seed8000" if v8 == "nan_inf" else "no_learning_seed8000"
                notes.append(
                    f"seed 8000 at edge value {l_all:g} vetoed ({v8}): {l_all:g} is out; no "
                    "repeat for the extra run; extension pairs use the original gap (D-205)"
                )
    notes.append(
        "only the lowest-val-loss LR got a second seed (D-087); the seed gap rests on one pair"
    )
    return {
        "state": state,
        "seed_gap": gap,
        "seed_gap_extension": gap_ext,
        "extra_vetoes": extra,
        "used_seed8000_lrs": used,
        "unused_seed8000_lrs": sorted(x for x in runs8 if x not in used),
        "notes": notes,
    }


# ----- the decision -----


def _fmt_pair(k: tuple[float, float]) -> str:
    return f"{k[0]:g} vs {k[1]:g}"


def decide(
    cfg: Config,
    lr_runs: Sequence[LRRun],
    *,
    uids: Sequence[int],
    groups: Mapping[int, int],
    extended_by_this_arm: bool,
    leg: Mapping[str, Any] | None = None,
    no_learning_reproduced: Sequence[float] = (),
) -> dict[str, Any]:
    """Call M2's rule; turn every outcome into a result dict (never a silent crash)."""
    from vlsft.stats import params

    leg = leg or {}
    try:
        d = params.lr_check(
            cfg,
            lr_runs,
            seed_gap=leg.get("seed_gap"),
            seed_gap_extension=leg.get("seed_gap_extension"),
            extra_vetoes=leg.get("extra_vetoes"),
            no_learning_reproduced=no_learning_reproduced,
            extended_by_this_arm=extended_by_this_arm,
            group_ids=[groups[u] for u in uids],
            case_ids=list(uids),
        )
    except NeedsDecision as e:
        leaf = cfg.leaf(e.key)
        return {
            "outcome": "needs_decision",
            "needs_decision": {
                "key": e.key,
                "message": str(e),
                "config_value": leaf.value if leaf else None,
                "config_status": leaf.status if leaf else None,
                "config_source": leaf.source if leaf else None,
            },
        }
    except MissingValueError as e:
        return {
            "outcome": "needs_decision",
            "needs_decision": {"key": str(e).split(" ")[0], "message": str(e)},
        }
    except LRCheckBug as e:
        return {"outcome": "bug", "bug": str(e)}
    except LRCheckStop as e:
        return {"outcome": "stop", "stop": {"lr": e.lr, "message": str(e)}}
    return {
        "outcome": "decided",
        "chosen_lr": d.chosen_lr,
        "reason": d.reason,
        "original_choice": list(d.original_choice) if d.original_choice else None,
        "extend_edge": d.extend_edge,
        "vetoed": {f"{k:g}": v for k, v in d.vetoed.items()},
        "best": {f"{k:g}": {"epoch": v[0], "loss": v[1]} for k, v in d.best.items()},
        "comparisons": {
            _fmt_pair(k): {
                "diff": v[0],
                "low": v[1],
                "high": v[2],
                "clearly_better": v[3],
                "seed_gap": d.pair_gaps.get(k),
            }
            for k, v in d.comparisons.items()
        },
        "report_only_intervals": {
            _fmt_pair(k): {"diff": v[0], "low": v[1], "high": v[2]}
            for k, v in d.report_only.items()
        },
        "step_downs": [list(x) for x in d.step_downs],
        "notes": d.notes,
        "resample_unit": cfg.get("lrcheck.resample_unit"),
    }


def open_keys(cfg: Config) -> list[str]:
    return [
        f"{leaf.key} ({'missing' if leaf.is_missing else leaf.status})"
        for leaf in cfg.placeholders()
        if leaf.key.startswith("lrcheck.")
    ]


def box(result: Mapping[str, Any]) -> str:
    lines = [f"P7 {result['arm']} {result['sched']} seed {result['seed']}: {result['outcome']}"]
    for row in result["per_lr"]:
        lines.append(
            f"  lr {row['lr']:g}: step0 {row['step0_loss']:.4f}, best {row['best_loss']} "
            f"at epoch {row['best_epoch']}, flags {row['flags'] or '-'}"
        )
        if row.get("burst"):
            lines.append(_burst_line(row["burst"]))
    leg = result.get("seed_leg") or {}
    lines.append(f"  seed leg: {leg.get('state', 'none')}, gap {leg.get('seed_gap')}")
    if result["outcome"] == "decided":
        lines.append(f"  CHOSEN LR {result['chosen_lr']:g} ({result['reason']})")
        if result["extend_edge"] is not None:
            x = result["extend_edge"]
            if result["final"]:
                lines.append(
                    f"  EDGE RULE: run {x:g} in every arm's check; in Bt under both schedules, or"
                    " under the chosen schedule only once it is chosen (D-208)"
                )
            else:
                lines.append(f"  EDGE RULE HELD (D-208): {x:g} waits for a FINAL result")
        lines += [f"  note: {n}" for n in result["notes"]]
    elif result["outcome"] == "needs_decision":
        nd = result["needs_decision"]
        lines.append(f"  NEEDS A DECISION: {nd['key']}; no LR chosen")
        lines.append(f"  {nd['message']}")
    elif result["outcome"] == "stop":
        lines.append(f"  STOP (D-201): {result['stop']['message']}")
        if result["arm"] == "Bt":
            lines.append("  this also holds the schedule choice and A1's LR check (D-201)")
    elif result["outcome"] == "needs_run":
        lines.append(f"  NEEDS A RUN (D-205): {result['needs_run']['message']}")
    else:
        lines.append(f"  BUG: {result['bug']}")
    lines += [f"  seed-leg note: {n}" for n in leg.get("notes", [])]
    if not result["final"]:
        why = list(result["open_keys"])
        if leg.get("state", "none") == "none":
            why.append("no seed leg (re-run with --with-seed-gap once seed 8000 has run; D-208)")
        lines.append("  NOT FINAL: " + "; ".join(why))
    width = max(len(x) for x in lines)
    border = "+" + "-" * (width + 2) + "+"
    return "\n".join([border, *[f"| {x.ljust(width)} |" for x in lines], border])


def p7_job(
    cfg: Config,
    root: Path,
    *,
    arm: str,
    sched: str,
    seed: int,
    phase: str,
    split: Mapping[int, tuple[str, int]],
    split_sha: str,
    exclude: Sequence[str] = (),
    edge_labels: Mapping[float, str] | None = None,
    with_seed_gap: bool = False,
    nolearn_rerun: Sequence[str] = (),
) -> tuple[Path, dict[str, Any]]:
    """One P7 comparison in its own ``analysis/`` folder."""
    if (rule := cfg.get("lrcheck.edge_propagation")) != EDGE_RULE:
        raise P7Error(
            f"lrcheck.edge_propagation = {rule!r}, but this code implements {EDGE_RULE!r}"
        )
    runs_dir = root / "runs"
    no_learning_epoch = cfg.get("lrcheck.no_learning_epoch")
    v_uids = [u for u, (s, _) in split.items() if s == "V"]
    settings = flag_settings(cfg)
    seed8 = int(cfg.get("seeds.pilot")[0])
    # D-201 exit 3: a re-run replaces a first run that failed "no learning"; a second failure
    # is "reproduced" and becomes a plain veto
    firsts: dict[tuple[int, float], str] = {}
    for rid in nolearn_rerun:
        fp = pair_of(runs_dir, rid)
        frun = build_runs([fp], v_uids, settings)[0][0]
        if veto_of(frun, no_learning_epoch) != "no_learning":
            raise P7Error(f"--nolearn-rerun {rid}: that run did not fail 'no learning'")
        if (fp.meta["arm"], fp.meta["sched"], fp.meta["phase"]) != (arm, sched, phase):
            raise P7Error(f"--nolearn-rerun {rid}: another arm, schedule or phase")
        firsts[(int(fp.meta["seed"]), fp.lr)] = rid
    excl = [*exclude, *firsts.values()]
    pairs, skipped = find_runs(runs_dir, arm=arm, sched=sched, seed=seed, phase=phase, exclude=excl)
    if not pairs:
        raise P7Error(f"no finished training runs for {arm} {sched} seed {seed} in {runs_dir}")
    extended = check_grid(
        [p.lr for p in pairs],
        cfg.get("lrcheck.grid"),
        cfg.get("lrcheck.edge_values"),
        edge_labels or {},
    )
    lr_runs, uids, table, curves = build_runs(pairs, v_uids, settings)
    train_ids_check(pairs, table)
    reproduced9 = []
    for (s, lr), rid in firsts.items():
        if s != seed:
            continue
        rerun = next((r for r in lr_runs if float(r.lr) == lr), None)
        if rerun is None:
            raise P7Error(f"--nolearn-rerun {rid}: no finished re-run at lr {lr:g}")
        if veto_of(rerun, no_learning_epoch) == "no_learning":
            reproduced9.append(lr)
    pairs8: list[Pair] = []
    if with_seed_gap:
        pairs8, skipped8 = find_runs(
            runs_dir, arm=arm, sched=sched, seed=seed8, phase=phase, exclude=excl
        )
        skipped += skipped8
    analysis_id = runs.build_analysis_id(phase=phase, what=f"p7{arm.lower()}{sched[:3]}")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        inputs = {"split/SHA256SUMS": split_sha}
        for p in [*pairs, *pairs8]:
            inputs[f"{p.nll.name}/nll.csv"] = _sha(p.nll / "nll.csv")
            inputs[f"{p.train.name}/metrics.jsonl"] = _sha(p.train / "metrics.jsonl")
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="bootstrap stream bootstrap/lr_check (D-158)",
        )
        runs.write_sources(
            folder,
            [p.train.name for p in [*pairs, *pairs8]] + [p.nll.name for p in [*pairs, *pairs8]],
        )
        with (folder / "p7_curves.csv").open("x", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, ["lr", "step", "epoch", "token_loss"], lineterminator="\n")
            w.writeheader()
            w.writerows(curves)
        result: dict[str, Any] = {
            "check": "p7",
            "analysis_id": analysis_id,
            "arm": arm,
            "sched": sched,
            "seed": seed,
            "phase": phase,
            "n_val_cases": len(uids),
            "n_groups": len({split[u][1] for u in uids}),
            "edge_labels": {f"{k:g}": v for k, v in (edge_labels or {}).items()},
            "extended_by_this_arm": extended,
            "with_seed_gap": with_seed_gap,
            "nolearn_rerun": {rid: f"seed {s} lr {lr:g}" for (s, lr), rid in firsts.items()},
            "skipped_runs": skipped,
            "flag_settings": settings,
            "per_lr": table,
            # D-087/D-205: seed 8000 runs at the lowest-val-loss LR with no veto of either kind
            "lowest_val_loss_lr": lowest_val_loss_lr(
                lr_runs, no_learning_epoch, pool=[float(v) for v in cfg.get("lrcheck.grid")]
            ),
            "seed_leg": {"state": "none"},
        }
        runs8_list: list[LRRun] = []
        table8: list[dict[str, Any]] = []
        if pairs8:
            runs8_list, _, table8, _ = build_runs(pairs8, v_uids, settings)
            train_ids_check(pairs8, table8)
            result["seed8000_runs"] = table8
        faults = stopping_faults(((seed, table), (seed8, table8)))
        outcome: dict[str, Any] | None = None
        if faults:
            outcome = {
                "outcome": "bug",
                "bug": "D-201 fault check failed: "
                + "; ".join(faults)
                + " (fix it, re-run the affected runs once; the same fault again -> ask the user)",
            }
        leg = None
        if outcome is None:  # D-201: the bug signature on seed 9000 stops before the seed leg
            v9 = {float(r.lr): veto_of(r, no_learning_epoch) for r in lr_runs}
            try:
                no_learning_stop(
                    {lr: v for lr, v in v9.items() if v is not None},
                    [lr for lr, v in v9.items() if v is None],
                    reproduced9,
                )
            except LRCheckStop as e:
                outcome = {"outcome": "stop", "stop": {"lr": e.lr, "message": str(e)}}
        if outcome is None and with_seed_gap:
            repro8 = []
            for (s, lr), _rid in firsts.items():
                r8 = next((r for r in runs8_list if float(r.lr) == lr), None)
                if (
                    s == seed8
                    and r8 is not None
                    and veto_of(r8, no_learning_epoch) == "no_learning"
                ):
                    repro8.append(lr)
            try:
                leg = seed_leg(
                    lr_runs,
                    {float(r.lr): r for r in runs8_list},
                    original_grid=cfg.get("lrcheck.grid"),
                    no_learning_epoch=no_learning_epoch,
                    nolearn8_reproduced=repro8,
                )
                result["seed_leg"] = {
                    k: ({f"{a:g}": b for a, b in v.items()} if k == "extra_vetoes" else v)
                    for k, v in leg.items()
                }
            except NeedsRun as e:
                outcome = {"outcome": "needs_run", "needs_run": {"lr": e.lr, "message": str(e)}}
            except LRCheckStop as e:
                outcome = {"outcome": "stop", "stop": {"lr": e.lr, "message": str(e)}}
        if outcome is None:
            outcome = decide(
                cfg,
                lr_runs,
                uids=uids,
                groups={u: split[u][1] for u in uids},
                extended_by_this_arm=extended,
                leg=leg,
                no_learning_reproduced=reproduced9,
            )
        result |= outcome
        result["open_keys"] = open_keys(cfg)
        result["final"] = (
            not result["open_keys"]
            and result["outcome"] == "decided"
            and result["seed_leg"]["state"] in ("gap", "case_noise_fallback")
        )
        (folder / "p7_result.json").write_text(
            json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
        )
        say(box(result))
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.p7", description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("Bt", "A1", "A15"), required=True)
    p.add_argument("--sched", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--seed", type=int, default=None, help="default seeds.pilot[1] = 9000 (D-087)")
    p.add_argument("--phase", default="pilot")
    p.add_argument("--exclude", nargs="*", default=[], help="run IDs to leave out (duplicates)")
    p.add_argument(
        "--edge",
        action="append",
        default=[],
        metavar="VALUE:LABEL",
        help=f"where each extra edge value came from, LABEL in {EDGE_LABELS} (D-208)",
    )
    p.add_argument(
        "--with-seed-gap", action="store_true", help="read the seed-8000 runs (D-087, D-205)"
    )
    p.add_argument(
        "--nolearn-rerun",
        nargs="*",
        default=[],
        metavar="FIRST_RUN_ID",
        help="first run(s) that failed 'no learning' and were re-run once (D-201)",
    )
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.train import load_cfg

    cfg = load_cfg(a.arm)
    seed = a.seed if a.seed is not None else cfg.get("seeds.pilot")[1]
    root = a.server_root or Path(cfg.get("paths.server_root"))
    split_folder = M.frozen_split(cfg, root)
    try:
        _, result = p7_job(
            cfg,
            root,
            arm=a.arm,
            sched=a.sched,
            seed=seed,
            phase=a.phase,
            split=groups_of(split_folder),
            split_sha=cfg.get("frozen.split")["sha256"],
            exclude=a.exclude,
            edge_labels=parse_edges(a.edge),
            with_seed_gap=a.with_seed_gap,
            nolearn_rerun=a.nolearn_rerun,
        )
    except (P7Error, StatsError) as e:
        print(f"P7 STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return EXIT[result["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
