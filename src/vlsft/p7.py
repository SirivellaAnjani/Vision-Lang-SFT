"""P7: the LR-check decision from finished runs (guide §4; D-057, D-067, D-087, D-098, D-163).

An analysis job (rule 27; D-144 ``analysis/<ID>/`` with a ``SOURCES`` file). For one arm, one
schedule and one seed it finds every finished LR-check training run (``train_meta.json``) and its
F5 job (``nll.csv``: step, case_id, nll_sum, n_tokens; step 0 = the base reference), computes the
D-067 flags from the training run's ``metrics.jsonl``, builds one ``LRRun`` per LR and calls
M2's rule through ``vlsft.stats.params.lr_check`` (``lrcheck.*`` keys, D-037 duplicate groups from
the frozen split as the resampling unit, D-163).

Outcomes, each written to ``p7_result.json`` and printed in a box:
- ``decided``: the chosen LR (exit 0). ``final`` is false while any ``lrcheck.*`` key is open;
- ``needs_decision``: a branch no decision covers yet (G1-G5, M2 Ask 2) (exit 2);
- ``bug``: every LR vetoed, D-067 (exit 3).

    python -m vlsft.p7 --arm Bt --sched cosine            # seed 9000 (D-087)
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
from vlsft.stats.errors import LRCheckBug, NeedsDecision, StatsError
from vlsft.stats.lrcheck import LRRun

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p7")
GAP_KEYS = (  # M2 spec §4.3: the LR-rule gaps, open until Ask 2
    "lrcheck.vetoed_default",
    "lrcheck.single_survivor",
    "lrcheck.edge_value_loses",
    "lrcheck.step_down_no_unflagged_lower",
    "lrcheck.step_down_extended_grid",
    "lrcheck.seed_gap_definition",
)
EXIT = {"decided": 0, "needs_decision": 2, "bug": 3}


class P7Error(RuntimeError):
    """The run folders don't make one clean LR check (missing, duplicate or mismatched runs)."""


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
) -> tuple[frozenset[str], dict[str, Any]]:
    """D-067's four flags (guide §4 item 4). Only ``nan_inf`` vetoes; ``rising_ma`` can move the
    LR through D-098; ``clip_gt_50`` and ``spike`` are report-only."""
    flags: set[str] = set()
    detail: dict[str, Any] = {"n_logged_steps": len(recs)}
    bad = [r["step"] for r in recs if not _finite(r["loss"]) or not _finite(r.get("grad_norm", 0))]
    if bad:
        flags.add("nan_inf")
    detail["nan_inf_steps"] = bad[:10]

    # rising_ma: the ma_window-step moving average rises rise_run logged steps in a row, after
    # warm-up (strictness and the window's start are flagged config keys)
    keep = [r for r in recs if r["step"] > warmup_steps] if window_after_warmup else list(recs)
    loss = np.array([float(r["loss"]) for r in keep], dtype=float)
    steps = [r["step"] for r in keep]
    best_run, run_len, run_end = 0, 0, None
    if loss.size >= ma_window + 1:
        ma = np.convolve(loss, np.ones(ma_window) / ma_window, mode="valid")
        for k in range(1, ma.size):
            step = steps[k + ma_window - 1]
            up = ma[k] > ma[k - 1] if strict else ma[k] >= ma[k - 1]
            run_len = run_len + 1 if (up and step > warmup_steps) else 0
            if run_len > best_run:
                best_run, run_end = run_len, step
    if best_run >= rise_run:
        flags.add("rising_ma")
    detail["rising_ma_longest_run"] = best_run
    detail["rising_ma_run_ends_at_step"] = run_end

    # clip_gt_50: share of logged steps whose pre-clip grad norm exceeds max_grad_norm
    norms = [float(r["grad_norm"]) for r in recs if _finite(r.get("grad_norm"))]
    share = sum(g > max_grad_norm for g in norms) / len(norms) if norms else None
    if share is not None and share > clip_share:
        flags.add("clip_gt_50")
    detail["clipped_share"] = share

    # spike: loss above the running mean + spike_sd running SDs (Wortsman et al.), after warm-up
    post = np.array([float(r["loss"]) for r in recs if r["step"] > warmup_steps], dtype=float)
    post_steps = [r["step"] for r in recs if r["step"] > warmup_steps]
    spikes = []
    for i in range(spike_window, post.size):
        prev = post[i - spike_window : i]
        sd = float(prev.std(ddof=1))
        if sd > 0 and post[i] > prev.mean() + spike_sd * sd:
            spikes.append(post_steps[i])
    if spikes:
        flags.add("spike")
    detail["spike_steps"] = spikes[:20]
    detail["n_spikes"] = len(spikes)
    return frozenset(flags), detail


def flag_settings(cfg: Config) -> dict[str, Any]:
    return {
        "ma_window": cfg.get("lrcheck.flags.ma_window"),
        "rise_run": cfg.get("lrcheck.flags.ma_rise_run"),
        "strict": cfg.get("lrcheck.flags.ma_rise_strict"),
        "window_after_warmup": cfg.get("lrcheck.flags.ma_window_after_warmup"),
        "clip_share": cfg.get("lrcheck.flags.clip_share"),
        "spike_sd": cfg.get("lrcheck.flags.spike_sd"),
        "spike_window": cfg.get("lrcheck.flags.spike_window"),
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
        if folder.name in exclude:
            skipped.append(f"{folder.name}: excluded (--exclude)")
            continue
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
        status = runs.read_status(folder)
        if status == runs.RUNNING:
            raise P7Error(f"{folder.name} is still running")
        if status != runs.DONE:
            skipped.append(f"{folder.name}: {status}")
            continue
        trains.setdefault(float(meta["lr"]), []).append(folder)
    selected = {f.name for folders in trains.values() for f in folders}
    nlls: dict[str, list[Path]] = {}
    for rm in sorted(runs_dir.glob("*/run_meta.json")):
        folder = rm.parent
        if _stage(folder.name) != "nll" or folder.name in exclude:
            continue
        parent = json.loads(rm.read_text(encoding="utf-8")).get("parent_run")
        if parent not in selected:  # another arm, schedule or seed: never blocks this check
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
    pairs = []
    for lr, folders in sorted(trains.items()):
        if len(folders) > 1:
            names = ", ".join(f.name for f in folders)
            raise P7Error(
                f"LR {lr}: {len(folders)} finished training runs ({names}); --exclude one"
            )
        train = folders[0]
        found = nlls.get(train.name, [])
        if len(found) != 1:
            raise P7Error(
                f"{train.name}: {len(found)} finished F5 (V) jobs; need exactly one "
                f"(run python -m vlsft.nll --train-run, or --exclude a duplicate)"
            )
        meta = json.loads((train / "train_meta.json").read_text(encoding="utf-8"))
        pairs.append(Pair(lr=lr, train=train, nll=found[0], meta=meta))
    if not pairs:
        raise P7Error(f"no finished training runs for {arm} {sched} seed {seed} in {runs_dir}")
    return pairs, skipped


def check_grid(
    lrs: Sequence[float], grid: Sequence[float], edges: Mapping[str, float], edge_from: str | None
) -> bool:
    """The LRs cover the grid, extras are edge values only; returns ``extended_by_this_arm``."""
    have, want = {float(x) for x in lrs}, {float(x) for x in grid}
    if missing := sorted(want - have):
        raise P7Error(f"no finished run for grid LR(s) {missing}; the rule needs every one")
    extra = sorted(have - want)
    if bad := [x for x in extra if x not in {float(v) for v in edges.values()}]:
        raise P7Error(f"LR(s) {bad} are neither in lrcheck.grid nor lrcheck.edge_values")
    if extra and edge_from is None:
        raise P7Error(
            f"edge value(s) {extra} present: say whose edge win added them "
            "(--edge-from this_arm | other_arm; guide §4 item 7)"
        )
    if not extra and edge_from is not None:
        raise P7Error("--edge-from given but no edge value was run")
    return edge_from == "this_arm"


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
        flags, detail = flags_from_log(
            train_records(p.train / "metrics.jsonl"),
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
            }
        )
    return out, uids, table, curves


def groups_of(split_folder: Path) -> dict[int, tuple[str, int]]:
    """uid -> (slice, D-037 group id) from a frozen ``split.csv``."""
    with (split_folder / "split.csv").open(encoding="utf-8") as fh:
        return {int(r["uid"]): (r["slice"], int(r["group_id"])) for r in csv.DictReader(fh)}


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
    with_seed_gap: bool,
) -> dict[str, Any]:
    """Call M2's rule; turn every outcome into a result dict (never a silent crash)."""
    from vlsft.stats import params

    try:
        seed_gap = None
        if with_seed_gap:
            definition = cfg.get("lrcheck.seed_gap_definition")  # G5: raises while "???"
            raise P7Error(
                f"lrcheck.seed_gap_definition is now {definition!r}: compute the gap in vlsft.p7 "
                "before using it"
            )
        d = params.lr_check(
            cfg,
            lr_runs,
            seed_gap=seed_gap,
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
    return {
        "outcome": "decided",
        "chosen_lr": d.chosen_lr,
        "reason": d.reason,
        "extend_edge": d.extend_edge,
        "vetoed": {f"{k:g}": v for k, v in d.vetoed.items()},
        "best": {f"{k:g}": {"epoch": v[0], "loss": v[1]} for k, v in d.best.items()},
        "comparisons": {
            _fmt_pair(k): {"diff": v[0], "low": v[1], "high": v[2], "clearly_better": v[3]}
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
    if result["outcome"] == "decided":
        lines.append(f"  CHOSEN LR {result['chosen_lr']:g} ({result['reason']})")
        if result["extend_edge"] is not None:
            lines.append(f"  EDGE RULE: run one more value, {result['extend_edge']:g}")
        lines += [f"  note: {n}" for n in result["notes"]]
    elif result["outcome"] == "needs_decision":
        nd = result["needs_decision"]
        lines.append(f"  NEEDS A DECISION: {nd['key']} (M2 Ask 2); no LR chosen")
        lines.append(f"  {nd['message']}")
    else:
        lines.append(f"  BUG (D-067): {result['bug']}")
    if not result["final"]:
        lines.append("  NOT FINAL: open lrcheck keys (D-094): " + "; ".join(result["open_keys"]))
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
    edge_from: str | None = None,
    with_seed_gap: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """One P7 comparison in its own ``analysis/`` folder."""
    pairs, skipped = find_runs(
        root / "runs", arm=arm, sched=sched, seed=seed, phase=phase, exclude=exclude
    )
    extended = check_grid(
        [p.lr for p in pairs], cfg.get("lrcheck.grid"), cfg.get("lrcheck.edge_values"), edge_from
    )
    v_uids = [u for u, (s, _) in split.items() if s == "V"]
    lr_runs, uids, table, curves = build_runs(pairs, v_uids, flag_settings(cfg))
    analysis_id = runs.build_analysis_id(phase=phase, what=f"p7{arm.lower()}{sched[:3]}")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        inputs = {"split/SHA256SUMS": split_sha}
        inputs |= {f"{p.nll.name}/nll.csv": _sha(p.nll / "nll.csv") for p in pairs}
        inputs |= {f"{p.train.name}/metrics.jsonl": _sha(p.train / "metrics.jsonl") for p in pairs}
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="bootstrap stream bootstrap/lr_check (D-158)",
        )
        runs.write_sources(folder, [p.train.name for p in pairs] + [p.nll.name for p in pairs])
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
            "extended_by_this_arm": extended,
            "with_seed_gap": with_seed_gap,
            "skipped_runs": skipped,
            "flag_settings": flag_settings(cfg),
            "per_lr": table,
            # D-087 option (d): seed 8000 runs once at the lowest-val-loss LR (not vetoed)
            "lowest_val_loss_lr": min(
                (r for r in table if r["best_loss"] is not None and "nan_inf" not in r["flags"]),
                key=lambda r: r["best_loss"],
                default={"lr": None},
            )["lr"],
        }
        result |= decide(
            cfg,
            lr_runs,
            uids=uids,
            groups={u: split[u][1] for u in uids},
            extended_by_this_arm=extended,
            with_seed_gap=with_seed_gap,
        )
        result["open_keys"] = open_keys(cfg)
        result["final"] = not result["open_keys"]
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
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--sched", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--seed", type=int, default=None, help="default seeds.pilot[1] = 9000 (D-087)")
    p.add_argument("--phase", default="pilot")
    p.add_argument("--exclude", nargs="*", default=[], help="run IDs to leave out (duplicates)")
    p.add_argument("--edge-from", choices=("this_arm", "other_arm"), default=None)
    p.add_argument(
        "--with-seed-gap", action="store_true", help="use the seed-8000 gap (needs G5 decided)"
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
            edge_from=a.edge_from,
            with_seed_gap=a.with_seed_gap,
        )
    except (P7Error, StatsError) as e:
        print(f"P7 STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return EXIT[result["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
