"""Main-run generation and scoring as one job (CLAUDE.md rule 12; track main-gen-score, 2026-11-30).

Each pass is still its own job and run folder (rule 27): ``python -m vlsft.generate`` per pass,
``score/score.py gen`` per generation run (in ``envs/score``, chained with ``--cache-from``), and
for the V stage the frozen D-231 read ``python -m vlsft.d023_read --mode final``. This driver
picks the checkpoints, runs the jobs on both GPUs, writes one report
``analysis/main-mgen<stage>-<time>/main_gen_summary.txt`` + ``main_gen_result.json``, and pushes.

1. **Models and checkpoints** (D-031, D-141 item 4): for each arm and each seed in ``seeds.main``,
   the one finished phase-``main`` training run at the arm's decided LR and schedule (D-262), with
   its F5 job; the checkpoint is the lowest teacher-forced V loss over the half-epoch checkpoints,
   by P7's own reader (``vlsft.p7.build_runs``; ties -> the earlier checkpoint). D-055's
   pre-registered merger-1e-4 run (``run_kind`` set) is never picked (D-055: "never used to choose
   a model"). Every run must have all its half-epoch checkpoints, including the final one (e5,
   D-238's pre-flight).
2. **Stage V** (plan §13.2; D-231 item 2: "the final models' five seeds on V, both conditions,
   before the test set opens"): A1 with its image and without (type (i)), plus D-073's
   identical-settings rerun of A1's real-image pass on the same card (``--repeat 2``), for ε;
   and Bt in its own condition, generated (not scored) for D-093's cap read in every arm.
   If a pass in its arm's trained condition (A1 with image, Bt without; D-113) is above D-093's
   cap-hit rate, scoring is held until each hit is inspected
   (``--score-from <ID> --cap-inspected``), so the cap can still change before V is scored;
   the read is recomputed from the passes on every run, and V is never scored while a gated
   pass is missing (failed or not run).
   All passes of a seed, both arms, run on one card (D-073: the rerun on its original's card;
   no card difference inside a seed's type (i) or type (ii) pair). Seeds go to the card with the
   fewest passes so far; with 5 seeds on 2 cards one card gets 3 seeds (about 1.5x the other's
   work: about 20-30 min longer for V), the price of keeping each seed on one card.
3. **Stage T** (T20 + T10, D-196): only with ``--f6-tag``, the hash of the user's F6 tag of the
   analysis plan (plan §17: "F6, final tag, before any main-run test output"). A1 real and no
   image, Bt in its own condition, at the pick and at the final checkpoint e5 (D-238, report-only;
   not repeated when the pick is e5), plus the Stage-T medoid (D-149, D-185), donor
   ``opposite_label``/``same_label`` (D-039, D-255), D-055 merger-1e-4 pick-only passes (D-281),
   and the D-255 §7.11 merger linear probe (``vlsft.probe``). Teacher-forced ``dlogP``
   (``vlsft.nll``) and N5 flip (D-110, D-122) remain separate jobs (listed in the report).
4. **Cap-hit / empty counts** (D-093, D-240): read from each pass's ``gen_summary.json``.
5. **Scoring** in ``envs/score`` at stage ``main`` (refuses until P2's scoring keys are decided,
   D-262): one job per generation run, sequentially on ``gpus[0]`` by default
   (``scoring.parallel_cards`` false), or in parallel card waves when ``scoring.parallel_cards``
   is true (after §3.9 B1c check); each wave reads every earlier completed wave's pair caches.
6. **D-231 read** (V stage only): ``vlsft.d023_read --mode final`` on the ten A1 primary passes'
   score runs (never the rerun).

Every step runs under the stall watchdog (rule 36, ``vlsft.watchdog``); a stopped or failed step's
run folders (announced through ``VLSFT_JOB_ANNOUNCE``) are marked ``failed``, never left
``running``. The in-process model pick (it reads NFS) runs under a warn-only heartbeat. Pushing
comes after STATUS and the report are final, warns only, and skips folders already in the results
clone; a job stopped by a signal pushes nothing, and the next ``--score-from`` job pushes them.

    python -m vlsft.main_gen --stage V --gpus 0 1
    python -m vlsft.main_gen --stage V --gpus 0 1 --no-score          # before P2 has passed
    python -m vlsft.main_gen --stage V --gpus 0 1 --score-from <that job's analysis ID>
    python -m vlsft.main_gen --stage T --gpus 0 1 --f6-tag <40-hex hash> \\
        --v-from <V job ID> --donor-map <donor_maps run ID>
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, watchdog
from vlsft.p2 import _ignore_stop_signals, _restore_signals

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("main_gen")
SCORE_ENV = "/opt/dlproject/envs/score"  # D-173 (code/CLAUDE.md)
ARMS = ("A1", "Bt")
OWN_CONDITION = {"A1": "real", "Bt": "no_image"}
STAGE_PASSES = {  # per arm: the (condition, repeat) passes of each stage
    "V": {"A1": (("real", None), ("no_image", None), ("real", 2)), "Bt": (("no_image", None),)},
    "T": {"A1": (("real", None), ("no_image", None)), "Bt": (("no_image", None),)},
}
STAGE_SLICES = {"V": ("V",), "T": ("T20", "T10")}
NOT_BUILT_T = (
    "teacher-forced dlogP driver call (run vlsft.nll --condition opposite_label|same_label "
    "--slice T; D-255 §7.10)",
    "N5 flip (D-110, D-122; C-2)",
)
F6_RE = re.compile(r"^[0-9a-f]{40}$")
# Every config key the score job reads (score/score.py, score/vlsft_score/; a drift test checks).
# At stage main a non-final key refuses on read (D-262), so the driver checks them up front: a
# chain must not generate for hours and then fail at its first scoring job.
SCORE_KEYS = (
    "scoring.cache.key",
    "scoring.device",
    "scoring.forms",
    "scoring.green.batch_size",
    "scoring.green.model_dir",
    "scoring.green.near_cap_margin",
    "scoring.green.none_pattern",
    "scoring.green.num_gpus",
    "scoring.green.parse_rule",
    "scoring.green.revision",
    "scoring.judge.rerun_on_parse_failure",
    "scoring.judge.rerun_scope",
    "scoring.metrics.nice_to_have",
    "scoring.models.pins",
    "scoring.models.scorers_dir",
    "scoring.offline",
    "scoring.parallel_cards",
    "scoring.radeval.commit",
    "scoring.radgraph.entity_f1",
    "scoring.radgraph.relation_conditional_view",
    "scoring.radgraph.relation_tuple",
    "scoring.references.name",
    "scoring.references.sha256",
    "scoring.references.version",
    "scoring.text.normalize_refs",
    "scoring.too_short.as_missing",
    "scoring.too_short.quantile",
)


class MainGenError(RuntimeError):
    """A main-run model, pass or step is missing, ambiguous or failed."""


def say(msg: str) -> None:
    text = f"=== {time.strftime('%H:%M:%S')} {msg}"
    print(text, flush=True)
    log.info(msg)


def check_score_keys(cfg: Any) -> None:
    """Refuse before any job if a key the score job reads is not final at stage main."""
    bad = [
        f"{k} ({leaf.status})"
        for k in SCORE_KEYS
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad:
        raise SystemExit(
            "STOP: scoring at stage main would refuse on these non-final keys (D-262): "
            + ", ".join(bad)
            + ". They are decided after P2. Nothing was run. Generate now with --no-score and "
            "score later with --score-from <that job's analysis ID>."
        )


GEN_KEYS = (
    "generation.max_new_tokens",
    "generation.batch_size",
    "generation.repetition_penalty",
    "generation.autocast_bf16",
)


PROBE_KEYS = ("seeds.ir_analysis", "analysis.final.ir_candidates")


def check_gen_ready(
    cfg: Any, stage: str, *, donor_map: str | Path | None = None, no_probe: bool = False
) -> None:
    """Refuse before any job: generation (and Stage-T probe) keys final at stage main (D-262),
    and ``vlsft.generate`` / ``vlsft.probe`` support Stage V/T flags."""
    keys = [*GEN_KEYS, *(PROBE_KEYS if stage == "T" and not no_probe else ())]
    bad = [
        f"{k} ({leaf.status})"
        for k in keys
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad:
        raise SystemExit(
            "STOP: generation at stage main would refuse on these non-final keys (D-262): "
            + ", ".join(bad)
            + ". Nothing was run."
        )
    reruns = any(rep for conds in STAGE_PASSES[stage].values() for _, rep in conds)
    gen_src = (REPO / "src" / "vlsft" / "generate.py").read_text(encoding="utf-8")
    if reruns and '"--repeat"' not in gen_src:
        raise SystemExit(
            "STOP: vlsft.generate has no --repeat option yet (D-073's rerun needs the -r2 run ID; "
            "requested from track p8-guards). Nothing was run."
        )
    if stage == "T" and donor_map is not None and '"--donor-map"' not in gen_src:
        raise SystemExit("STOP: vlsft.generate has no --donor-map option for stage T donors.")
    if stage == "T" and not no_probe and not (REPO / "src" / "vlsft" / "probe.py").is_file():
        raise SystemExit("STOP: vlsft.probe module is missing for stage T probe.")


class heartbeat:
    """Rule 36 for an in-process step: a status line every ``status_s`` and a warning (warn only;
    stopping its own process would leave no driver to record it) after ``warn_s`` with under one
    CPU-second of progress in this process."""

    def __init__(
        self,
        label: str,
        *,
        status_s: float = watchdog.STATUS_S,
        warn_s: float = watchdog.WARN_S,
        poll_s: float = watchdog.POLL_S,
        say_: Callable[[str], None] | None = None,
    ) -> None:
        self.label, self.status_s, self.warn_s, self.poll_s = label, status_s, warn_s, poll_s
        self.say = say_ or say
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        start = last_status = last_change = time.monotonic()
        last_cpu, warned = time.process_time(), False
        while not self._stop.wait(self.poll_s):
            now, cpu = time.monotonic(), time.process_time()
            if cpu >= last_cpu + watchdog.MIN_PROGRESS_S:
                last_cpu, last_change, warned = cpu, now, False
            if now - last_status >= self.status_s:
                last_status = now
                self.say(f"[{self.label}] still running: {(now - start) / 60:.0f} min")
            if now - last_change >= self.warn_s and not warned:
                warned = True
                self.say(
                    f"STALL WARNING [{self.label}]: no CPU progress for "
                    f"{self.warn_s / 60:.0f} min (an NFS read may hang; warn only)"
                )

    def __enter__(self) -> heartbeat:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def _pass_key(x: Any) -> tuple[str, int, str, str, int | None, str, bool]:
    if isinstance(x, Mapping):
        return (
            str(x["arm"]),
            int(x["seed"]),
            str(x["slice"]),
            str(x["condition"]),
            x.get("repeat"),
            str(x["view"]),
            bool(x.get("is_d055", False)),
        )
    return (x.arm, x.seed, x.slice, x.condition, x.repeat, x.view, bool(x.is_d055))


def missing_passes(
    models: Sequence[Mapping[str, Any]],
    gens: Sequence[Mapping[str, Any]],
    stage: str,
    *,
    medoid: bool | None = None,
    donor_map: str | Path | None = None,
    d055_model: Mapping[str, Any] | None = None,
) -> list[str]:
    """Planned passes of ``stage`` with no finished (``result == 'done'``) pass in ``gens``
    (re-check 2 M-1)."""
    done = {_pass_key(g) for g in gens if g.get("result") == "done" and g.get("gen_run")}
    planned = plan_passes(models, stage, medoid=medoid, donor_map=donor_map, d055_model=d055_model)
    return [p.label for p in planned if _pass_key(p) not in done]


def gated_unread(
    models: Sequence[Mapping[str, Any]], gens: Sequence[Mapping[str, Any]]
) -> list[str]:
    """D-093's read needs every gated V pass (each arm's trained condition): the planned ones
    with no finished pass (failed, stopped or never run), as labels (re-check C-1)."""
    done = {_pass_key(g) for g in gens if g.get("result") == "done" and g.get("n")}
    return [
        p.label
        for p in plan_passes(models, "V")
        if p.slice == "V" and p.condition == OWN_CONDITION[p.arm] and _pass_key(p) not in done
    ]


def check_v_stage(root: Path, v_id: str, *, cap_inspected: bool) -> dict[str, Any]:
    """Stage T needs a finished V stage: scored, D-231 read done, D-093's cap read clean (or its
    hits inspected) (rule 15 check M-4; tightened re-check 2 m-1)."""
    folder = root / "analysis" / v_id
    rec = json.loads((folder / "main_gen_result.json").read_text("utf-8"))
    if rec.get("stage") != "V" or runs.read_status(folder) != runs.DONE:
        raise MainGenError(
            f"--v-from {v_id}: not a finished stage-V job ({runs.read_status(folder)})"
        )
    models = rec.get("models", [])
    gens = rec.get("gens", [])
    planned = plan_passes(models, "V")
    missing = missing_passes(models, gens, "V")
    problems = []
    if not models or not planned or missing:
        problems.append(f"{len(planned) - len(missing)} of {len(planned)} planned V passes done")
    a1_gen_ids = {
        g["gen_run"]
        for g in gens
        if g.get("result") == "done" and g.get("arm") == "A1" and g.get("gen_run")
    }
    done_score_gen_ids = {
        x["gen_run"]
        for x in rec.get("scores", [])
        if x.get("result") == "done" and x.get("gen_run")
    }
    if (
        not rec.get("scores")
        or any(x.get("result") != "done" for x in rec["scores"])
        or not a1_gen_ids
        or not a1_gen_ids <= done_score_gen_ids
    ):
        problems.append("V passes not (all) scored")
    if not rec.get("d023_run"):
        problems.append("no D-231 read")
    unread = gated_unread(models, gens)
    if unread:
        problems.append(f"D-093 cap read lacks {len(unread)} gated V pass(es)")
    if "cap_read" not in rec:
        problems.append("no D-093 cap read")
    if problems:  # re-check M-1: a --no-score or partial V job is not a finished V stage
        raise MainGenError(f"--v-from {v_id}: not a finished V stage: {'; '.join(problems)}")
    rate = float(rec.get("cap_rate", 0.01))
    held = list(
        dict.fromkeys(
            [
                *[c["gen_run"] for c in rec["cap_read"] if c.get("inspect")],
                *[c["gen_run"] for c in cap_read(gens, rate) if c["inspect"]],
            ]
        )
    )
    if held and not cap_inspected:
        raise MainGenError(
            f"--v-from {v_id}: D-093 cap read above the rate on {held}; inspect each hit, "
            "then pass --cap-inspected"
        )
    return rec


# ----- 1. models and checkpoints -----


def _is_sensitivity_meta(meta: Mapping[str, Any], *, merger_lr: float | None) -> bool:
    raw_mlr = meta.get("merger_lr")
    other_merger = (
        merger_lr is not None
        and raw_mlr is not None
        and not math.isclose(float(raw_mlr), merger_lr, rel_tol=1e-12, abs_tol=0.0)
    )
    return bool(meta.get("run_kind") or other_merger)


def _matching_train_meta(
    meta_path: Path, *, arm: str, seed: int, phase: str
) -> Mapping[str, Any] | None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    parts = str(meta.get("run_id", "")).split("-")
    raw_seed = meta.get("seed")
    if (
        len(parts) < 2
        or parts[1] != "train"
        or not isinstance(raw_seed, int)
        or isinstance(raw_seed, bool)
    ):
        return None
    if (meta.get("arm"), raw_seed, meta.get("phase")) != (arm, seed, phase):
        return None
    return meta


def sensitivity_runs(
    runs_dir: Path, *, arm: str, seed: int, phase: str, merger_lr: float | None
) -> list[str]:
    """Training runs of this arm/seed/phase with a ``run_kind`` (D-055's run) or a merger LR other
    than the arm's decided one: never picked (D-055: "never used to choose a model")."""
    out = []
    for meta_path in sorted(runs_dir.glob("*/train_meta.json")):
        meta = _matching_train_meta(meta_path, arm=arm, seed=seed, phase=phase)
        if meta is not None and _is_sensitivity_meta(meta, merger_lr=merger_lr):
            out.append(meta_path.parent.name)
    return out


def expected_checkpoints(meta: Mapping[str, Any]) -> list[str]:
    save, last = int(meta["save_steps"]), int(meta["max_steps"])
    if save <= 0 or last % save:
        raise MainGenError(f"{meta.get('run_id')}: max_steps {last} is not a multiple of {save}")
    return [f"checkpoint-{s}" for s in range(save, last + 1, save)]


def _pick_one_model(
    cfg: Any,
    arm: str,
    seed: int,
    pair: Any,
    v_uids: Sequence[int],
    *,
    excluded_sensitivity_runs: Sequence[str] = (),
    is_d055: bool = False,
) -> dict[str, Any]:
    """Verify checkpoints on disk and pick lowest real F5 V-loss checkpoint for one Pair."""
    from vlsft.p7 import build_runs, flag_settings
    from vlsft.p8 import checkpoint_name

    saved = json.loads((pair.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
    want = expected_checkpoints(pair.meta)
    if sorted(saved) != sorted(want):
        raise MainGenError(f"{pair.train.name}: checkpoints {sorted(saved)} != {want}")
    missing = [c for c in want if not (pair.train / "checkpoints" / c).is_dir()]
    if missing:
        raise MainGenError(f"{pair.train.name}: checkpoint folders missing: {missing}")
    _, _, table, _ = build_runs([pair], v_uids, flag_settings(cfg))
    row = table[0]
    if row["best_epoch"] is None:
        raise MainGenError(f"{pair.train.name}: no finite V loss at any checkpoint")
    pick = checkpoint_name(row["best_epoch"], int(pair.meta["steps_per_epoch"]), saved)
    out: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "train_run": pair.train.name,
        "nll_run": pair.nll.name,
        "best_epoch": row["best_epoch"],
        "best_loss": row["best_loss"],
        "checkpoint": pick,
        "final_checkpoint": want[-1],
    }
    if is_d055:
        out["run_kind"] = pair.meta.get("run_kind")
        out["merger_lr"] = pair.meta.get("merger_lr")
        out["is_d055"] = True
    else:
        out["excluded_sensitivity_runs"] = list(excluded_sensitivity_runs)
    return out


def pick_models(
    cfgs: Mapping[str, Any], root: Path, *, phase: str = "main"
) -> list[dict[str, Any]]:
    """One model per arm and seed: its training run, F5 run, picked and final checkpoints."""
    from vlsft import model as M
    from vlsft.p7 import find_runs, groups_of

    runs_dir = root / "runs"
    out = []
    for arm in ARMS:
        cfg = cfgs[arm]
        lr, sched = float(cfg.get("optim.lr")), cfg.get("sched.type")
        merger_lr = float(cfg.get("merger.lr")) if arm == "A1" else None
        v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
        for seed in cfg.get("seeds.main"):
            seed = int(seed)
            skip = sensitivity_runs(runs_dir, arm=arm, seed=seed, phase=phase, merger_lr=merger_lr)
            pairs, skipped = find_runs(
                runs_dir, arm=arm, sched=sched, seed=seed, phase=phase, exclude=skip
            )
            hit = [p for p in pairs if float(p.lr) == lr]
            if len(hit) != 1 or len(pairs) != 1:
                raise MainGenError(
                    f"{arm} s{seed}: {len(hit)} finished {phase} run(s) at LR {lr:g} {sched} "
                    f"(all LRs: {[p.lr for p in pairs]}; skipped: {skipped}); need exactly one"
                )
            out.append(
                _pick_one_model(
                    cfgs[arm], arm, seed, hit[0], v_uids, excluded_sensitivity_runs=skip
                )
            )
    return out


def pick_d055_model(
    cfgs: Mapping[str, Any],
    root: Path,
    *,
    phase: str = "main",
    seed: int = 1000,
    allow_missing: bool = False,
) -> dict[str, Any] | None:
    """Pick D-055's merger-1e-4 sensitivity run at its own lowest real F5 V-loss checkpoint
    (D-281, §14b). Refuses when missing or unfinished unless ``allow_missing=True``."""
    from vlsft import model as M
    from vlsft.p7 import groups_of, pair_of

    cfg = cfgs["A1"]
    runs_dir = root / "runs"
    lr, sched = float(cfg.get("optim.lr")), cfg.get("sched.type")
    merger_lr = float(cfg.get("merger.lr"))
    done_cands: list[str] = []
    non_done: list[tuple[str, str]] = []
    for meta_path in sorted(runs_dir.glob("*/train_meta.json")):
        meta = _matching_train_meta(meta_path, arm="A1", seed=seed, phase=phase)
        if meta is None or not _is_sensitivity_meta(meta, merger_lr=merger_lr):
            continue
        if meta.get("sched") != sched or meta.get("lr") is None:
            continue
        if not math.isclose(float(meta["lr"]), lr, rel_tol=1e-12, abs_tol=0.0):
            continue
        folder = meta_path.parent
        status = runs.read_status(folder)
        if status == runs.RUNNING:
            raise MainGenError(f"{folder.name} is still running")
        if status != runs.DONE:
            non_done.append((folder.name, status))
            continue
        done_cands.append(folder.name)
    if not done_cands:
        if allow_missing:
            return None
        if non_done:
            detail = ", ".join(f"{name} ({st})" for name, st in non_done)
            raise MainGenError(
                f"A1 s{seed}: no finished D-055 sensitivity run (found {detail}); "
                "finish D-055 or pass --no-d055"
            )
        raise MainGenError(
            f"A1 s{seed}: no D-055 sensitivity run found in {runs_dir} "
            "(D-055 'always run', D-281); run D-055 first or pass --no-d055"
        )
    if len(done_cands) > 1:
        raise MainGenError(
            f"A1 s{seed}: expected at most 1 finished D-055 sensitivity run, found {done_cands}"
        )
    v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
    pair = pair_of(runs_dir, done_cands[0])
    return _pick_one_model(cfg, "A1", seed, pair, v_uids, is_d055=True)


def _models_signature(
    models: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], tuple[str, str, str]]:
    return {
        (str(m["arm"]), int(m["seed"])): (
            str(m["train_run"]),
            str(m["checkpoint"]),
            str(m["final_checkpoint"]),
        )
        for m in models
    }


def select_score_runs(
    rec: Mapping[str, Any],
    *,
    view: str = "pick",
    arm: str | None = None,
    condition: str | None = None,
    exclude_d055: bool = True,
    require_complete: bool = True,
) -> list[str]:
    """Return done score-run IDs from a ``main_gen_result.json`` record for downstream loaders.

    Excludes D-055 sensitivity passes by default (D-055 / D-281), excludes V-stage ``repeat``
    passes, applies D-238's ``e5 -> pick`` fallback for seeds where pick == e5, and refuses
    incomplete records or missing planned/scored passes by default.
    """
    if view not in ("pick", "e5"):
        raise MainGenError(f"select_score_runs: view must be 'pick' or 'e5', got {view!r}")
    if require_complete:
        if rec.get("error"):
            raise MainGenError(f"cannot select score runs from errored record: {rec['error']}")
        if rec.get("missing_gens"):
            raise MainGenError(
                f"record is incomplete: {len(rec['missing_gens'])} missing generation pass(es)"
            )
    e5_fallback_pick = {
        (str(m["arm"]), int(m["seed"]))
        for m in rec.get("models", [])
        if m.get("checkpoint") == m.get("final_checkpoint")
    }
    stage = rec.get("stage")
    e5_conds_by_arm = {
        a_name: {c for c, rep in conds if not rep}
        for a_name, conds in STAGE_PASSES.get(stage or "T", {}).items()
    }

    def _matches(
        g_arm: str,
        g_seed: int,
        g_cond: str,
        g_view: str,
        g_repeat: Any,
        g_d055: bool,
    ) -> bool:
        if g_repeat:
            return False
        if exclude_d055 and g_d055:
            return False
        if arm is not None and g_arm != arm:
            return False
        if condition is not None and g_cond != condition:
            return False
        if view == "pick":
            return g_view == "pick"
        if g_d055:
            return False  # D-281: D-055 has pick view only
        if g_cond not in e5_conds_by_arm.get(g_arm, set()):
            return False
        want_view = "pick" if (g_arm, g_seed) in e5_fallback_pick else "e5"
        return g_view == want_view

    score_by_gen = {
        str(x["gen_run"]): str(x["score_run"])
        for x in rec.get("scores", [])
        if x.get("result") == "done" and x.get("gen_run") and x.get("score_run")
    }
    done_by_key: dict[tuple, str] = {}
    out: list[str] = []
    for g in rec.get("gens", []):
        g_arm = str(g.get("arm", ""))
        g_seed = int(g["seed"])
        g_cond = str(g.get("condition", ""))
        g_view = str(g.get("view", ""))
        g_d055 = bool(g.get("is_d055"))
        if not _matches(g_arm, g_seed, g_cond, g_view, g.get("repeat"), g_d055):
            continue
        if g.get("result") != "done" or not g.get("gen_run"):
            if require_complete:
                raise MainGenError(
                    f"matching generation pass {g_arm} s{g_seed} {g.get('slice')} {g_cond} "
                    f"{g_view} is not done ({g.get('result')})"
                )
            continue
        gid = str(g["gen_run"])
        pk = _pass_key(g)
        if pk in done_by_key and done_by_key[pk] != gid:
            raise MainGenError(f"duplicate done generation pass for {pk}: {done_by_key[pk]}, {gid}")
        done_by_key[pk] = gid
        sid = score_by_gen.get(gid)
        if sid is None:
            raise MainGenError(f"generation run {gid} has no finished score run in record")
        out.append(sid)
    if require_complete and stage in STAGE_PASSES and rec.get("models"):
        planned = plan_passes(
            rec["models"],
            stage,
            donor_map=rec.get("donor_map"),
            d055_model=rec.get("d055_model"),
        )
        missing_planned = [
            p.label
            for p in planned
            if _matches(p.arm, p.seed, p.condition, p.view, p.repeat, p.is_d055)
            and _pass_key(p) not in done_by_key
        ]
        if missing_planned:
            raise MainGenError(
                f"record lacks {len(missing_planned)} planned pass(es) for view={view!r}: "
                + "; ".join(missing_planned[:5])
            )
    return list(dict.fromkeys(out))


# ----- 2-3. the passes -----


@dataclass(frozen=True)
class Pass:
    arm: str
    seed: int
    train_run: str
    checkpoint: str
    slice: str
    condition: str
    repeat: int | None
    view: str  # "pick" or "e5" (D-238)
    donor_map: str | None = None
    is_d055: bool = False

    @property
    def label(self) -> str:
        r = f" r{self.repeat}" if self.repeat else ""
        tag = " D-055" if self.is_d055 else ""
        where = f"{self.slice} {self.condition}{r} {self.view}{tag} {self.checkpoint}"
        return f"{self.arm} s{self.seed} {where}"


def _donor_map_id(donor_map: str | Path | None) -> str | None:
    if donor_map is None:
        return None
    return Path(donor_map).name


def plan_passes(
    models: Sequence[Mapping[str, Any]],
    stage: str,
    *,
    medoid: bool | None = None,
    donor_map: str | Path | None = None,
    d055_model: Mapping[str, Any] | None = None,
) -> list[Pass]:
    """Every pass of the stage, in a fixed order (seed, slice, view, condition)."""
    out = []
    donor_id = _donor_map_id(donor_map) if stage == "T" else None
    use_medoid = (stage == "T") if medoid is None else (bool(medoid) and stage == "T")
    for m in sorted(models, key=lambda m: (m["seed"], ARMS.index(m["arm"]))):
        conds = STAGE_PASSES[stage].get(m["arm"], ())
        views = [("pick", m["checkpoint"])]
        if stage == "T" and m["final_checkpoint"] != m["checkpoint"]:
            views.append(("e5", m["final_checkpoint"]))  # D-238; not repeated when pick = e5
        for slice_ in STAGE_SLICES[stage]:
            for view, ckpt in views:
                for cond, rep in conds:
                    out.append(
                        Pass(m["arm"], m["seed"], m["train_run"], ckpt, slice_, cond, rep, view)
                    )
                if view == "pick" and m["arm"] == "A1":
                    if use_medoid:
                        out.append(
                            Pass(
                                "A1",
                                m["seed"],
                                m["train_run"],
                                ckpt,
                                slice_,
                                "medoid",
                                None,
                                "pick",
                            )
                        )
                    if donor_id is not None:
                        for dcond in ("opposite_label", "same_label"):
                            out.append(
                                Pass(
                                    "A1",
                                    m["seed"],
                                    m["train_run"],
                                    ckpt,
                                    slice_,
                                    dcond,
                                    None,
                                    "pick",
                                    donor_map=donor_id,
                                )
                            )
    if stage == "T" and d055_model is not None:
        # D-281 §14b: 4 passes only (T20 + T10 x real/no_image at D-055's own F5 pick).
        for slice_ in STAGE_SLICES["T"]:
            for cond in ("real", "no_image"):
                out.append(
                    Pass(
                        "A1",
                        int(d055_model["seed"]),
                        str(d055_model["train_run"]),
                        str(d055_model["checkpoint"]),
                        slice_,
                        cond,
                        None,
                        "pick",
                        is_d055=True,
                    )
                )
    return out


def _pinned_cards(
    done_gens: Sequence[Mapping[str, Any]],
) -> tuple[dict[int, str], str | None]:
    """Extract per-seed and D-055 card affinity from carried ``done`` passes (D-073 / M-3)."""
    by_seed: dict[int, set[str]] = {}
    d055_cards: set[str] = set()
    for g in done_gens:
        gpu = g.get("gpu")
        if gpu is None:
            continue
        gpu_s = str(gpu)
        if g.get("is_d055"):
            d055_cards.add(gpu_s)
        else:
            by_seed.setdefault(int(g["seed"]), set()).add(gpu_s)
    pinned_seeds: dict[int, str] = {}
    for seed, cards in by_seed.items():
        if len(cards) > 1:
            raise MainGenError(
                f"D-073 card affinity violated in earlier job: seed {seed} already spans cards "
                f"{sorted(cards)}"
            )
        pinned_seeds[seed] = next(iter(cards))
    if len(d055_cards) > 1:
        raise MainGenError(
            f"D-073 card affinity violated in earlier job: D-055 passes already span cards "
            f"{sorted(d055_cards)}"
        )
    return pinned_seeds, (next(iter(d055_cards)) if d055_cards else None)


def lanes(
    passes: Sequence[Pass],
    gpus: Sequence[str],
    *,
    pinned_seeds: Mapping[int, str] | None = None,
    pinned_d055: str | None = None,
) -> dict[str, list[Pass]]:
    """One group per seed, both arms, all on one card (D-073: the rerun on its original's card;
    no card difference inside a seed's type (i) or type (ii) pair, re-check M-3). Seeds go, in
    ascending order, to the card with the fewest passes so far (ties: the first card); each card
    runs its seeds in order. D-055 sensitivity passes run together on the lightest card (D-281).

    When ``pinned_seeds`` or ``pinned_d055`` is supplied (e.g. from ``--fill-from``), pinned groups
    stay on their original card and refuse if that card is absent from ``gpus``."""
    groups: dict[int, list[Pass]] = {}
    d055_passes: list[Pass] = []
    for p in passes:
        if p.is_d055:
            d055_passes.append(p)
        else:
            groups.setdefault(p.seed, []).append(p)
    gpu_set = set(gpus)
    load = dict.fromkeys(gpus, 0)
    out: dict[str, list[Pass]] = {g: [] for g in gpus}
    pin_s = dict(pinned_seeds or {})
    unpinned: list[int] = []
    for seed in sorted(groups):
        if seed in pin_s:
            card = pin_s[seed]
            if card not in gpu_set:
                raise MainGenError(
                    f"D-073 card affinity: seed {seed} ran on cuda:{card} in the earlier job, "
                    f"which is not in --gpus {list(gpus)}"
                )
            out[card].extend(groups[seed])
            load[card] += len(groups[seed])
        else:
            unpinned.append(seed)
    if d055_passes and pinned_d055 is not None:
        if pinned_d055 not in gpu_set:
            raise MainGenError(
                f"D-073 card affinity: D-055 ran on cuda:{pinned_d055} in the earlier job, "
                f"which is not in --gpus {list(gpus)}"
            )
        out[pinned_d055].extend(d055_passes)
        load[pinned_d055] += len(d055_passes)
    for seed in unpinned:
        g = min(gpus, key=lambda x: (load[x], gpus.index(x)))
        out[g].extend(groups[seed])
        load[g] += len(groups[seed])
    if d055_passes and pinned_d055 is None:
        g = min(gpus, key=lambda x: (load[x], gpus.index(x)))
        out[g].extend(d055_passes)
    return {g: ps for g, ps in out.items() if ps}


def gen_cmd(p: Pass, root: Path) -> list[str]:
    cmd = [sys.executable, "-m", "vlsft.generate", "--train-run", str(root / "runs" / p.train_run)]
    cmd += ["--checkpoint", p.checkpoint, "--slice", p.slice, "--condition", p.condition]
    if p.donor_map:
        cmd += ["--donor-map", str(root / "runs" / p.donor_map)]
    return cmd + (["--repeat", str(p.repeat)] if p.repeat else [])


def score_cmd(gen_id: str, cache_from: Sequence[str], out_file: Path, gpu: str) -> list[str]:
    """One scoring job at stage main (no ``--pilot``); score.py sets CUDA from ``--device``."""
    from vlsft.p2 import score_python_prefix

    cmd = [*score_python_prefix(), str(REPO / "score" / "score.py"), "--stage", "main"]
    cmd += ["--device", f"cuda:{gpu}", "--out-file", str(out_file), "gen", "--runs", gen_id]
    return cmd + (["--cache-from", *cache_from] if cache_from else [])


# ----- running one watched step -----

STOPPED: list[str] = []  # run folders this driver marked failed
_STOP_LOCK = threading.Lock()
ABORT = threading.Event()  # set when the driver is stopped: every lane stops its running step


class Aborted(RuntimeError):
    """The driver was stopped (signal or another lane's stall) while this step ran."""


def _probe(pid: int) -> float | None:
    """The watchdog's CPU probe, which also stops the step when the driver aborts (it runs in
    ``run_watched``'s loop, whose exception path stops the step's process group)."""
    if ABORT.is_set():
        raise Aborted("the driver is stopping")
    return watchdog.tree_cpu_seconds(pid)


def mark_announced(announce: Path, reason: str) -> list[str]:
    """Mark every folder a stopped step announced as failed, if it still says ``running``."""
    text = announce.read_text(encoding="utf-8") if announce.is_file() else ""
    marked = []
    for line in dict.fromkeys(x.strip() for x in text.splitlines() if x.strip()):
        folder = Path(line)
        if (folder / runs.STATUS_FILE).is_file() and runs.read_status(folder) == runs.RUNNING:
            status = f"failed: {reason}".splitlines()[0][:300]
            runs.set_status(folder, status)
            marked.append(folder.name)
    with _STOP_LOCK:
        STOPPED.extend(marked)
    for name in marked:
        try:
            say(f"marked {name} failed ({reason})")
        except OSError:  # a closed terminal
            pass
    return marked


def run_step(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    label: str,
    watched: Callable[..., tuple[int, float]] = watchdog.run_watched,
    poll_s: float = watchdog.POLL_S,
) -> tuple[Path | None, float]:
    """Run one job watched (rule 36); return the folder it wrote to ``--out-file`` (None on
    failure) and its seconds. A failed, stalled or interrupted job's folder never stays running."""
    fd, out = tempfile.mkstemp(prefix="mgen-out-", suffix=".txt")
    os.close(fd)
    fd, ann = tempfile.mkstemp(prefix="mgen-ann-", suffix=".txt")
    os.close(fd)
    cmd = list(cmd)
    if "--out-file" not in cmd:
        cmd += ["--out-file", out]
    else:
        cmd[cmd.index("--out-file") + 1] = out
    try:
        rc, secs = watched(
            cmd,
            env={**env, runs.ANNOUNCE_ENV: ann},
            log_file=log_file,
            cwd=REPO,
            label=label,
            say=say,
            cpu_probe=_probe,
            poll_s=poll_s,
        )
        text = Path(out).read_text("utf-8").strip()
        if rc or not text:
            mark_announced(Path(ann), f"exit {rc}; the step ended without marking its folder")
            return None, secs
        return Path(text), secs
    except watchdog.StallError:
        mark_announced(Path(ann), "stalled; stopped by the main_gen watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:  # Ctrl-C, SIGHUP/SIGTERM: run_watched stopped the step
        mark_announced(Path(ann), f"stopped: {type(exc).__name__} in the main_gen driver")
        raise
    finally:
        Path(out).unlink(missing_ok=True)
        Path(ann).unlink(missing_ok=True)


def run_lanes(
    work: Mapping[str, Sequence[Any]],
    one: Callable[[str, Any], dict[str, Any]],
    sink: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Each card's items in order, the cards in parallel; one item's failure doesn't stop its lane
    (it is recorded); a stall or interrupt stops everything. Every finished item is appended to
    ``sink`` at once, so a stop keeps them for the report and the push (review M-2)."""
    sink = [] if sink is None else sink
    errors: list[BaseException] = []
    lock = threading.Lock()

    def lane(gpu: str) -> None:
        for item in work[gpu]:
            if errors or ABORT.is_set():
                return
            try:
                r = one(gpu, item)
            except BaseException as e:  # re-raised in the main thread
                errors.append(e)
                return
            with lock:
                sink.append(r)

    threads = [threading.Thread(target=lane, args=(g,), daemon=True) for g in work]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=1.0)
                if errors:
                    ABORT.set()  # a stall in one lane stops the other lane's step too
    except BaseException:  # Ctrl-C / SIGHUP / SIGTERM in the main thread
        ABORT.set()
        old = _ignore_stop_signals()  # a second signal must not cut the abort short (M-3)
        try:
            for t in threads:  # each lane's step is stopped at its next poll; folders marked
                t.join(timeout=watchdog.POLL_S + watchdog.KILL_WAIT_S + 30)
        finally:
            _restore_signals(old)
        raise
    if errors:
        ABORT.set()  # also when the other lanes had ended before the error was seen
        raise errors[0]
    return sink


# ----- the job -----


def gen_env(gpu: str) -> dict[str, str]:
    return {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONDONTWRITEBYTECODE": "1"}


def generate_all(
    passes: Sequence[Pass],
    root: Path,
    gpus: Sequence[str],
    logs: Path,
    sink: list[dict[str, Any]] | None = None,
    *,
    pinned_seeds: Mapping[int, str] | None = None,
    pinned_d055: str | None = None,
) -> list[dict]:
    def one(gpu: str, p: Pass) -> dict[str, Any]:
        say(f"gen {p.label} on cuda:{gpu}")
        folder, secs = run_step(
            gen_cmd(p, root), env=gen_env(gpu), log_file=logs / f"gen-cuda{gpu}.log", label=p.label
        )
        rec: dict[str, Any] = {**asdict(p), "gpu": gpu, "seconds": round(secs)}
        if folder is None:
            rec["gen_run"], rec["result"] = None, "failed (see the lane log)"
            say(f"gen FAILED: {p.label}")
            return rec
        rec["gen_run"] = folder.name
        summ = json.loads((folder / "gen_summary.json").read_text("utf-8"))
        rec.update({k: summ.get(k) for k in ("n", "cap_hits", "empty")})
        rec["result"] = "done"
        say(f"gen done: {p.label}: {folder.name}, n {rec['n']}, cap {rec['cap_hits']}")
        return rec

    return run_lanes(
        lanes(passes, gpus, pinned_seeds=pinned_seeds, pinned_d055=pinned_d055), one, sink
    )


def _check_wave_ic2(runs_dir: Path, run_ids: Sequence[str]) -> None:
    """Verify same-lineage pair caches written in the same parallel wave agree on every shared key.

    Closes the sub-millisecond ``check_ic2``-before-``write_new`` window across concurrent cards
    on every wave (including the final wave, which otherwise has no Wave k+1 reader).
    """
    if len(run_ids) <= 1:
        return
    seen: dict[tuple[str, str], dict[str, str]] = {}
    for rid in run_ids:
        path = runs_dir / rid / "pair_cache.jsonl"
        if not path.is_file():
            continue
        header: dict[str, Any] | None = None
        lineage_map: dict[str, str] | None = None
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if header is None:
                    header = obj["header"]
                    lineage = (str(header.get("fingerprint")), str(header.get("key_rule")))
                    lineage_map = seen.setdefault(lineage, {})
                    continue
                key = obj["key"]
                val = json.dumps(obj["value"], sort_keys=True, ensure_ascii=False, allow_nan=False)
                prev = lineage_map.get(key)
                if prev is not None and prev != val:
                    raise MainGenError(
                        f"I-C2: parallel wave conflict on key {key[:12]}... at {rid}"
                    )
                lineage_map[key] = val


def score_all(
    gen_ids: Sequence[str],
    root: Path,
    gpus: Sequence[str],
    logs: Path,
    work_dir: Path,
    sink: list[dict[str, Any]] | None = None,
    cache_from: Sequence[str] = (),
    *,
    parallel_cards: bool = False,
) -> list[dict]:
    """Score each generation run, reading earlier waves' pair caches (M5 spec §3.5).

    With ``parallel_cards`` false, jobs run one after another on ``gpus[0]``. With
    ``parallel_cards`` true, waves of up to ``len(gpus)`` jobs run concurrently reading the same
    frozen ``--cache-from`` snapshot of all prior completed waves, verified at each wave barrier.
    """
    from vlsft.p2 import prepare_scorers, score_env

    if not gpus:
        raise ValueError("gpus must be non-empty")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"duplicate gpus: {list(gpus)!r}")
    sink = [] if sink is None else sink
    if not gen_ids:
        return sink
    scorers = prepare_scorers(root, logs / "scorers_copy.log", work_dir)
    done: list[str] = list(cache_from)
    step = len(gpus) if parallel_cards else 1

    for start in range(0, len(gen_ids), step):
        wave = list(gen_ids[start : start + step])
        wave_cache = list(done)
        wave_done: dict[str, str] = {}
        lock = threading.Lock()
        per_gpu = {gpus[i]: [gid] for i, gid in enumerate(wave)}

        def one(
            gpu: str,
            gid: str,
            *,
            _cache: list[str] = wave_cache,
            _done: dict[str, str] = wave_done,
            _lock: threading.Lock = lock,
        ) -> dict[str, Any]:
            folder, secs = run_step(
                score_cmd(gid, _cache, Path("PLACEHOLDER"), gpu),
                env=score_env(root, gpu, scorers),
                log_file=logs / f"score-cuda{gpu}.log",
                label=f"score {gid}",
            )
            rec = {"gen_run": gid, "gpu": gpu, "seconds": round(secs), "cache_from": len(_cache)}
            if folder is None:
                rec["score_run"], rec["result"] = None, "failed (see the lane log)"
                say(f"score FAILED: {gid}")
                return rec
            with _lock:
                _done[gid] = folder.name
            rec["score_run"], rec["result"] = folder.name, "done"
            say(f"scored {gid}: {folder.name} ({secs:.0f} s)")
            return rec

        start_idx = len(sink)
        try:
            run_lanes(per_gpu, one, sink)
        finally:
            if parallel_cards and len(sink) > start_idx + 1:
                order = {gid: i for i, gid in enumerate(wave)}
                sink[start_idx:] = sorted(
                    sink[start_idx:], key=lambda r: order.get(r["gen_run"], len(order))
                )
        ordered = [wave_done[gid] for gid in wave if gid in wave_done]
        if parallel_cards:
            _check_wave_ic2(root / "runs", ordered)
        done.extend(ordered)
        if parallel_cards and len(wave_done) < len(wave):
            say("parallel scoring wave had failed job(s); stopping remaining waves")
            break

    return sink


def d023_ids(gens: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ten A1 V primary passes' score runs (real and no image, no rerun) for D-231's read."""
    by_gen = {s["gen_run"]: s.get("score_run") for s in scores}
    ids = [
        by_gen.get(g["gen_run"])
        for g in gens
        if g["arm"] == "A1" and g["slice"] == "V" and g["view"] == "pick" and not g["repeat"]
    ]
    if not ids or any(i is None for i in ids):
        raise MainGenError(
            "D-231 read skipped: not every A1 V primary pass was generated and scored"
        )
    return ids


def cap_read(gens: Sequence[Mapping[str, Any]], cap_rate: float) -> list[dict[str, Any]]:
    """D-093: more than ``cap_rate`` of a pass's outputs at the cap -> inspect each hit first.
    Gated (``inspect``) only in each arm's own trained condition and on V (D-113: "the other
    condition's values are reported, not gated"); an image-withheld pass's cap hits are counted
    as malformed (D-240) and reported (``above_rate``), never a reason to hold or raise the cap;
    a test pass never triggers a raise (plan §17 F6). D-055 is excluded per §14b."""
    out = []
    for g in gens:
        if g.get("is_d055"):
            continue
        if g.get("n"):
            above = g["cap_hits"] / g["n"] > cap_rate
            gated = g["slice"] == "V" and g["condition"] == OWN_CONDITION[g["arm"]]
            out.append(
                {
                    "gen_run": g["gen_run"],
                    "arm": g["arm"],
                    "condition": g["condition"],
                    "cap_hits": g["cap_hits"],
                    "n": g["n"],
                    "empty": g["empty"],
                    "above_rate": above,
                    "gated": gated,
                    "inspect": above and gated,
                }
            )
    return out


def made_by(rec: Mapping[str, Any]) -> list[str]:
    """Generation, score, D-231, probe and carried --score-from analysis folders of this job's
    record (one stopped by a signal pushed nothing, re-check M-2 / re-check 2 m-2). ``unpushed``
    drops the ones already in the results clone; training and F5 runs are never listed."""
    out = [g["gen_run"] for g in rec.get("gens", []) if g.get("gen_run")]
    out += [x["score_run"] for x in rec.get("scores", []) if x.get("score_run")]
    if rec.get("d023_run"):
        out.append(rec["d023_run"])
    if rec.get("probe_run"):
        out.append(rec["probe_run"])
    if rec.get("score_from"):
        out.append(rec["score_from"])
    if rec.get("fill_from"):
        out.append(rec["fill_from"])
    return list(dict.fromkeys(out))


def unpushed(root: Path, ids: Sequence[str]) -> list[str]:
    """IDs not yet in the results clone (``push_results.sh`` refuses an ID already pushed)."""
    res = root / "results"
    return [
        i for i in ids if not (res / "runs" / i).is_dir() and not (res / "analysis" / i).is_dir()
    ]


def sources_of(rec: Mapping[str, Any]) -> list[str]:
    """Every run and analysis this job read or made (SOURCES, R4)."""
    out = [x for m in rec.get("models", []) for x in (m["train_run"], m["nll_run"])]
    d055 = rec.get("d055_model")
    if isinstance(d055, Mapping):
        out += [x for x in (d055.get("train_run"), d055.get("nll_run")) if x]
    out += [
        x
        for x in (
            rec.get("v_from"),
            rec.get("donor_map"),
            rec.get("score_from"),
            rec.get("fill_from"),
            rec.get("d023_run"),
            rec.get("probe_run"),
        )
        if x
    ]
    out += [g["gen_run"] for g in rec.get("gens", []) if g.get("gen_run")]
    out += [x["score_run"] for x in rec.get("scores", []) if x.get("score_run")]
    return list(dict.fromkeys(out))


def load_earlier(
    root: Path, prev_id: str, stage: str, this_id: str, *, flag: str = "--score-from"
) -> dict[str, Any]:
    """An earlier job of the same stage whose passes this job fills or scores. Refused if another
    job already owns its continuation (one owner per pass; chain from the latest job instead)."""
    prev = json.loads((root / "analysis" / prev_id / "main_gen_result.json").read_text("utf-8"))
    if prev.get("stage") != stage:
        raise MainGenError(f"{flag} {prev_id}: stage {prev.get('stage')}, not {stage}")
    if (
        "scores" in prev
        and not prev.get("no_score")
        and runs.read_status(root / "analysis" / prev_id) == runs.DONE
    ):
        raise MainGenError(f"{flag} {prev_id}: that job finished its scoring; nothing left")
    for other in sorted((root / "analysis").glob("main-mgen*/main_gen_result.json")):
        if other.parent.name in (this_id, prev_id):
            continue
        try:
            o = json.loads(other.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        made_new_scores = len(o.get("scores", [])) > len(o.get("carried_scores", []))
        if o.get("score_from") == prev_id and made_new_scores:  # it scored some of them
            raise MainGenError(
                f"{flag} {prev_id}: {other.parent.name} already scores from it; "
                f"use {flag} {other.parent.name}"
            )
        made_new_gens = len(o.get("gens", [])) > len(o.get("carried_gens", []))
        if o.get("fill_from") == prev_id and (made_new_scores or made_new_gens):
            raise MainGenError(
                f"{flag} {prev_id}: {other.parent.name} already fills from it; "
                f"chain from {other.parent.name}"
            )
    return prev


def report(rec: Mapping[str, Any]) -> str:
    lines = [f"# Main-run generation and scoring, stage {rec['stage']}", ""]
    if rec.get("f6_tag"):
        lines.append(f"- F6 tag of the analysis plan: `{rec['f6_tag']}`")
    if rec.get("donor_map"):
        lines.append(f"- donor maps: `{rec['donor_map']}`")
    lines.append(f"- code: `{rec.get('code', '?')}`")
    if rec.get("carried_code"):
        note = " (WARNING — --allow-code-change)" if rec.get("code_change_allowed") else ""
        lines.append(f"- carried code: `{rec['carried_code']}`{note}")
    if rec.get("models"):
        lines += [
            "",
            "## Models (D-031 pick; D-238 final)",
            "| arm | seed | training run | pick | best epoch | final |",
            "|---|---|---|---|---|---|",
        ]
        for m in rec["models"]:
            lines.append(
                f"| {m['arm']} | {m['seed']} | `{m['train_run']}` | {m['checkpoint']} | "
                f"{m['best_epoch']:g} | {m['final_checkpoint']} |"
            )
    if rec.get("stage") == "T":
        d055 = rec.get("d055_model")
        if d055:
            lines.append(
                f"- D-055 sensitivity: A1 s{d055['seed']} `{d055['train_run']}` "
                f"{d055['checkpoint']} (best epoch {d055['best_epoch']:g}, "
                f"merger_lr {d055.get('merger_lr')})"
            )
        elif rec.get("d055_waived"):
            lines.append("- D-055 sensitivity: WARNING — waived via --no-d055")
        else:
            lines.append("- D-055 sensitivity: none found")
    if rec.get("gens"):
        lines += [
            "",
            "## Generation passes",
            "| pass | run | n | cap hits | empty | result |",
            "|---|---|---|---|---|---|",
        ]
        for g in rec["gens"]:
            r = f" r{g['repeat']}" if g["repeat"] else ""
            tag = " D-055" if g.get("is_d055") else ""
            lines.append(
                f"| {g['arm']} s{g['seed']} {g['slice']} {g['condition']}{r} {g['view']}{tag} | "
                f"`{g['gen_run']}` | {g.get('n')} | {g.get('cap_hits')} | {g.get('empty')} | "
                f"{g['result']} |"
            )
    if rec.get("cap_read"):
        hits = [c for c in rec["cap_read"] if c["inspect"]]
        other = [c for c in rec["cap_read"] if c["above_rate"] and not c["inspect"]]
        unread_note = (
            f" (INCOMPLETE: {len(rec['cap_unread'])} gated pass(es) missing)"
            if rec.get("cap_unread")
            else ""
        )
        lines += [
            "",
            f"**D-093 cap-hit read (> {rec['cap_rate']:g} of a V pass in its arm's trained "
            "condition at max_new_tokens -> inspect each hit before any score):** "
            + (
                ", ".join(f"`{c['gen_run']}` {c['cap_hits']}/{c['n']}" for c in hits)
                or "no gated pass above"
            )
            + unread_note,
            "",
            "Above the rate, reported only (image-withheld or test passes; counted malformed, "
            "D-240; never a reason to change the cap): "
            + (", ".join(f"`{c['gen_run']}` {c['cap_hits']}/{c['n']}" for c in other) or "none"),
        ]
    if rec.get("scores"):
        lines += ["", "## Score runs", "| gen run | score run | result |", "|---|---|---|"]
        for s in rec["scores"]:
            lines.append(f"| `{s['gen_run']}` | `{s['score_run']}` | {s['result']} |")
    for k, title in (("score_note", "Scoring"), ("d023", "D-231 read"), ("probe", "D-255 probe")):
        if k in rec:
            lines += ["", f"**{title}:** {rec[k]}"]
    if rec.get("stage") == "T":
        lines += [
            "",
            "**Not run here (code not on main yet; separate jobs):** " + "; ".join(NOT_BUILT_T),
        ]
    if rec.get("stopped_folders"):
        lines += ["", f"Run folders marked failed: {', '.join(rec['stopped_folders'])}"]
    if rec.get("error"):
        lines += [
            "",
            f"**STOPPED:** {rec['error']}",
            "Finished passes are kept and pushed; a finished job is never re-run (rule 27). "
            "Unscored passes of a --no-score job: `python -m vlsft.main_gen --stage <S> "
            "--gpus 0 1 --score-from <its analysis ID>`.",
        ]
    return "\n".join(lines) + "\n"


def _check_earlier_stage_t(
    prev: Mapping[str, Any], a: argparse.Namespace, donor_id: str | None, flag: str, prev_id: str
) -> None:
    if a.f6_tag and "f6_tag" in prev and a.f6_tag != prev.get("f6_tag"):
        raise MainGenError(f"{flag} {prev_id}: --f6-tag {a.f6_tag} != earlier {prev.get('f6_tag')}")
    if a.v_from and "v_from" in prev and a.v_from != prev.get("v_from"):
        raise MainGenError(f"{flag} {prev_id}: --v-from {a.v_from} != earlier {prev.get('v_from')}")
    if donor_id is not None and "donor_map" in prev and donor_id != prev.get("donor_map"):
        raise MainGenError(
            f"{flag} {prev_id}: --donor-map {donor_id} != earlier {prev.get('donor_map')}"
        )


def _preflight_probe_checkpoints(cfg: Any, root: Path, v_rec: Mapping[str, Any]) -> None:
    from vlsft import probe

    try:
        probe.validate_checkpoints(cfg, root, v_rec.get("models", []))
    except probe.ProbeError as e:
        raise MainGenError(f"D-255 probe pre-flight failed: {e}") from e


def _seed_v_caches(root: Path, v_rec: Mapping[str, Any] | None) -> list[str]:
    """Done stage-V score runs whose ``pair_cache.jsonl`` is on disk (BUG-FIR-18).

    ``score.py`` checks I-C2 across every ``pair_cache.jsonl`` in ``runs/`` with the same
    fingerprint. Seeding stage-T scoring with stage-V's finished pair caches ensures shared
    ``(ref, hyp)`` pairs reuse the exact stage-V cached score (D-104 / D-172 R5) rather than
    re-scoring in a different batch and tripping float32 ULP ``I-C2`` conflicts.
    """
    if not v_rec:
        return []
    out: list[str] = []
    for x in v_rec.get("scores", []):
        sid = x.get("score_run")
        if x.get("result") == "done" and sid:
            sdir = root / "runs" / str(sid)
            if (sdir / "pair_cache.jsonl").is_file() and runs.read_status(sdir) == runs.DONE:
                out.append(str(sid))
    return list(dict.fromkeys(out))


def _run_probe(
    rec: dict[str, Any],
    gpu: str,
    logs: Path,
    failed: list[dict[str, Any]],
    root: Path | None = None,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "vlsft.probe",
        "--v-from",
        str(rec["v_from"]),
        "--f6-tag",
        str(rec["f6_tag"]),
    ]
    if root is not None:
        cmd += ["--server-root", str(root)]
    probe_dir, _ = run_step(
        cmd,
        env=gen_env(gpu),
        log_file=logs / "probe.log",
        label="D-255 probe",
    )
    rec["probe_run"] = probe_dir.name if probe_dir else None
    rec["probe"] = f"`{probe_dir.name}`" if probe_dir else "FAILED (see probe.log)"
    if not probe_dir:
        failed.append({"step": "probe"})


def main_gen_job(cfgs: Mapping[str, Any], root: Path, a: argparse.Namespace) -> int:
    cfg = cfgs["A1"]
    code_pin = runs.pin_code(REPO)  # every job of this chain runs the same commit
    STOPPED.clear()
    ABORT.clear()
    aid = runs.build_analysis_id(phase="main", what=f"mgen{a.stage.lower()}")
    rec: dict[str, Any] = {"stage": a.stage, "gpus": list(a.gpus), "code": code_pin}
    if a.f6_tag:
        rec["f6_tag"] = a.f6_tag
    folder = runs.create_job_folder(root / "analysis", aid)
    handler: logging.Handler | None = None
    code = 1
    try:
        handler = manifest.setup_job_logging(folder)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={},
            determinism="driver only",
        )
        logs = folder  # lane logs sit in the folder (log names end .log; never pushed)
        v_rec = (
            check_v_stage(root, a.v_from, cap_inspected=a.cap_inspected) if a.v_from else None
        )  # stage T: the V stage must be finished first (rule 15 check M-4)
        if v_rec is not None:
            rec["v_from"] = a.v_from
        no_probe = bool(getattr(a, "no_probe", False))
        no_d055 = bool(getattr(a, "no_d055", False))
        allow_code_change = bool(getattr(a, "allow_code_change", False))
        fill_from = getattr(a, "fill_from", None)
        donor_id = _donor_map_id(getattr(a, "donor_map", None)) if a.stage == "T" else None
        if donor_id is not None and not a.score_from and not fill_from:
            from vlsft.donor_maps import FILES as DONOR_FILES

            dm_dir = root / "runs" / donor_id
            if not dm_dir.is_dir() or runs.read_status(dm_dir) != runs.DONE:
                raise MainGenError(f"--donor-map {donor_id}: not a finished donor_maps run")
            missing_maps = [fn for fn in DONOR_FILES.values() if not (dm_dir / fn).is_file()]
            if missing_maps:
                raise MainGenError(f"--donor-map {donor_id}: missing {missing_maps}")
        earlier_scores: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        if a.score_from or fill_from:
            prev_id = str(a.score_from or fill_from)
            flag = "--score-from" if a.score_from else "--fill-from"
            with heartbeat("load earlier job (NFS reads)"):
                prev = load_earlier(root, prev_id, a.stage, aid, flag=flag)
            if a.stage == "T":
                _check_earlier_stage_t(prev, a, donor_id, flag, prev_id)
            prev_code = prev.get("code")
            if prev_code and prev_code != code_pin:
                if fill_from and not allow_code_change:
                    raise MainGenError(
                        f"--fill-from {prev_id}: current code {code_pin} != earlier job code "
                        f"{prev_code}; refusing mixed-commit generation passes (pass "
                        "--allow-code-change to proceed explicitly)"
                    )
                rec["carried_code"] = prev_code
                if fill_from:
                    rec["code_change_allowed"] = True
            rec["score_from" if a.score_from else "fill_from"] = prev_id
            rec["models"] = prev.get("models", [])
            if a.stage == "T" and v_rec is not None:
                if _models_signature(rec["models"]) != _models_signature(v_rec.get("models", [])):
                    raise MainGenError(
                        f"{flag} {prev_id}: carried models differ from --v-from {a.v_from}; "
                        "refusing mixed V/T checkpoints"
                    )
            for k in (
                "f6_tag",
                "v_from",
                "donor_map",
                "d055_model",
                "d055_waived",
                "probe_run",
            ):
                if k in prev:
                    rec[k] = prev[k]
            if a.stage == "T" and no_d055 and not rec.get("d055_model"):
                rec["d055_waived"] = True
            if a.stage == "T" and not rec.get("d055_model") and not rec.get("d055_waived"):
                raise MainGenError(
                    f"{flag} {prev_id}: earlier stage-T job has no D-055 model and no "
                    "d055_waived record; pass --no-d055 to explicitly waive D-055"
                )
            no_probe = bool(no_probe or prev.get("no_probe", False))
            if a.stage == "T":
                rec["no_probe"] = no_probe
            if rec.get("probe_run"):
                rec["probe"] = f"`{rec['probe_run']}`"
            elif a.stage == "T" and no_probe:
                rec["probe"] = "skipped (--no-probe)"
            earlier_scores = [x for x in prev.get("scores", []) if x.get("result") == "done"]
            rec["carried_scores"] = [x["score_run"] for x in earlier_scores]
            if earlier_scores:
                rec["scores"] = list(earlier_scores)
            donor_id = rec.get("donor_map")
            d055 = rec.get("d055_model")
            if a.score_from:
                rec["gens"] = prev.get("gens", [])
            else:
                done_gens = [
                    g
                    for g in prev.get("gens", [])
                    if g.get("result") == "done" and g.get("gen_run")
                ]
                rec["gens"] = list(done_gens)
                rec["carried_gens"] = [g["gen_run"] for g in done_gens]
                planned_fill = plan_passes(
                    rec["models"], a.stage, donor_map=donor_id, d055_model=d055
                )
                done_keys = {_pass_key(g) for g in done_gens}
                todo_passes = [p for p in planned_fill if _pass_key(p) not in done_keys]
                pinned_seeds, pinned_d055 = _pinned_cards(done_gens)
                if todo_passes:
                    # Validate card-affinity pins against --gpus before probe pre-flight / launch.
                    lanes(
                        todo_passes,
                        a.gpus,
                        pinned_seeds=pinned_seeds,
                        pinned_d055=pinned_d055,
                    )
                if (
                    a.stage == "T"
                    and v_rec is not None
                    and not no_probe
                    and not rec.get("probe_run")
                ):
                    _preflight_probe_checkpoints(cfgs["A1"], root, v_rec)
                if todo_passes:
                    say(
                        f"--fill-from {prev_id}: {len(todo_passes)} missing pass(es) "
                        f"on {list(a.gpus)}"
                    )
                    if pinned_seeds or pinned_d055 is not None:
                        generate_all(
                            todo_passes,
                            root,
                            a.gpus,
                            logs,
                            rec["gens"],
                            pinned_seeds=pinned_seeds,
                            pinned_d055=pinned_d055,
                        )
                    else:
                        generate_all(todo_passes, root, a.gpus, logs, rec["gens"])
                if (
                    a.stage == "T"
                    and rec.get("v_from")
                    and rec.get("f6_tag")
                    and not no_probe
                    and not rec.get("probe_run")
                ):
                    _run_probe(rec, a.gpus[0], logs, failed, root=root)
        else:
            if a.stage == "T":
                rec["no_probe"] = no_probe
                if no_probe:
                    rec["probe"] = "skipped (--no-probe)"
                if donor_id is not None:
                    rec["donor_map"] = donor_id
                if v_rec is not None and not no_probe:
                    _preflight_probe_checkpoints(cfgs["A1"], root, v_rec)
            with heartbeat("model pick (NFS reads)"):
                rec["models"] = pick_models(cfgs, root)
                if a.stage == "T" and v_rec is not None:
                    if _models_signature(rec["models"]) != _models_signature(
                        v_rec.get("models", [])
                    ):
                        raise MainGenError(
                            f"stage T picked models differ from --v-from {a.v_from}; "
                            "refusing mixed V/T checkpoints"
                        )
                if a.stage == "T":
                    if no_d055:
                        d055 = None
                        rec["d055_waived"] = True
                    else:
                        d055 = pick_d055_model(cfgs, root)
                    rec["d055_model"] = d055
                else:
                    d055 = None
            passes = plan_passes(rec["models"], a.stage, donor_map=donor_id, d055_model=d055)
            say(f"{len(passes)} passes on cards {list(a.gpus)}")
            rec["gens"] = []  # filled as passes finish, so a stop keeps them (review M-2)
            generate_all(passes, root, a.gpus, logs, rec["gens"])
            if a.stage == "T" and rec.get("v_from") and rec.get("f6_tag") and not no_probe:
                _run_probe(rec, a.gpus[0], logs, failed, root=root)
        planned = plan_passes(rec["models"], a.stage, donor_map=donor_id, d055_model=d055)
        if not rec["models"] or not planned:
            raise MainGenError(
                f"stage {a.stage}: no models or planned passes in record (nothing to score)"
            )
        # D-093's read, recomputed from the passes on every run (re-check C-1): never copied
        rec["cap_rate"] = float(cfg.get("p9_gates.cap_hit_rate"))
        rec["cap_read"] = cap_read(rec["gens"], rec["cap_rate"])
        unread = gated_unread(rec["models"], rec["gens"]) if a.stage == "V" else []
        rec["cap_unread"] = unread
        missing = missing_passes(
            rec["models"],
            rec["gens"],
            a.stage,
            donor_map=donor_id,
            d055_model=d055,
        )
        rec["missing_gens"] = missing
        failed += [g for g in rec["gens"] if g["result"] != "done"]
        # Stage V scores A1's passes only (D-231's read, D-073's rerun); Bt's V pass is made for
        # D-093's cap read in every arm before test (rule 15 check M-4); no decision reads Bt
        # V scores.
        already = {x["gen_run"] for x in earlier_scores}
        to_score = [
            g["gen_run"]
            for g in rec["gens"]
            if g["gen_run"] and (a.stage == "T" or g["arm"] == "A1") and g["gen_run"] not in already
        ]
        held = [c for c in rec.get("cap_read", []) if c["inspect"]]
        if held:
            rec["cap_inspected"] = bool(a.cap_inspected)
        if a.no_score:
            rec["no_score"] = True
            rec["score_note"] = f"not run (--no-score); score these passes with --score-from {aid}"
        elif unread:  # D-093 can't be read on a gated pass that doesn't exist (re-check C-1)
            rec["score_note"] = (
                f"HELD: D-093's cap read lacks {len(unread)} gated V pass(es): "
                + "; ".join(unread)
                + ". Re-generate them (a new stage-V job) before any V score."
            )
            raise MainGenError(
                "D-093 cap read incomplete (a gated V pass is missing): scoring held"
            )
        elif held and not a.cap_inspected:  # D-093 before any V score (plan P-4)
            rec["score_note"] = (
                f"HELD by D-093: {len(held)} pass(es) above {rec['cap_rate']:g} at the cap. "
                "Inspect each hit before any score; then score with "
                f"--score-from {aid} --cap-inspected (or change the cap and re-generate)"
            )
            raise MainGenError("D-093 cap-hit read above the rate: scoring held")
        elif (a.score_from or fill_from) and missing:  # re-check 2 M-1: must cover plan_passes
            src_flag = (
                f"--score-from {a.score_from}" if a.score_from else f"--fill-from {fill_from}"
            )
            shown = "; ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            rec["score_note"] = (
                f"HELD: {src_flag} lacks {len(missing)} of {len(planned)} "
                f"planned stage-{a.stage} pass(es): {shown}. Fill missing passes before scoring."
            )
            raise MainGenError(
                f"{src_flag}: {len(missing)} of {len(planned)} planned "
                f"stage-{a.stage} pass(es) missing; scoring held"
            )
        else:
            if (
                a.score_from
                and a.stage == "T"
                and not no_probe
                and not rec.get("probe_run")
                and rec.get("v_from")
                and rec.get("f6_tag")
            ):
                _run_probe(rec, a.gpus[0], logs, failed, root=root)
            work = folder / "work"
            work.mkdir()
            rec["scores"] = list(earlier_scores)  # carried over; new ones appended as they end
            score_kw = {"parallel_cards": True} if cfg.get("scoring.parallel_cards") else {}
            seed_caches = _seed_v_caches(root, v_rec) if a.stage == "T" else []
            init_cache = list(
                dict.fromkeys([*seed_caches, *[x["score_run"] for x in earlier_scores]])
            )
            score_all(
                to_score,
                root,
                a.gpus,
                logs,
                work,
                rec["scores"],
                cache_from=init_cache,
                **score_kw,
            )
            failed += [x for x in rec["scores"] if x["result"] != "done"]
            if a.stage == "V" and rec["gens"]:
                try:
                    ids = d023_ids(rec["gens"], rec["scores"])
                    d023_cmd = [
                        sys.executable,
                        "-m",
                        "vlsft.d023_read",
                        "--mode",
                        "final",
                        "--server-root",
                        str(root),
                        "--score",
                        *ids,
                    ]
                    d023, _ = run_step(
                        d023_cmd,
                        env=gen_env(a.gpus[0]),
                        log_file=logs / "d023.log",
                        label="D-231 read",
                    )
                    rec["d023_run"] = d023.name if d023 else None
                    rec["d023"] = f"`{d023.name}`" if d023 else "FAILED (see d023.log)"
                    if not d023:
                        failed.append({"step": "d023"})
                except MainGenError as e:
                    rec["d023"] = str(e)
                    failed.append({"step": "d023"})
        if failed or missing:
            raise MainGenError(
                f"{len(failed)} step(s) failed, {len(missing)} planned pass(es) missing; "
                "the report lists them"
            )
        code = 0
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"main_gen STOPPED: {rec['error']}")
    except BaseException as e:  # Ctrl-C, SIGHUP/SIGTERM (as SystemExit): record, then re-raise
        rec["error"] = f"{type(e).__name__}: {e}"
        log.error("main_gen STOPPED: %s", rec["error"])
        raise
    finally:
        old = _ignore_stop_signals()  # a second signal must not cut the cleanup short
        try:
            if STOPPED:
                rec["stopped_folders"] = list(STOPPED)
            rec["made"] = made_by(rec)
            src = sources_of(rec)
            if src:
                runs.write_sources(folder, src)
            (folder / "main_gen_summary.txt").write_text(report(rec), encoding="utf-8")
            (folder / "main_gen_result.json").write_text(
                json.dumps(rec, indent=2, default=str) + "\n", "utf-8"
            )
        except BaseException as e2:  # a failed report write is never `done`
            code = 1
            rec["error"] = f"{rec.get('error') or 'finished'}; then the report write failed: {e2}"
            raise
        finally:
            runs.set_status(
                folder,
                runs.DONE
                if code == 0
                else f"failed: {rec.get('error') or 'unknown'}".splitlines()[0][:300],
            )
            manifest.finalize_manifest(folder, cfg)
            if handler is not None:
                logging.getLogger().removeHandler(handler)
                handler.close()
            _restore_signals(old)
    if not a.no_push:  # never training or F5 runs (main-run's); already-pushed ones skipped
        if os.environ.get("SLURM_JOB_ID"):
            say("SLURM_JOB_ID set (air-gapped compute node): skipping git push; run login push")
        else:
            push_all(root, unpushed(root, [*rec.get("made", []), aid]))
    print(report(rec), flush=True)
    print(f"main_gen {'done' if code == 0 else 'STOPPED'}: analysis/{aid}", flush=True)
    return code


def push_all(root: Path, ids: Sequence[str]) -> None:
    """Push each folder watched; warns only (STATUS and the report are already final)."""
    push = REPO / "scripts" / "push_results.sh"
    push_log = root / "scratch" / f"main-gen-push-{time.strftime('%Y%m%d-%H%M%S')}.log"
    push_log.parent.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        try:
            prc, _ = watchdog.run_watched(
                ["bash", str(push), rid],
                env={**os.environ, "DLPROJECT_ROOT": str(root)},
                log_file=push_log,
                cwd=REPO,
                label=f"push {rid}",
                say=say,
                kill_s=float("inf"),
            )
        except Exception as e:  # one failed push never skips the rest
            say(f"push of {rid}: {type(e).__name__}: {e}")
            prc = -1
        if prc:
            say(f"push of {rid} failed: push it alone with bash scripts/push_results.sh {rid}")


def _exit_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.main_gen", description=__doc__.splitlines()[0]
    )
    p.add_argument("--stage", choices=sorted(STAGE_PASSES), required=True)
    p.add_argument("--gpus", nargs="+", default=["0", "1"], help="cards; seeds alternate over them")
    p.add_argument("--f6-tag", default=None, help="stage T only: the analysis plan's F6 tag hash")
    p.add_argument("--no-score", action="store_true", help="generate only (before P2 has passed)")
    p.add_argument("--score-from", default=None, help="score an earlier --no-score job's passes")
    p.add_argument(
        "--fill-from",
        default=None,
        help="fill missing generation passes of an earlier job without re-running finished ones",
    )
    p.add_argument("--v-from", default=None, help="stage T: the finished stage-V job's ID")
    p.add_argument(
        "--donor-map",
        default=None,
        help="stage T: finished vlsft.donor_maps run ID or folder (runs/<ID>)",
    )
    p.add_argument(
        "--no-probe",
        action="store_true",
        help="stage T: skip the D-255 §7.11 linear probe feature extraction + eval step",
    )
    p.add_argument(
        "--no-d055",
        action="store_true",
        help="stage T: explicitly waive D-055's pre-registered sensitivity passes",
    )
    p.add_argument(
        "--allow-code-change",
        action="store_true",
        help="--fill-from: explicitly allow filling missing passes at a different git commit",
    )
    p.add_argument(
        "--cap-inspected",
        action="store_true",
        help="D-093: every cap hit of the V passes was inspected (scoring/stage T may go on)",
    )
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    if a.stage == "T" and not (a.f6_tag and F6_RE.match(a.f6_tag)):
        raise SystemExit(
            "stage T writes main-run test outputs: it needs --f6-tag <40-hex hash of the user's F6 "
            "tag> (analysis plan §17: 'F6, final tag, before any main-run test output')"
        )
    if a.stage != "T" and (a.f6_tag or a.v_from or a.donor_map or a.no_probe or a.no_d055):
        raise SystemExit(
            "--f6-tag, --v-from, --donor-map, --no-probe, and --no-d055 are for stage T only"
        )
    if a.stage == "T" and not a.v_from:
        raise SystemExit("stage T needs --v-from <the finished stage-V job's analysis ID>")
    if a.stage == "T" and not a.score_from and not a.fill_from and not a.donor_map:
        raise SystemExit("stage T needs --donor-map <the finished vlsft.donor_maps run ID>")
    if a.no_score and a.score_from:
        raise SystemExit("--no-score and --score-from exclude each other")
    if a.fill_from and a.score_from:
        raise SystemExit("--fill-from and --score-from exclude each other")
    if a.allow_code_change and not a.fill_from:
        raise SystemExit("--allow-code-change is for --fill-from only")
    if len(set(a.gpus)) != len(a.gpus):
        raise SystemExit(f"--gpus repeats a card: {a.gpus}")
    import signal

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)
    from vlsft import paths
    from vlsft.train import load_cfg

    cfgs = {arm: load_cfg(arm, "main", False) for arm in ARMS}
    if not a.no_score:
        check_score_keys(cfgs["A1"])
    if not a.score_from:
        check_gen_ready(cfgs["A1"], a.stage, donor_map=a.donor_map, no_probe=a.no_probe)
    root = paths.resolve_server_root(cfgs["A1"], a.server_root)
    os.environ[paths.SERVER_ROOT_ENV] = str(root)
    return main_gen_job(cfgs, root, a)


if __name__ == "__main__":
    sys.exit(main())
