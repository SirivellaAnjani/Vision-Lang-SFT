"""Ablation A15 (D-168): Stage-T generation and offline RadEval/GREEN scoring driver.

Runs as one resumable job (CLAUDE.md rule 12) while keeping every generation and scoring pass in
its own fail-if-exists run folder (rule 27), watched for stalls (rule 36):

1. Discovers the 5 finished ``a15-train-A15-s{1000..5000}-*`` runs (for ``--lr`` and ``--sched``)
   and their paired ``a15-nll-A15-s*-V-*`` F5 validation NLL jobs.
2. Verifies all half-epoch checkpoints (``checkpoint-60``..``checkpoint-600``) exist on disk and
   selects each seed's lowest teacher-forced F5 V-loss checkpoint (D-031; ties -> earlier) via
   ``vlsft.p7.build_runs``, plus records epoch-5 (``checkpoint-600``, deduplicated if pick == e5).
3. Generates on ``T`` (``T20`` and ``T10`` separately, matching ``vlsft.main_gen``):
   - primary: ``A15`` ``image_only`` at ``pick`` (5 seeds x 2 slices = 10 passes);
   - donor sanity check (default on; disable with ``--no-donor``): ``A15`` ``opposite_label``
     donor X-ray swap at ``pick`` using the frozen D-039 donor map (5 seeds x 2 slices = 10 passes);
   - supplementary epoch-5 (default on; disable with ``--no-e5``): ``A15`` ``image_only`` at
     ``e5`` (deduplicated when ``pick == e5``).
4. Builds a deterministic normal-template floor (N1: modal normalized training Impression on R,
   1,911 cases; tie-break lexicographic) and scores it via ``score/score.py pairs --what normtmpl``
   so A15 vs normal-template comparisons use exact RadEval + RadGraph-XL + GREEN scores without
   depending on any sibling track. Raw reference text stays inside ``pairs.jsonl`` (NEVER_PUSH,
   D-143); only SHA-256 and counts enter ``a15_eval_result.json``.
5. Scores every pass sequentially on 1 GPU (``gpus[0]``, avoiding cross-card I-C2 conflicts,
   BUG-FIR-16), seeding ``--cache-from`` with all matching-fingerprint finished ``main-score-*``
   and ``a15-score-*`` caches on disk (BUG-FIR-18 / T-CACHE-7 safe).

Usage:
    python -m vlsft.a15_eval --lr 2e-4 --main-t-from main-mgent-20261211-115922 \\
        --donor-map <main-prep-A1-s7001-donormap-...> --check-only
    python -m vlsft.a15_eval --lr 2e-4 --main-t-from main-mgent-20261211-115922 \\
        --donor-map <main-prep-A1-s7001-donormap-...> --gpus 0
    python -m vlsft.a15_eval --score-from <a15-eval-...> --gpus 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import signal
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, watchdog
from vlsft.data.text import model_input_text
from vlsft.main_gen import (
    GEN_KEYS,
    SCORE_KEYS,
    gen_env,
    heartbeat,
    unpushed,
)
from vlsft.p2 import _ignore_stop_signals, _restore_signals

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("a15_eval")
PHASE = "a15"
ARM = "A15"
TEST_SLICES = ("T20", "T10")
COND_OWN = "image_only"
COND_DONOR = "opposite_label"


class A15EvalError(RuntimeError):
    """An A15 training run, checkpoint, pass, cache, or scoring input is invalid or missing."""


def say(msg: str) -> None:
    text = f"=== {time.strftime('%H:%M:%S')} {msg}"
    print(text, flush=True)
    log.info(msg)


def check_ablation_keys(cfg: Any, keys: Sequence[str], what: str) -> None:
    """Refuse before any GPU work if a required research key is not final at stage ablation."""
    bad = [
        f"{k} ({leaf.status})"
        for k in keys
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad:
        raise SystemExit(
            f"STOP: A15 {what} at stage ablation would refuse on non-final keys (D-262): "
            + ", ".join(bad)
            + ". Nothing was run."
        )


def _read_cache_fingerprint(cache_path: Path) -> str | None:
    """Read the header fingerprint from line 1 of a pair_cache.jsonl (or None if unreadable)."""
    try:
        with cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    hdr = obj.get("header")
                    if isinstance(hdr, Mapping) and isinstance(hdr.get("fingerprint"), str):
                        return hdr["fingerprint"]
                    return None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def load_main_t_context(root: Path, main_t_id: str) -> dict[str, Any]:
    """Verify a finished main-run Stage-T analysis and collect its finished score cache IDs."""
    folder = root / "analysis" / main_t_id
    path = folder / "main_gen_result.json"
    if not path.is_file():
        raise A15EvalError(f"--main-t-from {main_t_id}: missing {path}")
    if not (folder / runs.STATUS_FILE).is_file():
        raise A15EvalError(f"--main-t-from {main_t_id}: missing {runs.STATUS_FILE}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("stage") != "T" or runs.read_status(folder) != runs.DONE:
        raise A15EvalError(
            f"--main-t-from {main_t_id}: not a finished stage-T main_gen job "
            f"(stage={rec.get('stage')!r}, status={runs.read_status(folder)!r})"
        )
    caches: list[str] = []
    for s in [*rec.get("carried_scores", []), *rec.get("scores", [])]:
        sid = s.get("score_run")
        if s.get("result") == "done" and sid:
            sdir = root / "runs" / sid
            if (
                (sdir / runs.STATUS_FILE).is_file()
                and runs.read_status(sdir) == runs.DONE
                and (sdir / "pair_cache.jsonl").is_file()
            ):
                caches.append(sid)
    return {
        "main_t_id": main_t_id,
        "f6_tag": rec.get("f6_tag"),
        "cache_runs": list(dict.fromkeys(caches)),
    }


def collect_matching_caches(
    root: Path,
    *,
    seed_caches: Sequence[str] = (),
    extra_caches: Sequence[str] = (),
) -> list[str]:
    """Collect finished score runs in ``root/runs`` whose ``pair_cache.jsonl`` shares the active
    scoring fingerprint (prevents both BUG-FIR-18 I-C2 conflicts and T-CACHE-7 mismatches)."""
    runs_dir = root / "runs"
    ordered: list[str] = []
    target_fp: str | None = None

    for sid in [*seed_caches, *extra_caches]:
        sdir = runs_dir / sid
        cp = sdir / "pair_cache.jsonl"
        if not (
            (sdir / runs.STATUS_FILE).is_file()
            and runs.read_status(sdir) == runs.DONE
            and cp.is_file()
        ):
            raise A15EvalError(
                f"cache run {sid}: not found, STATUS != done, or no pair_cache.jsonl"
            )
        fp = _read_cache_fingerprint(cp)
        if fp is None:
            raise A15EvalError(f"cache run {sid}: unreadable pair_cache.jsonl header")
        if target_fp is None:
            target_fp = fp
        elif fp != target_fp:
            raise A15EvalError(
                f"cache run {sid}: fingerprint {fp[:12]} != reference {target_fp[:12]}"
            )
        if sid not in ordered:
            ordered.append(sid)

    if runs_dir.is_dir():
        for cp in sorted(runs_dir.glob("*/pair_cache.jsonl")):
            sdir = cp.parent
            sid = sdir.name
            if sid in ordered:
                continue
            if "-score-" not in sid:
                continue
            st = sdir / runs.STATUS_FILE
            if not st.is_file() or runs.read_status(sdir) != runs.DONE:
                continue
            fp = _read_cache_fingerprint(cp)
            if fp is None:
                continue
            if target_fp is None:
                target_fp = fp
            if fp == target_fp:
                ordered.append(sid)
    return ordered


def resolve_donor_map(root: Path, donor_map: str | Path | None) -> Path:
    """Resolve and validate a finished ``vlsft.donor_maps`` run folder."""
    if donor_map is None:
        runs_dir = root / "runs"
        found = [
            d
            for d in sorted(runs_dir.glob("main-prep-*-donormap-*"))
            if (d / runs.STATUS_FILE).is_file() and runs.read_status(d) == runs.DONE
        ]
        if len(found) != 1:
            raise A15EvalError(
                f"need --donor-map (found {len(found)} finished main-prep-*-donormap-* run(s))"
            )
        dm = found[0]
    else:
        p = Path(donor_map)
        dm = p if p.is_dir() else root / "runs" / str(donor_map)
    if not (dm / runs.STATUS_FILE).is_file() or runs.read_status(dm) != runs.DONE:
        raise A15EvalError(f"--donor-map {dm}: not a finished vlsft.donor_maps run")
    opp = dm / "donor_map_opposite_label.csv"
    if not opp.is_file():
        raise A15EvalError(f"--donor-map {dm}: missing {opp.name}")
    return dm


# ----- 1. Normal-template baseline (N1, self-contained from frozen split-v1 R) -----


def modal_train_impression(split_folder: Path) -> tuple[str, dict[str, Any]]:
    """Most frequent whitespace-normalized Impression on training slice R (D-174 / N1).

    Returns ``(modal_text, metadata)``. ``metadata`` never includes the raw Open-i text (D-143);
    it records only ``modal_text_sha256``, counts, word count, and share.
    """
    ref_path = split_folder / "references.jsonl"
    if not ref_path.is_file():
        raise A15EvalError(f"missing {ref_path}")
    r_texts: list[str] = []
    for line in ref_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("slice") == "R":
            r_texts.append(model_input_text(str(row["impression"])))
    if not r_texts:
        raise A15EvalError(f"{ref_path}: no training slice 'R' rows found")
    counts = Counter(r_texts)
    modal_text, modal_count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    meta = {
        "n_train": len(r_texts),
        "n_unique_train_impressions": len(counts),
        "modal_count": int(modal_count),
        "modal_share": float(modal_count / len(r_texts)),
        "modal_word_count": len(modal_text.split()),
        "modal_text_sha256": hashlib.sha256(modal_text.encode("utf-8")).hexdigest(),
    }
    return modal_text, meta


def write_normtmpl_pairs(split_folder: Path, out_path: Path) -> dict[str, Any]:
    """Write ``pairs.jsonl`` (NEVER_PUSH, D-143) pairing every test case (T20+T10) with R's modal
    normal-template Impression for exact RadEval/GREEN scoring."""
    modal_text, meta = modal_train_impression(split_folder)
    ref_path = split_folder / "references.jsonl"
    test_rows: list[dict[str, Any]] = []
    for line in ref_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("slice") in TEST_SLICES:
            test_rows.append(row)
    test_rows.sort(key=lambda r: int(r["case_id"]))
    if not test_rows:
        raise A15EvalError(f"{ref_path}: no test slice {TEST_SLICES} rows found")
    with out_path.open("x", encoding="utf-8", newline="\n") as fh:
        for row in test_rows:
            cid = str(row["case_id"])
            rec = {
                "pair_id": f"normtmpl:{cid}",
                "reference": str(row["impression"]),
                "output": modal_text,
                "label": "normtmpl",
                "case_id": cid,
                "arm": "N1",
                "seed": 0,
            }
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    return {**meta, "n_test": len(test_rows), "pairs_file": out_path.name}


# ----- 2. A15 model discovery & D-031 checkpoint selection -----


def expected_checkpoints(meta: Mapping[str, Any]) -> list[str]:
    save = int(meta["save_steps"])
    max_s = int(meta["max_steps"])
    if save <= 0 or max_s <= 0 or max_s % save:
        raise A15EvalError(f"{meta.get('run_id')}: invalid save_steps={save} / max_steps={max_s}")
    return [f"checkpoint-{s}" for s in range(save, max_s + 1, save)]


def _f5_loss_by_step(nll_folder: Path, v_uids: Sequence[int]) -> dict[int, float]:
    """Token-averaged F5 V loss (sum NLL / sum target tokens) at every step in nll.csv."""
    from vlsft.p7 import read_nll

    want = set(v_uids)
    rows = read_nll(nll_folder / "nll.csv")
    out: dict[int, float] = {}
    for step, per_case in sorted(rows.items()):
        if set(per_case) != want:
            raise A15EvalError(
                f"{nll_folder.name}: step {step} has {len(per_case)} cases, want {len(want)} V uids"
            )
        nll_sum = sum(v[0] for v in per_case.values())
        tok_sum = sum(v[1] for v in per_case.values())
        if tok_sum <= 0:
            raise A15EvalError(f"{nll_folder.name}: step {step} has {tok_sum} target tokens")
        val = nll_sum / tok_sum
        if not math.isfinite(val):
            raise A15EvalError(f"{nll_folder.name}: step {step} has non-finite F5 V loss {val!r}")
        out[int(step)] = val
    return out


def pick_a15_models(
    cfg: Any,
    root: Path,
    *,
    lr: float | None = None,
    sched: str = "cosine",
    exclude: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Find 5 finished A15 (train, F5) pairs on seeds.main, verify checkpoints, pick D-031."""
    from vlsft import model as M
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of
    from vlsft.p8 import checkpoint_name

    runs_dir = root / "runs"
    want_lr = float(lr) if lr is not None else float(cfg.get("optim.lr"))
    v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
    out: list[dict[str, Any]] = []
    for seed in cfg.get("seeds.main"):
        seed = int(seed)
        pairs, skipped = find_runs(
            runs_dir, arm=ARM, sched=sched, seed=seed, phase=PHASE, exclude=exclude
        )
        hit = [p for p in pairs if math.isclose(float(p.lr), want_lr, rel_tol=1e-9, abs_tol=0.0)]
        if len(hit) != 1:
            raise A15EvalError(
                f"{ARM} s{seed}: {len(hit)} finished {PHASE} run(s) at LR {want_lr:g} {sched} "
                f"(all LRs: {[p.lr for p in pairs]}; skipped: {skipped}); need exactly one"
            )
        p = hit[0]
        want_ckpts = expected_checkpoints(p.meta)
        saved = json.loads((p.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
        if sorted(saved) != sorted(want_ckpts):
            raise A15EvalError(f"{p.train.name}: checkpoints {sorted(saved)} != {want_ckpts}")
        missing = [c for c in want_ckpts if not (p.train / "checkpoints" / c).is_dir()]
        if missing:
            raise A15EvalError(f"{p.train.name}: checkpoint folders missing on disk: {missing}")

        _, _, table, _ = build_runs([p], v_uids, flag_settings(cfg))
        row = table[0]
        if row["best_epoch"] is None:
            raise A15EvalError(f"{p.train.name}: no finite F5 V loss at any checkpoint")
        pick_ckpt = checkpoint_name(row["best_epoch"], int(p.meta["steps_per_epoch"]), saved)
        pick_step = int(pick_ckpt.split("-")[1])
        e5_step = int(p.meta["max_steps"])
        e5_ckpt = f"checkpoint-{e5_step}"
        f5_steps = _f5_loss_by_step(p.nll, v_uids)
        if pick_step not in f5_steps or e5_step not in f5_steps:
            raise A15EvalError(
                f"{p.nll.name}: F5 nll.csv lacks pick_step {pick_step} or e5_step {e5_step}"
            )
        out.append(
            {
                "arm": ARM,
                "seed": seed,
                "lr": want_lr,
                "sched": sched,
                "train_run": p.train.name,
                "nll_run": p.nll.name,
                "steps_per_epoch": int(p.meta["steps_per_epoch"]),
                "max_steps": e5_step,
                "step0_val_loss": float(f5_steps[0]) if 0 in f5_steps else None,
                "pick_checkpoint": pick_ckpt,
                "pick_step": pick_step,
                "pick_epoch": float(row["best_epoch"]),
                "pick_val_loss": float(f5_steps[pick_step]),
                "e5_checkpoint": e5_ckpt,
                "e5_step": e5_step,
                "e5_epoch": float(e5_step / int(p.meta["steps_per_epoch"])),
                "e5_val_loss": float(f5_steps[e5_step]),
                "val_curve": {str(k): float(v) for k, v in sorted(f5_steps.items())},
            }
        )
    return out


# ----- 3. Pass specification & subprocess commands -----


@dataclass(frozen=True)
class EvalPass:
    arm: str
    seed: int
    train_run: str
    checkpoint: str
    view: str  # "pick" | "e5"
    slice_: str  # "T20" | "T10"
    condition: str  # "image_only" | "opposite_label"
    donor_map: str | None = None

    @property
    def label(self) -> str:
        return (
            f"{self.arm} s{self.seed} {self.view}({self.checkpoint}) {self.slice_} {self.condition}"
        )

    @property
    def key(self) -> tuple[str, int, str, str, str]:
        return (self.arm, self.seed, self.checkpoint, self.slice_, self.condition)


def build_passes(
    models: Sequence[Mapping[str, Any]],
    *,
    include_donor: bool = True,
    donor_map_id: str | None = None,
    include_e5: bool = True,
) -> tuple[list[EvalPass], list[dict[str, Any]]]:
    """Build generation passes in priority order: pick image_only -> pick opposite_label -> e5.

    Deduplicates e5 passes when a seed's picked checkpoint is already e5 (checkpoint-600).
    """
    passes: list[EvalPass] = []
    aliases: list[dict[str, Any]] = []

    for m in models:
        for sl in TEST_SLICES:
            passes.append(
                EvalPass(
                    arm=str(m["arm"]),
                    seed=int(m["seed"]),
                    train_run=str(m["train_run"]),
                    checkpoint=str(m["pick_checkpoint"]),
                    view="pick",
                    slice_=sl,
                    condition=COND_OWN,
                )
            )

    if include_donor:
        if not donor_map_id:
            raise A15EvalError("include_donor=True requires donor_map_id")
        for m in models:
            for sl in TEST_SLICES:
                passes.append(
                    EvalPass(
                        arm=str(m["arm"]),
                        seed=int(m["seed"]),
                        train_run=str(m["train_run"]),
                        checkpoint=str(m["pick_checkpoint"]),
                        view="pick",
                        slice_=sl,
                        condition=COND_DONOR,
                        donor_map=donor_map_id,
                    )
                )

    if include_e5:
        for m in models:
            if m["e5_checkpoint"] == m["pick_checkpoint"]:
                for sl in TEST_SLICES:
                    aliases.append(
                        {
                            "arm": m["arm"],
                            "seed": int(m["seed"]),
                            "view": "e5",
                            "same_as": "pick",
                            "checkpoint": m["e5_checkpoint"],
                            "slice": sl,
                            "condition": COND_OWN,
                        }
                    )
                continue
            for sl in TEST_SLICES:
                passes.append(
                    EvalPass(
                        arm=str(m["arm"]),
                        seed=int(m["seed"]),
                        train_run=str(m["train_run"]),
                        checkpoint=str(m["e5_checkpoint"]),
                        view="e5",
                        slice_=sl,
                        condition=COND_OWN,
                    )
                )
    return passes, aliases


def gen_cmd(p: EvalPass, root: Path, out_file: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "vlsft.generate",
        "--train-run",
        str(root / "runs" / p.train_run),
        "--checkpoint",
        p.checkpoint,
        "--slice",
        p.slice_,
        "--condition",
        p.condition,
        "--out-file",
        str(out_file),
    ]
    if p.donor_map is not None:
        cmd += ["--donor-map", str(root / "runs" / p.donor_map)]
    return cmd


def score_gen_cmd(
    gen_run: str, cache_from: Sequence[str], out_file: Path, gpu: str, root: Path
) -> list[str]:
    from vlsft.p2 import score_python_prefix

    cmd = [
        *score_python_prefix(),
        str(REPO / "score" / "score.py"),
        "--arm",
        str(REPO / "configs" / "arms" / "A15.yaml"),
        "--stage",
        "ablation",
        "--phase",
        PHASE,
        "--root",
        str(root),
        "--device",
        f"cuda:{gpu}",
        "--out-file",
        str(out_file),
        "gen",
        "--runs",
        gen_run,
    ]
    if cache_from:
        cmd += ["--cache-from", *cache_from]
    return cmd


def score_pairs_cmd(
    pairs_path: Path, what: str, cache_from: Sequence[str], out_file: Path, gpu: str, root: Path
) -> list[str]:
    from vlsft.p2 import score_python_prefix

    cmd = [
        *score_python_prefix(),
        str(REPO / "score" / "score.py"),
        "--arm",
        str(REPO / "configs" / "arms" / "A15.yaml"),
        "--stage",
        "ablation",
        "--phase",
        PHASE,
        "--root",
        str(root),
        "--device",
        f"cuda:{gpu}",
        "--out-file",
        str(out_file),
        "pairs",
        "--pairs",
        str(pairs_path),
        "--what",
        what,
    ]
    if cache_from:
        cmd += ["--cache-from", *cache_from]
    return cmd


def _mark_announced_failed(ann: Path, why: str) -> None:
    if not ann.is_file():
        return
    for line in ann.read_text(encoding="utf-8").splitlines():
        folder = Path(line.strip())
        if folder.is_dir() and (folder / runs.STATUS_FILE).is_file():
            if runs.read_status(folder) == runs.RUNNING:
                runs.set_status(folder, f"failed: {why}")


def run_step(
    cmd: list[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    label: str,
    out_file: Path,
) -> tuple[Path | None, int]:
    """Run one generation or scoring subprocess under Rule-36 watchdog + VLSFT_JOB_ANNOUNCE."""
    fd, ann_s = tempfile.mkstemp(prefix="a15ann-", suffix=".txt")
    os.close(fd)
    ann = Path(ann_s)
    step_env = {**env, runs.ANNOUNCE_ENV: str(ann)}
    out_file.unlink(missing_ok=True)

    try:
        try:
            rc, _secs = watchdog.run_watched(
                cmd,
                env=step_env,
                log_file=log_file,
                cwd=REPO,
                label=label,
                say=say,
            )
        except watchdog.StallError:
            _mark_announced_failed(ann, "stalled")
            return None, 124
        except BaseException:
            _mark_announced_failed(ann, "interrupted")
            raise
        if rc != 0:
            _mark_announced_failed(ann, f"exit {rc}")
            return None, rc
        if not out_file.is_file():
            return None, 1
        text = out_file.read_text(encoding="utf-8").strip()
        return (Path(text) if text else None), 0
    finally:
        ann.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _checkpoint_eval_state(
    folder: Path,
    rec: Mapping[str, Any],
    models: Sequence[Mapping[str, Any]],
    donor_map_id: str | None,
    main_t_id: str | None,
) -> str:
    """Atomically persist SOURCES, a15_eval_result.json, and a15_eval_summary.txt."""
    sources = [
        *(m["train_run"] for m in models),
        *(m["nll_run"] for m in models),
        *(g["gen_run"] for g in rec["generations"] if g.get("gen_run")),
        *(s["score_run"] for s in rec["scores"] if s.get("score_run")),
    ]
    nt = rec.get("normtmpl")
    if isinstance(nt, Mapping) and nt.get("score_run"):
        sources.append(str(nt["score_run"]))
    if donor_map_id:
        sources.append(donor_map_id)
    if main_t_id:
        sources.append(main_t_id)
    runs.write_sources(folder, sources)
    _atomic_write_text(
        folder / "a15_eval_result.json",
        json.dumps(rec, indent=2, sort_keys=True) + "\n",
    )
    summary_text = format_summary(rec)
    _atomic_write_text(folder / "a15_eval_summary.txt", summary_text)
    return summary_text


# ----- 4. Resume (--score-from) & reporting -----


def load_earlier(root: Path, eval_id: str) -> dict[str, Any]:
    folder = root / "analysis" / eval_id
    path = folder / "a15_eval_result.json"
    if not path.is_file():
        raise A15EvalError(f"--score-from {eval_id}: missing {path}")
    st = folder / runs.STATUS_FILE
    if not st.is_file() or runs.read_status(folder) == runs.RUNNING:
        raise A15EvalError(f"--score-from {eval_id}: still running or missing STATUS")
    return json.loads(path.read_text(encoding="utf-8"))


def format_summary(rec: Mapping[str, Any]) -> str:
    lines = [
        f"A15 Eval Summary: {rec['analysis_id']}",
        f"LR: {rec['lr']:g} ({rec['sched']}) | Main-T ref: {rec.get('main_t_from')}",
        f"Donor map: {rec.get('donor_map') or 'disabled'}",
        "",
        "Models & D-031 Picks:",
    ]
    for m in rec.get("models", []):
        lines.append(
            f"  s{m['seed']}: pick={m['pick_checkpoint']} (e{m['pick_epoch']:g}, "
            f"V={m['pick_val_loss']:.5f}) | e5={m['e5_checkpoint']} (V={m['e5_val_loss']:.5f}) | "
            f"train={m['train_run']}"
        )
    gens = rec.get("generations", [])
    scores = rec.get("scores", [])
    n_gen_ok = sum(1 for g in gens if g.get("result") == "done")
    n_sc_ok = sum(1 for s in scores if s.get("result") == "done")
    lines += [
        "",
        f"Generations: {n_gen_ok} / {len(gens)} done",
        f"Scores:      {n_sc_ok} / {len(scores)} done",
    ]
    nt = rec.get("normtmpl")
    if nt:
        lines.append(
            f"NormTmpl:    modal_count={nt['modal_count']}/{nt['n_train']} "
            f"({100.0 * nt['modal_share']:.1f}%), score_run={nt.get('score_run')} "
            f"({nt.get('result')})"
        )
    if rec.get("failed"):
        lines.append("")
        lines.append(f"FAILED ({len(rec['failed'])}):")
        for f in rec["failed"]:
            lines.append(f"  - {f}")
    return "\n".join(lines) + "\n"


def _score_order_key(g: Mapping[str, Any]) -> tuple[int, int, str]:
    view = str(g.get("view", ""))
    cond = str(g.get("condition", ""))
    prio = 0 if (view == "pick" and cond == COND_OWN) else (1 if cond == COND_DONOR else 2)
    return (prio, int(g.get("seed", 0)), str(g.get("slice", "")))


def a15_eval_job(
    cfg: Any,
    root: Path,
    args: argparse.Namespace,
    *,
    step_runner: Callable[..., tuple[Path | None, int]] = run_step,
) -> tuple[Path, dict[str, Any]]:
    """Run (or resume) A15 Stage-T generation + sequential 1-GPU scoring."""
    from vlsft import model as M

    runs.pin_code()
    check_ablation_keys(cfg, GEN_KEYS, "generation")
    if not args.no_score:
        check_ablation_keys(cfg, SCORE_KEYS, "scoring")

    earlier: dict[str, Any] | None = None
    if args.score_from:
        earlier = load_earlier(root, args.score_from)

    main_t_id = args.main_t_from or (earlier.get("main_t_from") if earlier else None)
    main_t_ctx = load_main_t_context(root, main_t_id) if main_t_id else None

    if earlier is not None:
        models = list(earlier["models"])
        lr = float(earlier["lr"])
        sched = str(earlier["sched"])
        donor_map_id = earlier.get("donor_map")
        include_donor = bool(earlier.get("include_donor", False))
        include_e5 = bool(earlier.get("include_e5", True))
        include_normtmpl = bool(earlier.get("include_normtmpl", True))
        aliases = list(earlier.get("aliases", []))
    else:
        lr = float(args.lr) if args.lr is not None else float(cfg.get("optim.lr"))
        sched = str(args.sched)
        with heartbeat("discovering A15 models & picking D-031 checkpoints"):
            models = pick_a15_models(cfg, root, lr=lr, sched=sched, exclude=args.exclude)
        include_donor = not args.no_donor
        donor_map_id = resolve_donor_map(root, args.donor_map).name if include_donor else None
        include_e5 = not args.no_e5
        include_normtmpl = not args.no_normtmpl
        _, aliases = build_passes(
            models, include_donor=include_donor, donor_map_id=donor_map_id, include_e5=include_e5
        )

    passes, _ = build_passes(
        models, include_donor=include_donor, donor_map_id=donor_map_id, include_e5=include_e5
    )

    if args.check_only:
        say(
            f"A15 check-only OK: {len(models)} models (lr={lr:g} {sched}), "
            f"{len(passes)} gen passes ({len(aliases)} e5 aliases), "
            f"donor_map={donor_map_id}, normtmpl={include_normtmpl}"
        )
        return root, {"models": models, "n_passes": len(passes), "donor_map": donor_map_id}

    aid = runs.build_analysis_id(phase=PHASE, what="eval")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    logs = folder / "step_logs"
    logs.mkdir()
    failed: list[dict[str, Any]] = []

    rec: dict[str, Any] = {
        "analysis_id": aid,
        "phase": PHASE,
        "arm": ARM,
        "lr": lr,
        "sched": sched,
        "main_t_from": main_t_id,
        "f6_tag": main_t_ctx["f6_tag"]
        if main_t_ctx
        else (earlier.get("f6_tag") if earlier else None),
        "donor_map": donor_map_id,
        "include_donor": include_donor,
        "include_e5": include_e5,
        "include_normtmpl": include_normtmpl,
        "resumed_from": args.score_from,
        "models": models,
        "aliases": aliases,
        "generations": [],
        "scores": [],
        "normtmpl": None,
        "made": [],
        "failed": failed,
    }

    try:
        split_folder = M.frozen_split(cfg, root)
        inputs_sha: dict[str, str] = {"split/SHA256SUMS": cfg.get("frozen.split")["sha256"]}
        if donor_map_id:
            dm_opp = root / "runs" / donor_map_id / "donor_map_opposite_label.csv"
            inputs_sha[f"{donor_map_id}/donor_map_opposite_label.csv"] = hashlib.sha256(
                dm_opp.read_bytes()
            ).hexdigest()
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs_sha,
            determinism=(
                "greedy batch 1 (D-072); sequential 1-GPU RadEval/GREEN scoring (BUG-FIR-16)"
            ),
            extra_meta={"lr": lr, "sched": sched, "main_t_from": main_t_id},
        )

        # Carry forward completed generations/scores/normtmpl when resuming via --score-from
        prior_gens: dict[tuple[str, int, str, str, str], dict[str, Any]] = {}
        prior_scores: dict[str, dict[str, Any]] = {}
        if earlier is not None:
            for g in earlier.get("generations", []):
                if g.get("result") == "done" and g.get("gen_run"):
                    gdir = root / "runs" / g["gen_run"]
                    if (gdir / runs.STATUS_FILE).is_file() and runs.read_status(gdir) == runs.DONE:
                        k = (g["arm"], int(g["seed"]), g["checkpoint"], g["slice"], g["condition"])
                        prior_gens[k] = dict(g)
            for s in earlier.get("scores", []):
                if s.get("result") == "done" and s.get("score_run"):
                    sdir = root / "runs" / s["score_run"]
                    if (sdir / runs.STATUS_FILE).is_file() and runs.read_status(sdir) == runs.DONE:
                        prior_scores[str(s["gen_run"])] = dict(s)
            nt_prev = earlier.get("normtmpl")
            if (
                isinstance(nt_prev, Mapping)
                and nt_prev.get("result") == "done"
                and nt_prev.get("score_run")
            ):
                sdir = root / "runs" / str(nt_prev["score_run"])
                if (sdir / runs.STATUS_FILE).is_file() and runs.read_status(sdir) == runs.DONE:
                    rec["normtmpl"] = dict(nt_prev)

        # Persist initial state immediately so even early interruptions leave a resumable record
        _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)

        gpu = str(args.gpus[0])
        g_env = {**gen_env(gpu), "VLSFT_SERVER_ROOT": str(root)}

        # Step 1: Generation passes (reuse completed passes on --score-from)
        for idx, p in enumerate(passes, start=1):
            if p.key in prior_gens:
                rec["generations"].append(prior_gens[p.key])
                continue
            out_file = logs / f"gen_{idx:02d}.out"
            log_file = (
                logs / f"gen_{idx:02d}_{p.arm}_s{p.seed}_{p.view}_{p.slice_}_{p.condition}.log"
            )
            gdir, rc = step_runner(
                gen_cmd(p, root, out_file),
                env=g_env,
                log_file=log_file,
                label=f"gen {idx}/{len(passes)} {p.label}",
                out_file=out_file,
            )
            entry: dict[str, Any] = {
                "arm": p.arm,
                "seed": p.seed,
                "train_run": p.train_run,
                "checkpoint": p.checkpoint,
                "view": p.view,
                "slice": p.slice_,
                "condition": p.condition,
                "donor_map": p.donor_map,
                "gen_run": gdir.name if gdir else None,
                "result": "done" if (gdir and rc == 0) else "failed",
            }
            if gdir is not None and rc == 0:
                gs = json.loads((gdir / "gen_summary.json").read_text(encoding="utf-8"))
                entry["n"] = gs.get("n")
                entry["cap_hits"] = gs.get("cap_hits")
                entry["empty"] = gs.get("empty")
                rec["made"].append(gdir.name)
            else:
                failed.append({"step": f"gen {p.label}", "rc": rc})
            rec["generations"].append(entry)
            _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)

        # Step 2: Sequential 1-GPU offline RadEval/GREEN scoring (BUG-FIR-16 & BUG-FIR-18 safe)
        if not args.no_score:
            from vlsft.p2 import score_env

            seed_caches = main_t_ctx["cache_runs"] if main_t_ctx else []
            caches = collect_matching_caches(
                root, seed_caches=seed_caches, extra_caches=args.cache_from
            )
            say(f"Scoring sequentially on cuda:{gpu} with {len(caches)} seeded pair cache(s)")
            s_env = score_env(root, gpu, root / cfg.get("scoring.models.scorers_dir"))

            # 2a. Score normtmpl floor first (or reuse from earlier)
            if include_normtmpl and rec["normtmpl"] is None:
                pairs_path = folder / "pairs.jsonl"  # NEVER_PUSH in scripts/push_results.sh (D-143)
                nt_meta = write_normtmpl_pairs(split_folder, pairs_path)
                out_file = logs / "score_normtmpl.out"
                log_file = logs / "score_normtmpl.log"
                sdir, rc = step_runner(
                    score_pairs_cmd(pairs_path, "normtmpl", caches, out_file, gpu, root),
                    env=s_env,
                    log_file=log_file,
                    label="score normtmpl floor (N=962)",
                    out_file=out_file,
                )
                nt_meta["score_run"] = sdir.name if sdir else None
                nt_meta["result"] = "done" if (sdir and rc == 0) else "failed"
                rec["normtmpl"] = nt_meta
                if sdir is not None and rc == 0:
                    rec["made"].append(sdir.name)
                    if (sdir / "pair_cache.jsonl").is_file() and sdir.name not in caches:
                        caches.append(sdir.name)
                else:
                    failed.append({"step": "score normtmpl", "rc": rc})
                _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)

            # 2b. Score every finished generation pass in priority order
            done_gens = sorted(
                (g for g in rec["generations"] if g.get("result") == "done" and g.get("gen_run")),
                key=_score_order_key,
            )
            for idx, g in enumerate(done_gens, start=1):
                gid = str(g["gen_run"])
                if gid in prior_scores:
                    rec["scores"].append(prior_scores[gid])
                    sid_prev = str(prior_scores[gid]["score_run"])
                    if (
                        root / "runs" / sid_prev / "pair_cache.jsonl"
                    ).is_file() and sid_prev not in caches:
                        caches.append(sid_prev)
                    continue
                out_file = logs / f"score_{idx:02d}.out"
                log_file = logs / f"score_{idx:02d}_{gid}.log"
                sdir, rc = step_runner(
                    score_gen_cmd(gid, caches, out_file, gpu, root),
                    env=s_env,
                    log_file=log_file,
                    label=f"score {idx}/{len(done_gens)} {gid}",
                    out_file=out_file,
                )
                s_entry = {
                    "gen_run": gid,
                    "arm": g["arm"],
                    "seed": g["seed"],
                    "checkpoint": g["checkpoint"],
                    "view": g["view"],
                    "slice": g["slice"],
                    "condition": g["condition"],
                    "score_run": sdir.name if sdir else None,
                    "result": "done" if (sdir and rc == 0) else "failed",
                }
                rec["scores"].append(s_entry)
                if sdir is not None and rc == 0:
                    rec["made"].append(sdir.name)
                    if (sdir / "pair_cache.jsonl").is_file() and sdir.name not in caches:
                        caches.append(sdir.name)
                else:
                    failed.append({"step": f"score {gid}", "rc": rc})
                _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)

        # Write final SOURCES, result JSON, and summary
        summary_text = _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)
        print(summary_text, flush=True)
        if failed:
            runs.set_status(folder, f"failed: {len(failed)} step(s) failed")
        else:
            runs.set_status(folder, runs.DONE)
    except BaseException as e:
        saved_sig = _ignore_stop_signals()
        try:
            _checkpoint_eval_state(folder, rec, models, donor_map_id, main_t_id)
            runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        finally:
            _restore_signals(saved_sig)
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()

    if not args.no_push and not os.environ.get("SLURM_JOB_ID"):
        todo_push = unpushed(root, [*rec["made"], aid])
        if todo_push:
            say(
                f"Skipping automatic push; push {len(todo_push)} folder(s) "
                "via a15_05_push_results_login.sh"
            )
    return folder, rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.a15_eval", description=__doc__.splitlines()[0]
    )
    p.add_argument("--lr", type=float, default=None, help="chosen A15 LoRA LR (default: A15.yaml)")
    p.add_argument("--sched", choices=("cosine", "constant"), default="cosine")
    p.add_argument(
        "--main-t-from",
        default=None,
        help="completed main-mgent-* analysis ID (for pair cache seeding & provenance)",
    )
    p.add_argument(
        "--donor-map",
        default=None,
        help="completed vlsft.donor_maps run ID or path (auto-detected if unique)",
    )
    p.add_argument("--cache-from", nargs="*", default=[], help="extra score run IDs to seed caches")
    p.add_argument(
        "--exclude", nargs="*", default=[], help="duplicate train/nll run IDs to exclude"
    )
    p.add_argument("--gpus", nargs="+", default=["0"], help="GPU index (1 GPU used sequentially)")
    p.add_argument("--score-from", default=None, help="resume scoring an earlier a15-eval-* job")
    p.add_argument("--no-score", action="store_true", help="generate only; skip RadEval scoring")
    p.add_argument(
        "--no-donor", action="store_true", help="skip A15 opposite_label donor swap pass"
    )
    p.add_argument("--no-e5", action="store_true", help="skip supplementary epoch-5 pass")
    p.add_argument("--no-normtmpl", action="store_true", help="skip normtmpl baseline scoring")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--check-only", action="store_true", help="CPU pre-flight validation only")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)

    def _on_stop(signum: int, _frame: Any) -> None:
        raise SystemExit(f"signal {signum}")

    for sig_name in ("SIGHUP", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _on_stop)

    from vlsft import paths
    from vlsft.train import load_cfg

    cfg = load_cfg(ARM, "ablation", False)
    root = paths.resolve_server_root(cfg, a.server_root)
    folder, rec = a15_eval_job(cfg, root, a)
    if a.out_file and not a.check_only:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 1 if rec.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
