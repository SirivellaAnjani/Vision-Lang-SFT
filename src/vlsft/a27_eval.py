"""A27 frontal+lateral two-view ablation: Stage-T generation & RadEval scoring driver (D-252).

Runs as one modular driver (CLAUDE.md rules 12, 27, 36):
1. Picks each of the 5 A27 seeds (1000..5000) at its lowest teacher-forced F5 V-loss half-epoch
   checkpoint (D-031; ``vlsft.p7.build_runs``, ties -> earlier). Verifies all 10 checkpoints exist.
2. Generates Stage-T (``T20`` + ``T10``, exact N = 962) outputs for ``real`` (both views where
   available) and ``no_image`` ONLY (D-252: no medoid, no donor, no flip; 5 x 2 x 2 = 20 passes).
3. Scores every finished generation run sequentially on 1 GPU in ``envs/score`` (``BUG-FIR-16``
   safe: avoids parallel-wave I-C2 float-ULP conflicts), seeding ``--cache-from`` with completed
   Main Stage-T and Stage-V pair caches so shared (ref, hyp) impressions reuse exact cached scores.
4. Writes ``analysis/a27-evalt-<stamp>/{a27_eval_result.json,a27_eval_summary.txt,SOURCES,STATUS}``.

    python -m vlsft.a27_eval --server-root "$JOB_ROOT" --check-only
    python -m vlsft.a27_eval --server-root "$JOB_ROOT" --gpu 0 \\
        --main-t-from main-mgent-20261211-115922 --main-v-from main-mgenv-20261210-010525
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlsft import manifest, paths, runs, watchdog
from vlsft import model as M
from vlsft import train as T
from vlsft.main_gen import (
    GEN_KEYS,
    SCORE_KEYS,
    expected_checkpoints,
    gen_env,
    heartbeat,
    mark_announced,
)
from vlsft.p2 import prepare_scorers, score_env, score_python_prefix

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("a27_eval")
PHASE = "a27"
ARM = "A27"
TEST_SLICES = ("T20", "T10")
CONDITIONS = ("real", "no_image")  # D-252: real and no_image only


class A27EvalError(RuntimeError):
    """An A27 training run, checkpoint, generation pass, or scoring step is invalid or failed."""


def say(msg: str) -> None:
    text = f"=== {time.strftime('%H:%M:%S')} {msg}"
    print(text, flush=True)
    log.info(msg)


def check_ablation_keys(cfg: Any, keys: Sequence[str], what: str) -> None:
    bad = [
        f"{k} ({leaf.status})"
        for k in keys
        if (leaf := cfg.leaf(k)) is not None and not leaf.is_final
    ]
    if bad:
        raise SystemExit(
            f"STOP: A27 {what} at stage ablation would refuse on non-final keys (D-262): "
            + ", ".join(bad)
        )


def pick_a27_models(cfg: Any, root: Path, *, phase: str = PHASE) -> list[dict[str, Any]]:
    """Find the 5 finished A27 (train, F5 V NLL) pairs and pick each seed's lowest V-loss ckpt."""
    from vlsft.p7 import build_runs, find_runs, flag_settings, groups_of
    from vlsft.p8 import checkpoint_name

    runs_dir = root / "runs"
    lr = float(cfg.get("optim.lr"))
    sched = str(cfg.get("sched.type"))
    v_uids = [u for u, (s, _) in groups_of(M.frozen_split(cfg, root)).items() if s == "V"]
    out: list[dict[str, Any]] = []
    for seed in cfg.get("seeds.main"):
        seed_i = int(seed)
        pairs, skipped = find_runs(runs_dir, arm=ARM, sched=sched, seed=seed_i, phase=phase)
        hit = [p for p in pairs if math.isclose(float(p.lr), lr, rel_tol=1e-12, abs_tol=0.0)]
        if len(hit) != 1 or len(pairs) != 1:
            raise A27EvalError(
                f"{ARM} s{seed_i}: found {len(hit)} finished {phase} run(s) at LR {lr:g} {sched} "
                f"(all LRs: {[p.lr for p in pairs]}; skipped: {skipped}); need exactly 1"
            )
        pair = hit[0]
        saved = json.loads((pair.train / "train_summary.json").read_text("utf-8"))["checkpoints"]
        want = expected_checkpoints(pair.meta)
        if sorted(saved) != sorted(want):
            raise A27EvalError(f"{pair.train.name}: checkpoints {sorted(saved)} != {want}")
        missing = [c for c in want if not (pair.train / "checkpoints" / c).is_dir()]
        if missing:
            raise A27EvalError(f"{pair.train.name}: checkpoint folders missing on disk: {missing}")
        _, _, table, _ = build_runs([pair], v_uids, flag_settings(cfg))
        row = table[0]
        if row["best_epoch"] is None:
            raise A27EvalError(f"{pair.train.name}: no finite V loss at any checkpoint")
        pick = checkpoint_name(row["best_epoch"], int(pair.meta["steps_per_epoch"]), saved)
        out.append(
            {
                "arm": ARM,
                "seed": seed_i,
                "train_run": pair.train.name,
                "nll_run": pair.nll.name,
                "best_epoch": float(row["best_epoch"]),
                "best_loss": float(row["best_loss"]),
                "step0_loss": float(row["step0_loss"]),
                "loss_by_epoch": dict(row["loss_by_epoch"]),
                "checkpoint": pick,
                "final_checkpoint": want[-1],
            }
        )
    return out


@dataclass(frozen=True)
class A27Pass:
    arm: str
    seed: int
    train_run: str
    checkpoint: str
    slice: str
    condition: str
    view: str = "pick"

    @property
    def label(self) -> str:
        return (
            f"{self.arm} s{self.seed} {self.slice} {self.condition} {self.view} {self.checkpoint}"
        )


def _pass_key(x: Any) -> tuple[str, int, str, str, str]:
    if isinstance(x, Mapping):
        return (str(x["arm"]), int(x["seed"]), str(x["slice"]), str(x["condition"]), str(x["view"]))
    return (x.arm, x.seed, x.slice, x.condition, x.view)


def plan_passes(models: Sequence[Mapping[str, Any]], *, include_e5: bool = False) -> list[A27Pass]:
    """Plan D-252 Stage-T passes: 5 seeds x 2 slices (T20, T10) x 2 conditions (real, no_image)."""
    out: list[A27Pass] = []
    for m in sorted(models, key=lambda item: int(item["seed"])):
        views = [("pick", str(m["checkpoint"]))]
        if include_e5 and str(m["final_checkpoint"]) != str(m["checkpoint"]):
            views.append(("e5", str(m["final_checkpoint"])))
        for sl in TEST_SLICES:
            for view, ckpt in views:
                for cond in CONDITIONS:
                    out.append(
                        A27Pass(
                            arm=ARM,
                            seed=int(m["seed"]),
                            train_run=str(m["train_run"]),
                            checkpoint=ckpt,
                            slice=sl,
                            condition=cond,
                            view=view,
                        )
                    )
    return out


def gen_cmd(p: A27Pass, root: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vlsft.generate",
        "--train-run",
        str(root / "runs" / p.train_run),
        "--checkpoint",
        p.checkpoint,
        "--slice",
        p.slice,
        "--condition",
        p.condition,
    ]


def score_cmd(gen_id: str, cache_from: Sequence[str], out_file: Path, gpu: str) -> list[str]:
    cmd = [
        *score_python_prefix(),
        str(REPO / "score" / "score.py"),
        "--stage",
        "ablation",
        "--phase",
        PHASE,
        "--device",
        f"cuda:{gpu}",
        "--out-file",
        str(out_file),
        "gen",
        "--runs",
        gen_id,
    ]
    if cache_from:
        cmd += ["--cache-from", *cache_from]
    return cmd


def _read_cache_header(cache_path: Path) -> tuple[str, str] | None:
    """Return ``(fingerprint, key_rule)`` from the first non-empty line of ``pair_cache.jsonl``."""
    try:
        with cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                hdr = json.loads(line).get("header")
                if isinstance(hdr, Mapping) and hdr.get("fingerprint") and hdr.get("key_rule"):
                    return str(hdr["fingerprint"]), str(hdr["key_rule"])
                return None
    except (OSError, ValueError):
        return None
    return None


def _collect_seed_caches(root: Path, analysis_ids: Sequence[str]) -> list[str]:
    """Collect finished score-run IDs with on-disk pair_cache.jsonl from Main Stage-T/V records,
    plus any other finished same-fingerprint ``*-score-*`` run in ``root/runs`` (prevents
    ``BUG-FIR-18`` ``I-C2`` float-ULP conflicts against D-147 or sibling score caches)."""
    found: list[str] = []
    seen: set[str] = set()
    ref_sig: tuple[str, str] | None = None
    for aid in analysis_ids:
        if not aid:
            continue
        rec_path = root / "analysis" / aid / "main_gen_result.json"
        if not rec_path.is_file():
            raise A27EvalError(f"seed cache analysis missing: {rec_path}")
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        for sc in rec.get("scores", []):
            if sc.get("result") != "done" or not sc.get("score_run"):
                continue
            sid = str(sc["score_run"])
            if sid in seen:
                continue
            sdir = root / "runs" / sid
            cache_p = sdir / "pair_cache.jsonl"
            if (
                (sdir / runs.STATUS_FILE).is_file()
                and runs.read_status(sdir) == runs.DONE
                and cache_p.is_file()
            ):
                if ref_sig is None:
                    ref_sig = _read_cache_header(cache_p)
                seen.add(sid)
                found.append(sid)
    runs_dir = root / "runs"
    if ref_sig is not None and runs_dir.is_dir():
        for sdir in sorted(runs_dir.glob("*-score-*")):
            sid = sdir.name
            if sid in seen or not sdir.is_dir():
                continue
            cache_p = sdir / "pair_cache.jsonl"
            if (
                (sdir / runs.STATUS_FILE).is_file()
                and runs.read_status(sdir) == runs.DONE
                and cache_p.is_file()
                and _read_cache_header(cache_p) == ref_sig
            ):
                seen.add(sid)
                found.append(sid)
    return found


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _ignore_stop_signals() -> None:
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)


def run_step(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    log_file: Path,
    label: str,
    watched: Callable[..., tuple[int, float]] = watchdog.run_watched,
) -> tuple[Path | None, float]:
    """Run one subprocess step under rule-36 stall watchdog; return (job_folder or None, secs).

    Matches ``main_gen.run_step``: ``watchdog.run_watched`` returns ``(rc, secs)`` and raises
    ``watchdog.StallError`` on stall. Any announced job folder left at ``running`` is marked
    ``failed`` on non-zero exit, missing output, stall, or signal interrupt.
    """
    fd_out, out_tmp = tempfile.mkstemp(prefix="a27step-", suffix=".txt")
    fd_ann, ann_tmp = tempfile.mkstemp(prefix="a27ann-", suffix=".txt")
    os.close(fd_out)
    os.close(fd_ann)
    out_p, ann_p = Path(out_tmp), Path(ann_tmp)
    full_cmd = list(cmd)
    if "--out-file" not in full_cmd:
        full_cmd += ["--out-file", str(out_p)]
    else:
        full_cmd[full_cmd.index("--out-file") + 1] = str(out_p)
    step_env = {**env, runs.ANNOUNCE_ENV: str(ann_p)}
    try:
        rc, secs = watched(
            full_cmd,
            env=step_env,
            log_file=log_file,
            cwd=REPO,
            label=label,
            say=say,
        )
        text = out_p.read_text(encoding="utf-8").strip()
        if rc != 0 or not text:
            mark_announced(ann_p, f"exit {rc}; step ended without marking its folder")
            return None, secs
        return Path(text), secs
    except watchdog.StallError:
        mark_announced(ann_p, "stalled; stopped by a27_eval watchdog (CLAUDE.md rule 36)")
        raise
    except BaseException as exc:
        mark_announced(ann_p, f"stopped: {type(exc).__name__} in a27_eval driver")
        raise
    finally:
        out_p.unlink(missing_ok=True)
        ann_p.unlink(missing_ok=True)


def render_summary(rec: Mapping[str, Any]) -> str:
    lines = [
        f"=== A27 Two-View Stage-T Evaluation ({rec['analysis_id']}) ===",
        f"models_picked: {len(rec.get('models', []))}",
    ]
    for m in rec.get("models", []):
        lines.append(
            f"  s{m['seed']}: {m['checkpoint']} (best_epoch={m['best_epoch']}, "
            f"best_V_loss={m['best_loss']:.6f}, train={m['train_run']})"
        )
    done_g = sum(1 for g in rec.get("gens", []) if g.get("result") == "done")
    tot_g = len(rec.get("gens", []))
    done_s = sum(1 for s in rec.get("scores", []) if s.get("result") == "done")
    tot_s = len(rec.get("scores", []))
    lines.append(f"generations: {done_g}/{tot_g} done")
    lines.append(f"scores: {done_s}/{tot_s} done (seed_caches={len(rec.get('seed_caches', []))})")
    done_gens = [g for g in rec.get("gens", []) if g.get("result") == "done"]
    cap_hits = sum(int(g.get("cap_hits") or 0) for g in done_gens)
    empties = sum(int(g.get("empty") or 0) for g in done_gens)
    lines.append(f"cap_hits_total: {cap_hits} | empty_outputs_total: {empties}")
    if rec.get("error"):
        lines.append(f"ERROR: {rec['error']}")
    return "\n".join(lines) + "\n"


def select_a27_score_runs(
    rec: Mapping[str, Any],
    *,
    view: str = "pick",
    condition: str | None = None,
    require_complete: bool = True,
) -> list[str]:
    """Return finished A27 score-run IDs from an ``a27_eval_result.json`` record."""
    if require_complete and rec.get("error"):
        raise A27EvalError(f"cannot select score runs from errored record: {rec['error']}")
    if require_complete and rec.get("missing_gens"):
        raise A27EvalError(
            f"A27 eval record is incomplete ({len(rec['missing_gens'])} missing gen passes)"
        )
    score_by_gen = {
        str(s["gen_run"]): str(s["score_run"])
        for s in rec.get("scores", [])
        if s.get("result") == "done" and s.get("gen_run") and s.get("score_run")
    }
    done_by_key: dict[tuple[str, int, str, str, str], str] = {}
    out: list[str] = []
    for g in rec.get("gens", []):
        if str(g.get("view", "pick")) != view:
            continue
        if condition is not None and str(g.get("condition")) != condition:
            continue
        if g.get("result") != "done" or not g.get("gen_run"):
            if require_complete:
                raise A27EvalError(
                    f"A27 pass s{g.get('seed')} {g.get('slice')} {g.get('condition')} not done"
                )
            continue
        gid = str(g["gen_run"])
        sid = score_by_gen.get(gid)
        if sid is None:
            raise A27EvalError(f"A27 generation run {gid} has no finished score run")
        done_by_key[_pass_key(g)] = sid
        out.append(sid)
    if require_complete and rec.get("models"):
        planned = plan_passes(rec["models"], include_e5=bool(rec.get("include_e5")))
        want = [
            p for p in planned if p.view == view and (condition is None or p.condition == condition)
        ]
        missing = [p.label for p in want if _pass_key(p) not in done_by_key]
        if missing:
            raise A27EvalError(
                f"A27 eval record is missing {len(missing)} planned pass(es): {missing[:3]}"
            )
    return list(dict.fromkeys(out))


def eval_job(
    cfg: Any,
    root: Path,
    *,
    gpu: str = "0",
    main_t_from: str | None = None,
    main_v_from: str | None = None,
    score_from: str | None = None,
    fill_from: str | None = None,
    no_score: bool = False,
    include_e5: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Run A27 checkpoint pick + Stage-T generation + sequential RadEval scoring."""
    if score_from and fill_from:
        raise A27EvalError("pass at most one of --score-from or --fill-from")
    check_ablation_keys(cfg, GEN_KEYS, "generation")
    if not no_score:
        check_ablation_keys(cfg, SCORE_KEYS, "scoring")
    code_pin = runs.pin_code()

    aid = runs.build_analysis_id(phase=PHASE, what="evalt")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    logs_dir = root / "scratch" / f"{aid}-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    rec: dict[str, Any] = {
        "analysis_id": aid,
        "phase": PHASE,
        "arm": ARM,
        "views": cfg.get("data.views"),
        "code_pin": code_pin,
        "gpu": gpu,
        "main_t_from": main_t_from,
        "main_v_from": main_v_from,
        "score_from": score_from,
        "fill_from": fill_from,
        "include_e5": include_e5,
        "models": [],
        "gens": [],
        "missing_gens": [],
        "scores": [],
        "seed_caches": [],
        "error": None,
    }
    res_path = folder / "a27_eval_result.json"
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": cfg.get("frozen.split")["sha256"]},
            determinism="greedy batch-1 gen + sequential 1-GPU RadEval scoring (D-072, BUG-FIR-16)",
        )
        prior_gens: list[dict[str, Any]] = []
        prior_scores: list[dict[str, Any]] = []
        resume_id = score_from or fill_from
        if resume_id:
            prev_path = root / "analysis" / resume_id / "a27_eval_result.json"
            if not prev_path.is_file():
                raise A27EvalError(f"missing prior A27 eval record: {prev_path}")
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            models = prev["models"]
            prior_gens = [g for g in prev.get("gens", []) if g.get("result") == "done"]
            prior_scores = [s for s in prev.get("scores", []) if s.get("result") == "done"]
        else:
            with heartbeat("pick_a27_models"):
                models = pick_a27_models(cfg, root, phase=PHASE)
        rec["models"] = models
        planned = plan_passes(models, include_e5=include_e5)

        done_gen_by_key = {_pass_key(g): g for g in prior_gens}
        gens: list[dict[str, Any]] = list(prior_gens)
        rec["gens"] = gens
        rec["scores"] = list(prior_scores)
        _write_json_atomic(res_path, rec)
        if not score_from:
            todo_passes = [p for p in planned if _pass_key(p) not in done_gen_by_key]
            say(f"A27 generation: {len(todo_passes)} pass(es) to run ({len(prior_gens)} carried)")
            for p in todo_passes:
                say(f"gen {p.label} on cuda:{gpu}")
                gdir, secs = run_step(
                    gen_cmd(p, root),
                    env=gen_env(gpu),
                    log_file=logs_dir / f"gen-cuda{gpu}.log",
                    label=p.label,
                )
                entry: dict[str, Any] = {**asdict(p), "gpu": gpu, "seconds": round(secs)}
                if gdir is None:
                    entry["gen_run"], entry["result"] = None, "failed"
                    say(f"gen FAILED: {p.label}")
                else:
                    entry["gen_run"] = gdir.name
                    summ = json.loads((gdir / "gen_summary.json").read_text("utf-8"))
                    for k in ("n", "cap_hits", "empty", "n_two_view", "n_one_view", "n_zero_view"):
                        if k in summ:
                            entry[k] = summ[k]
                    entry["result"] = "done"
                    done_gen_by_key[_pass_key(p)] = entry
                    say(f"gen done: {p.label} -> {gdir.name} ({secs:.0f}s)")
                gens.append(entry)
                rec["gens"] = gens
                _write_json_atomic(res_path, rec)
        rec["gens"] = gens
        missing_gens = [p.label for p in planned if _pass_key(p) not in done_gen_by_key]
        rec["missing_gens"] = missing_gens
        _write_json_atomic(res_path, rec)

        scores: list[dict[str, Any]] = list(prior_scores)
        if not no_score:
            seed_caches = _collect_seed_caches(root, [x for x in (main_v_from, main_t_from) if x])
            rec["seed_caches"] = seed_caches
            done_score_gens = {str(s["gen_run"]) for s in prior_scores if s.get("gen_run")}
            gen_ids_to_score = [
                str(g["gen_run"])
                for g in gens
                if g.get("result") == "done"
                and g.get("gen_run")
                and str(g["gen_run"]) not in done_score_gens
            ]
            cache_chain = list(
                dict.fromkeys([*seed_caches, *(str(s["score_run"]) for s in prior_scores)])
            )
            say(
                f"A27 scoring: {len(gen_ids_to_score)} pass(es) sequentially on cuda:{gpu} "
                f"(seeded with {len(cache_chain)} pair cache(s))"
            )
            if gen_ids_to_score:
                scorers = prepare_scorers(root, logs_dir / "scorers_copy.log", logs_dir)
                s_env = score_env(root, gpu, scorers)
                for gid in gen_ids_to_score:
                    sdir, secs = run_step(
                        score_cmd(gid, cache_chain, Path("out.txt"), gpu),
                        env=s_env,
                        log_file=logs_dir / f"score-cuda{gpu}.log",
                        label=f"score {gid}",
                    )
                    s_entry: dict[str, Any] = {
                        "gen_run": gid,
                        "gpu": gpu,
                        "seconds": round(secs),
                        "cache_from": len(cache_chain),
                    }
                    if sdir is None:
                        s_entry["score_run"], s_entry["result"] = None, "failed"
                        say(f"score FAILED: {gid}")
                    else:
                        s_entry["score_run"], s_entry["result"] = sdir.name, "done"
                        cache_chain.append(sdir.name)
                        say(f"scored {gid} -> {sdir.name} ({secs:.0f}s)")
                    scores.append(s_entry)
                    rec["scores"] = scores
                    _write_json_atomic(res_path, rec)
        rec["scores"] = scores

        sources = [
            *(m["train_run"] for m in models),
            *(m["nll_run"] for m in models),
            *(g["gen_run"] for g in gens if g.get("gen_run")),
            *(s["score_run"] for s in scores if s.get("score_run")),
        ]
        if sources:
            runs.write_sources(folder, sources)
        failed_g = [g for g in gens if g.get("result") != "done"]
        failed_s = [s for s in scores if s.get("result") != "done"]
        if failed_g or failed_s or missing_gens:
            rec["error"] = (
                f"{len(failed_g)} gen failed, {len(missing_gens)} gen missing, "
                f"{len(failed_s)} score failed"
            )
            runs.set_status(folder, f"failed: {rec['error']}")
        else:
            runs.set_status(folder, runs.DONE)
    except BaseException as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        runs.set_status(folder, f"failed: {rec['error']}")
        raise
    finally:
        _ignore_stop_signals()
        _write_json_atomic(res_path, rec)
        txt = render_summary(rec)
        (folder / "a27_eval_summary.txt").write_text(txt, encoding="utf-8")
        print(txt, flush=True)
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, rec


def _on_stop_signal(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _on_stop_signal)
    p = argparse.ArgumentParser(
        prog="python -m vlsft.a27_eval", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--gpu", default="0", help="GPU index (sequential scoring avoids BUG-FIR-16)")
    p.add_argument("--main-t-from", default=None, help="Main Stage-T analysis ID (for pair cache)")
    p.add_argument("--main-v-from", default=None, help="Main Stage-V analysis ID (for pair cache)")
    p.add_argument("--score-from", default=None, help="Prior a27-evalt ID: score missing only")
    p.add_argument("--fill-from", default=None, help="Prior a27-evalt ID: run missing gen + score")
    p.add_argument("--no-score", action="store_true", help="Generate only, skip RadEval scoring")
    p.add_argument("--include-e5", action="store_true", help="Also generate/score e5 checkpoint")
    p.add_argument("--check-only", action="store_true", help="CPU config & key check only")
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)
    cfg = T.load_cfg(ARM, stage="ablation", pilot=False)
    check_ablation_keys(cfg, GEN_KEYS, "generation")
    if not a.no_score:
        check_ablation_keys(cfg, SCORE_KEYS, "scoring")
    if a.check_only:
        print(
            f"A27 eval config OK: views={cfg.get('data.views')}, "
            f"lr={cfg.get('optim.lr')}, seeds={cfg.get('seeds.main')}",
            flush=True,
        )
        return 0
    root = paths.resolve_server_root(cfg, a.server_root)
    folder, rec = eval_job(
        cfg,
        root,
        gpu=a.gpu,
        main_t_from=a.main_t_from,
        main_v_from=a.main_v_from,
        score_from=a.score_from,
        fill_from=a.fill_from,
        no_score=a.no_score,
        include_e5=a.include_e5,
    )
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 1 if rec.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
