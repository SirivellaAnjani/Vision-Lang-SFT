"""D-111 ceiling-hit read after a P7 stage (D-111 items 1-3, 7; D-112; spec M2 §2.8).

An analysis job (rule 27; ``analysis/<ID>/`` with ``SOURCES``). It reads one P7 result
(``analysis/<P7 ID>/p7_result.json``), takes its chosen LR, finds the finished seed-9000 and
seed-8000 training runs at that LR with their F5 jobs (``vlsft.p7.find_runs``), and calls M2's
rule through ``vlsft.stats.params.ceiling_check``: it fires iff, in both seeds, the lowest val
loss is at the final checkpoint and the interval of L(e4) - L(e5) lies above 0.

Outcomes (``ceiling_result.json``, printed in a box):
- ``fires`` / ``does_not_fire`` (exit 0). ``final`` is false while the P7 result was not final.
- ``needs_seed8000_run``: D-112, no finished seed-8000 run at the chosen LR; prints the launcher
  line for it (exit 2).

D-111 item 6 (the projected-finish fallback) is not computed here (m6 plan v2, audit
``research/m6_plan_audit.md``): the job prints its inputs, and the sum is done by hand only if
the rule fires.

    python -m vlsft.ceiling_read --p7 pilot-p7a1cos-20261126-101500
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vlsft import manifest, runs
from vlsft.config import Config
from vlsft.p7 import P7Error, _sha, build_runs, find_runs, flag_settings, groups_of
from vlsft.paths import LOCAL_ROOT
from vlsft.stats.ceiling import CeilingRun
from vlsft.stats.errors import StatsError
from vlsft.stats.params import ceiling_check

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("ceiling_read")
EXIT = {"fires": 0, "does_not_fire": 0, "needs_seed8000_run": 2}


class CeilingReadError(RuntimeError):
    """The P7 result or the runs don't make one clean D-111 read."""


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


def read_p7(folder: Path) -> dict[str, Any]:
    path = folder / "p7_result.json"
    if not path.is_file():
        raise CeilingReadError(f"{path} not found")
    if runs.read_status(folder) != runs.DONE:
        raise CeilingReadError(f"{folder.name} is not done ({runs.read_status(folder)})")
    res = json.loads(path.read_text(encoding="utf-8"))
    if res.get("outcome") != "decided" or res.get("chosen_lr") is None:
        raise CeilingReadError(
            f"{folder.name}: P7 outcome is {res.get('outcome')!r}; D-111 reads the chosen LR only"
        )
    return res


def pick(pairs: list[Any], lr: float) -> Any | None:
    hits = [p for p in pairs if float(p.lr) == float(lr)]
    return hits[0] if hits else None


def launch_line(arm: str, sched: str, seed: int, lr: float, root: Path) -> str:
    """The container line for D-112's run, in the house form (m3m4_server_commands.md l.37):
    our own uv env on local disk, never plain ``python`` (code/CLAUDE.md). GPU 0 by default."""
    r = root.as_posix()
    return (
        f"cd {r}/scratch && . {r}/env.sh && export PYTHONDONTWRITEBYTECODE=1 "
        f"UV_PROJECT_ENVIRONMENT={LOCAL_ROOT}/envs/train CUDA_VISIBLE_DEVICES=0 && "
        f"uv run --project {r}/code --locked python {r}/code/scripts/lrcheck_launch.py "
        f'--arm {arm} --sched {sched} --seed {seed} --lrs {lr:g}; echo "exit=$?"'
    )


def finish_inputs(pairs: Mapping[int, Any], cfg: Config) -> dict[str, Any]:
    """D-111 item 6's inputs for the hand sum: time of read, deadline, allowance, s/step."""
    out: dict[str, Any] = {
        "time_of_read_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "deadline_instant": cfg.get("lrcheck.deadline_instant"),
        "non_gpu_allowance_days": cfg.get("lrcheck.non_gpu_allowance_days"),
        "per_seed": {},
    }
    for seed, p in pairs.items():
        summ = json.loads((p.train / "train_summary.json").read_text(encoding="utf-8"))
        out["per_seed"][str(seed)] = {
            "train_run": p.train.name,
            "steps_per_epoch": p.meta["steps_per_epoch"],
            "max_steps": p.meta["max_steps"],
            "sec_per_step_median_after_3": summ.get("sec_per_step_median_after_3"),
            "sec_per_step_wall": summ.get("sec_per_step_wall"),
        }
    return out


def box(result: Mapping[str, Any]) -> str:
    lines = [
        f"D-111 ceiling read {result['arm']} {result['sched']} at LR {result['chosen_lr']:g}: "
        f"{result['outcome'].upper()}"
    ]
    if result["outcome"] == "needs_seed8000_run":
        lines.append(
            "  D-112: no finished seed-8000 run at the chosen LR. Run it, then re-run this:"
        )
        lines.append(f"  {result['launch_line']}")
    else:
        for seed, c in result["per_seed"].items():
            lo, hi = c["interval"]
            lines.append(
                f"  seed {seed}: best epoch {c['best_epoch']:g}; "
                f"(a) lowest at e{result['ceiling_epoch']:g} "
                f"{'yes' if c['a'] else 'no'}; (b) L(e{result['comparator_epoch']:g})-L(e"
                f"{result['ceiling_epoch']:g}) = {c['diff']:.4f} [{lo:.4f}, {hi:.4f}] "
                f"{'> 0' if c['b'] else 'not > 0'}{'; (a) without (b)' if c['a_without_b'] else ''}"
            )
        if result["outcome"] == "fires":
            lines.append("  FIRES: raise the ceiling 5 -> 8 for every arm (D-111 item 4),")
            lines.append("  unless the projected finish passes the deadline (item 6; hand sum).")
    if not result["final"]:
        lines.append("  NOT FINAL: the P7 result it reads is not final (open lrcheck keys, D-094)")
    width = max(len(x) for x in lines)
    border = "+" + "-" * (width + 2) + "+"
    return "\n".join([border, *[f"| {x.ljust(width)} |" for x in lines], border])


def ceiling_job(
    cfg: Config,
    root: Path,
    *,
    p7_id: str,
    split: Mapping[int, tuple[str, int]],
    split_sha: str,
    exclude: tuple[str, ...] = (),
) -> tuple[Path, dict[str, Any]]:
    p7_folder = root / "analysis" / p7_id
    p7 = read_p7(p7_folder)
    arm, sched, phase = p7["arm"], p7["sched"], p7["phase"]
    lr = float(p7["chosen_lr"])
    s_main, s_second = cfg.get("seeds.pilot")[1], cfg.get("seeds.pilot")[0]  # 9000, 8000 (D-087)
    found = {}
    for seed in (s_main, s_second):
        try:
            pairs, _ = find_runs(
                root / "runs", arm=arm, sched=sched, seed=seed, phase=phase, exclude=exclude
            )
        except P7Error as e:
            if seed == s_second and "no finished training runs" in str(e):
                pairs = []
            else:
                raise
        found[seed] = pick(pairs, lr)
    if found[s_main] is None:
        raise CeilingReadError(f"no finished seed-{s_main} run at the chosen LR {lr:g}")
    v_uids = [u for u, (s, _) in split.items() if s == "V"]
    analysis_id = runs.build_analysis_id(phase=phase, what=f"ceil{arm.lower()}{sched[:3]}")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        read = [p for p in found.values() if p is not None]
        inputs = {
            "split/SHA256SUMS": split_sha,
            f"{p7_id}/p7_result.json": _sha(p7_folder / "p7_result.json"),
        }
        inputs |= {f"{p.nll.name}/nll.csv": _sha(p.nll / "nll.csv") for p in read}
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="bootstrap stream bootstrap/ceiling_hit_e5_vs_e4 (D-158)",
        )
        runs.write_sources(
            folder, [p7_id] + [p.train.name for p in read] + [p.nll.name for p in read]
        )
        result: dict[str, Any] = {
            "check": "ceiling_read",
            "analysis_id": analysis_id,
            "p7": p7_id,
            "arm": arm,
            "sched": sched,
            "phase": phase,
            "chosen_lr": lr,
            "final": bool(p7.get("final")),
        }
        if found[s_second] is None:
            result |= {
                "outcome": "needs_seed8000_run",
                "launch_line": launch_line(arm, sched, s_second, lr, root),
            }
        else:
            ceiling_runs, ceiling_epoch, uids = {}, None, None
            for seed, p in found.items():
                lr_runs, uids_s, _, _ = build_runs([p], v_uids, flag_settings(cfg))
                r = lr_runs[0]
                ep = float(p.meta["max_steps"]) / float(p.meta["steps_per_epoch"])
                if ceiling_epoch is None:
                    ceiling_epoch, uids = ep, uids_s
                elif ep != ceiling_epoch or uids_s != uids:
                    raise CeilingReadError("the two seeds differ in run length or V cases")
                ceiling_runs[seed] = CeilingRun(epochs=r.epochs, nll=r.nll, tok=r.tok)
            assert uids is not None and ceiling_epoch is not None
            res = ceiling_check(
                cfg,
                ceiling_runs,
                ceiling_epoch=ceiling_epoch,
                group_ids=[split[u][1] for u in uids],
                case_ids=uids,
            )
            result |= {
                "outcome": "fires" if res.fires else "does_not_fire",
                "ceiling_epoch": ceiling_epoch,
                "comparator_epoch": ceiling_epoch - 1.0,
                "n_val_cases": len(uids),
                "resample_unit": cfg.get("ceiling_hit.resample_unit"),
                "per_seed": {
                    str(s): {
                        "train_run": found[s].train.name,
                        "best_epoch": c.best_epoch,
                        "a": c.a,
                        "b": c.b,
                        "diff": c.diff,
                        "interval": list(c.interval),
                        "report_interval": list(c.report_interval) if c.report_interval else None,
                        "a_without_b": c.a_without_b,
                    }
                    for s, c in res.per_seed.items()
                },
                "item6_inputs": finish_inputs(found, cfg),
            }
        (folder / "ceiling_result.json").write_text(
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
    p = argparse.ArgumentParser(
        prog="python -m vlsft.ceiling_read", description=__doc__.splitlines()[0]
    )
    p.add_argument("--p7", required=True, help="the P7 analysis ID (analysis/<ID>/p7_result.json)")
    p.add_argument("--exclude", nargs="*", default=[], help="run IDs to leave out (duplicates)")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.train import load_cfg

    try:
        root = a.server_root or Path(load_cfg("Bt").get("paths.server_root"))  # same in every arm
        cfg = load_cfg(read_p7(root / "analysis" / a.p7)["arm"])
        split_folder = M.frozen_split(cfg, root)
        _, result = ceiling_job(
            cfg,
            root,
            p7_id=a.p7,
            split=groups_of(split_folder),
            split_sha=cfg.get("frozen.split")["sha256"],
            exclude=tuple(a.exclude),
        )
    except (CeilingReadError, P7Error, StatsError, FileNotFoundError) as e:
        print(f"CEILING READ STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return EXIT[result["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
