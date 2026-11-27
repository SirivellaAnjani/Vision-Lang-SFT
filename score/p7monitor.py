"""Official P7 monitor scoring and readouts (track ``bt-monitor-score``; guide §2.6, D-031/D-210).

Runs in ``envs/score`` from the repo checkout, CPU only (ROUGE-L needs no card):
``UV_PROJECT_ENVIRONMENT=/opt/dlproject/envs/score CUDA_VISIBLE_DEVICES="" uv run --project score
python score/p7monitor.py --stage pilot --pilot all --expect-runs 10``.

Modes (each stage its own job folder, rule 27; logic in ``vlsft.p7monitor``):
- ``score``: RadEval ROUGE-L of every D-113 monitor generation of ``--gen-arm`` (default Bt)
  against the frozen ``references.jsonl``, both text forms -> ``runs/<score run>/``;
- ``analyse --scores <score run ID>``: guide §2.6 and the D-031 shadow check ->
  ``analysis/<phase>-p7monitor-<stamp>/`` (no RadEval import; re-run alone if it fails);
- ``all``: ``score`` then ``analyse`` on it.

Like ``score/score.py``, our code is not installed in ``envs/score``: ``<repo>/src`` and
``<repo>/score`` go on ``sys.path``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "score", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vlsft_score import load  # noqa: E402
from vlsft_score.text import TEXT_RULES_VERSION, scored_text  # noqa: E402

from vlsft import frozen, manifest, runs  # noqa: E402
from vlsft import p7monitor as pm  # noqa: E402
from vlsft.config import Config, load_config  # noqa: E402
from vlsft.data.labels import is_normal  # noqa: E402

SCORE_HEADER = "score_header.json"
REF_HASHES = "reference_sha256.csv"
DETERMINISM = "ROUGE-L F1 (RadEval rouge, rouge-score 0.1.2): deterministic, no model, no card"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="p7monitor.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--base", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--arm", type=Path, default=REPO / "configs" / "arms" / "Bt.yaml")
    p.add_argument("--stage", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--phase", help="run-ID phase (default: the stage)")
    p.add_argument("--root", type=Path, help="server root (default: paths.server_root)")
    p.add_argument("--gen-arm", default="Bt", help="arm whose monitor generations are scored")
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("score")
    s.add_argument("--expect-runs", type=int, default=None)
    a = sub.add_parser("analyse")
    a.add_argument("--scores", required=True, help="a finished monitor score run ID")
    a.add_argument("--copy", default=None, help="a finished monitor copy run ID (optional)")
    b = sub.add_parser("all")
    b.add_argument("--expect-runs", type=int, default=None)
    b.add_argument("--copy", default=None, help="a finished monitor copy run ID (optional)")
    return p.parse_args(argv)


def references(cfg: Config, root: Path) -> tuple[dict[str, dict[str, Any]], Path]:
    folder = frozen.load_frozen(
        root / "data" / "processed",
        cfg.get("scoring.references.name"),
        int(cfg.get("scoring.references.version")),
        cfg.get("scoring.references.sha256"),
    )
    return load.read_references(folder), folder / load.REFERENCES_FILE


def _check_radeval(cfg: Config, installed: dict[str, Any]) -> None:
    commit = installed.get("commit")
    if commit is not None and commit != cfg.get("scoring.radeval.commit"):
        raise pm.MonitorError(f"installed RadEval {commit} != scoring.radeval.commit")


def run_score(args: argparse.Namespace, cfg: Config, root: Path) -> str:
    from vlsft_score import radeval_run
    from vlsft_score.job import score_run_id

    refs, ref_file = references(cfg, root)
    runs_dir = root / "runs"
    phase = args.phase or args.stage
    found, skipped = pm.find_monitor_runs(runs_dir, phase=phase, arm=args.gen_arm)
    cases = pm.check_monitor_grid(runs_dir, found, expect_runs=args.expect_runs)
    for c in cases:
        if c not in refs or refs[c]["slice"] != "V":
            raise pm.MonitorError(f"monitor case {c} is not a V case in {ref_file}")
    forms = list(cfg.get("scoring.forms")["forms"])
    installed = radeval_run.radeval_version()
    _check_radeval(cfg, installed)
    keys = [(t, s, c) for t in sorted(found) for s in found[t].steps for c in cases]
    evaluator = radeval_run.load_rouge()
    rows = []
    for form in forms:
        hyps = [scored_text(found[t].outputs[s][c], form) for t, s, c in keys]
        rs = [scored_text(refs[c]["impression"], form) for _, _, c in keys]
        vals = radeval_run.rouge_l(evaluator, rs, hyps)
        rows += [
            {
                "gen_run": found[t].gen_runs[s],
                "train_run": t,
                "step": s,
                "case_id": c,
                "form": form,
                "rougeL_f1": v,
            }
            for (t, s, c), v in zip(keys, vals, strict=True)
        ]
    run_id = score_run_id(
        phase=phase, arms=[args.gen_arm], seed=None, variant="monitor", cfg6=cfg.cfg6()
    )
    folder = runs.create_job_folder(runs_dir, run_id)
    try:
        inputs = {"references.jsonl": frozen.sha256_file(ref_file)}
        for t in sorted(found):
            for s in found[t].steps:
                g = found[t].gen_runs[s]
                inputs[f"gen/{g}/{pm.GEN_FILE}"] = frozen.sha256_file(runs_dir / g / pm.GEN_FILE)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism=DETERMINISM,
            parent_run=",".join(sorted(found)),
        )
        runs.write_sources(
            folder, [found[t].gen_runs[s] for t in sorted(found) for s in found[t].steps]
        )
        pm.write_scores(folder / pm.SCORES_FILE, rows)
        with (folder / REF_HASHES).open("x", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["case_id", "group_id", "sha256_impression_as_published"])
            for c in cases:
                w.writerow([c, refs[c]["group_id"], pm.sha256_text(refs[c]["impression"])])
        header = {
            "radeval": installed,
            "metric": "rougeL (F-measure), RadEval metrics=['rouge']",
            "text_rules": TEXT_RULES_VERSION,
            "forms": forms,
            "primary_form": pm.PRIMARY_FORM,
            "gen_arm": args.gen_arm,
            "monitor_runs": {
                t: {str(s): found[t].gen_runs[s] for s in found[t].steps} for t in sorted(found)
            },
            "cases": cases,
            "skipped_non_monitor_folders": skipped,
            "n_pairs_per_form": len(keys),
        }
        (folder / SCORE_HEADER).write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
    print(
        f"score run done: {run_id} ({len(rows)} rows; skipped {len(skipped)} non-monitor folders)"
    )
    return run_id


def run_analyse(
    args: argparse.Namespace, cfg: Config, root: Path, score_run: str, copy_run: str | None
) -> Path:
    from vlsft.seeds import stream

    runs_dir = root / "runs"
    sfolder = runs_dir / score_run
    if runs.read_status(sfolder) != runs.DONE:
        raise pm.MonitorError(f"{score_run} is not a finished score run")
    header = json.loads((sfolder / SCORE_HEADER).read_text(encoding="utf-8"))
    scores = pm.read_scores(sfolder / pm.SCORES_FILE)
    refs, ref_file = references(cfg, root)
    phase = args.phase or args.stage
    found, _ = pm.find_monitor_runs(runs_dir, phase=phase, arm=header["gen_arm"])
    want = header["monitor_runs"]
    got = {t: {str(s): found[t].gen_runs[s] for s in found[t].steps} for t in found if t in want}
    if got != want:
        raise pm.MonitorError("the monitor runs on disk differ from those the score run scored")
    cases = header["cases"]
    copy = ref_copy = None
    if copy_run:
        cheader, copy, ref_copy = pm.read_copy(runs_dir / copy_run)
        if cheader["monitor_runs"] != want or cheader["cases"] != cases:
            raise pm.MonitorError(
                f"{copy_run} measured other monitor runs or cases than {score_run}"
            )
    v_uids, v_groups = pm.v_cases(refs)
    mon_groups = [str(refs[c]["group_id"]) for c in cases]
    ref_imp = {c: refs[c]["impression"] for c in cases}
    rng_extra = stream(cfg, "bootstrap", "p7_monitor")
    readouts = []
    nll_inputs: dict[str, str] = {}
    for t in sorted(want):
        curves = pm.load_curves(runs_dir, t, v_uids)
        nll_inputs[f"{curves.nll_run}/nll.csv"] = frozen.sha256_file(
            runs_dir / curves.nll_run / "nll.csv"
        )
        r = pm.readout_one(
            cfg,
            curves,
            found[t],
            scores,
            monitor_cases=cases,
            monitor_groups=mon_groups,
            v_groups=v_groups,
            v_uids=v_uids,
            forms=header["forms"],
            refs=ref_imp,
            copy=copy,
            rng_extra=rng_extra,
        )
        readouts.append(r)
    st = pm.strata(cases, ref_imp, mon_groups)
    groups_line = {
        "monitor": len(set(mon_groups)),
        **{f"{s.name}_cases": len(s.idx) for s in st[1:]},
        **{f"{s.name}_groups": s.n_groups for s in st[1:]},
        "mixed_label_groups": pm.mixed_groups(cases, ref_imp, mon_groups),
        "label_raw_vs_normalised_disagreements": sum(
            is_normal(ref_imp[c]) != is_normal(pm.model_input_text(ref_imp[c])) for c in cases
        ),
        "val_cases": len(v_uids),
        "val_groups": len(set(v_groups)),
    }
    analysis_id = runs.build_analysis_id(phase=phase, what="p7monitor")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256={
                f"{score_run}/{pm.SCORES_FILE}": frozen.sha256_file(sfolder / pm.SCORES_FILE),
                "references.jsonl": frozen.sha256_file(ref_file),
                **nll_inputs,
                **(
                    {
                        f"{copy_run}/{pm.COPY_FILE}": frozen.sha256_file(
                            runs_dir / copy_run / pm.COPY_FILE
                        )
                    }
                    if copy_run
                    else {}
                ),
            },
            determinism="bootstrap streams bootstrap/shadow_check and bootstrap/p7_monitor (D-158)",
        )
        runs.write_sources(
            folder,
            [score_run, *([copy_run] if copy_run else []), *sorted(want)]
            + [k.split("/")[0] for k in nll_inputs],
        )
        res = {
            "check": "p7_monitor_readouts",
            "analysis_id": analysis_id,
            "score_run": score_run,
            "copy_run": copy_run,
            "definitions": pm.DEFINITIONS,
            "code": runs.code_head(REPO),
            "radeval": (header["radeval"] or {}).get("commit"),
            "n_runs": len(readouts),
            "n_checkpoints": len(readouts[0].epochs),
            "n_monitor_cases": len(cases),
            "groups": groups_line,
            "reference": reference_values(cases, ref_imp, ref_copy),
            "shadow_settings": {
                "patience": cfg.get("shadow.patience"),
                "threshold": cfg.get("shadow.threshold"),
                "metrics": cfg.get("shadow.monitor_metrics"),
                "monitor_resamples": cfg.get("shadow.monitor_resamples"),
                "loss_gap_resamples": cfg.get("shadow.loss_gap_resamples"),
                "ci_level": cfg.get("shadow.ci_level"),
                "monitor_unit": cfg.get("shadow.monitor_resample_unit"),
                "loss_gap_unit": cfg.get("lrcheck.resample_unit"),
            },
            "runs": [pm.readout_json(r) for r in readouts],
        }
        (folder / "p7_monitor.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        text = pm.report_md(res)
        (folder / "p7_monitor_report.md").write_text(text, encoding="utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
    print(text)
    print(f"analysis done: {analysis_id}")
    return folder


def reference_values(
    cases: list[str], refs: dict[str, str], ref_copy: dict[str, tuple[float, float, int]] | None
) -> dict[str, Any]:
    """The references' own values on the monitor cases (the anchors, research v2 §1.2-§1.3)."""
    import numpy as np

    flags = [pm.template_flag(refs[c]) for c in cases]
    out: dict[str, Any] = {
        "template": {
            "all": float(np.mean(flags)),
            "normal": 1.0,  # by construction: the strata use the same rule on the reference
            "abnormal": 0.0,
        }
    }
    if ref_copy is not None:
        out["copy"] = {
            "coverage_mean": float(np.nanmean([ref_copy[c][0] for c in cases])),
            "density_mean": float(np.nanmean([ref_copy[c][1] for c in cases])),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.base, args.arm, stage=args.stage, pilot=args.pilot)
    root = args.root or Path(cfg.get("paths.server_root"))
    try:
        if args.mode == "score":
            run_score(args, cfg, root)
        elif args.mode == "analyse":
            run_analyse(args, cfg, root, args.scores, args.copy)
        else:
            run_analyse(args, cfg, root, run_score(args, cfg, root), args.copy)
    except pm.MonitorError as e:
        print(f"P7 MONITOR STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
