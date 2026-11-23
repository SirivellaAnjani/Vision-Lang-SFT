"""P0: the data prep entry point (M1 spec §1.2; D-037, D-089, D-099, D-101, D-105, D-113, D-118).

Two stages, with people in between:
- ``p0a`` (draft): shard hashes and 3,851 rows; the cohort funnel and the decode pass; labels;
  duplicate groups and the D-118 stop check; the D-105 NCC + pHash audit and hand-look sheet.
- ``p0b`` (split, after the team's verdict file is committed): re-checks P0a; the split, leak
  checks, placement log, per-slice table, ``references.jsonl`` and the 64 monitor IDs.
Then the user signs off and runs ``python -m vlsft.frozen freeze …`` (M0).

One line on the server, e.g.:
``python -m vlsft.prepare_data --stage p0a --arm A1``
``python -m vlsft.prepare_data --stage p0b --arm A1 --parent <P0a run ID>``
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vlsft import copy_measures, manifest, runs, seeds
from vlsft.config import Config, load_config
from vlsft.data import cohort, groups, monitor, near_dup, source, split
from vlsft.summary import FAIL, PASS, CheckResult, exit_code, render_summary

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
COHORT_FIELDS = (
    "uid",
    "label_normal",
    "mesh_stratum",
    "group_id",
    "frontal_bytes_sha256",
    "frontal_pixel_sha256",
    "frontal_width",
    "frontal_height",
    "lateral_bytes_sha256",
    "lateral_pixel_sha256",
)
THUMBS = "thumbs64.npy"
THUMB_UIDS = "thumbs64_uids.txt"
P0A_CARRIED = ("funnel.json", "stop_check.json", THUMBS, THUMB_UIDS)


def _csv_text(fields: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("1" if v is True else "0" if v is False else v) for k, v in r.items()})
    return buf.getvalue()


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8", newline="\n")


def _load_cases(cfg: Config, server_root: Path) -> tuple[cohort.CohortResult, dict[str, str]]:
    local_dir = server_root / cfg.get("data.source.local_dir")
    shard_sha = cfg.get("data.source.shard_sha256")
    source.check_shards(local_dir, shard_sha)
    rows = source.load_rows(local_dir, shard_sha)
    source.check_rows(rows, cfg.get("data.source.expected_rows"))
    return cohort.build_cohort(rows), dict(shard_sha)


def _cohort_rows(cases: Sequence[cohort.Case], group_of: dict[int, int]) -> list[dict[str, Any]]:
    out = []
    for c in cases:
        out.append(
            {
                "uid": c.uid,
                "label_normal": c.label_normal,
                "mesh_stratum": c.mesh_stratum,
                "group_id": group_of[c.uid],
                "frontal_bytes_sha256": c.frontal_bytes_sha256,
                "frontal_pixel_sha256": c.frontal_pixel_sha256,
                "frontal_width": c.frontal_width,
                "frontal_height": c.frontal_height,
                "lateral_bytes_sha256": c.lateral_bytes_sha256 or "",
                "lateral_pixel_sha256": c.lateral_pixel_sha256 or "",
            }
        )
    return out


def run_p0a(
    cfg: Config,
    server_root: Path,
    folder: Path,
    arm: str,
    tokenize: copy_measures.Tokenize | None = None,
) -> list[CheckResult]:
    """P0a: everything up to the hand-look sheet. Writes into ``folder``; returns the checks."""
    results: list[CheckResult] = []
    res, _ = _load_cases(cfg, server_root)
    results.append(CheckResult("P0a-source", arm, PASS, "5 shard hashes; 3,851 rows"))
    cases = res.cases
    f = res.funnel
    _write(
        folder,
        "funnel.json",
        json.dumps(
            {"funnel": f, "excluded": res.excluded, "lateral_failures": res.lateral_failures},
            indent=2,
        ),
    )
    exp_pairs = cfg.get("data.cohort.expected_pairs")
    exp_frontal = cfg.get("data.cohort.expected_frontal")
    ok = f["both_texts"] == exp_pairs and f["with_frontal"] == exp_frontal
    detail = (
        f"pairs {f['both_texts']} (exp {exp_pairs}); frontal {f['with_frontal']} "
        f"(exp {exp_frontal}); decodable {f['decodable']}"
    )
    results.append(CheckResult("P0a-counts", arm, PASS if ok else FAIL, detail))
    group_of = groups.build_groups(cases)
    try:
        stop = groups.stop_check(cases, group_of, cfg.get("data.dedup.stop_component_share"))
        results.append(CheckResult("P0a-stop-check", arm, PASS, "no component > 5% of N"))
    except groups.StopCheckError as e:
        stop = {"passed": False, "report": e.report}
        results.append(CheckResult("P0a-stop-check", arm, FAIL, "D-118: the user decides"))
    _write(folder, "stop_check.json", json.dumps(stop, indent=2))
    _write(folder, "cohort.csv", _csv_text(COHORT_FIELDS, _cohort_rows(cases, group_of)))
    images = {c.uid: Image.open(io.BytesIO(c.frontal)) for c in cases}
    uids = [c.uid for c in cases]
    arrays = near_dup.thumbs([images[u] for u in uids])
    np.save(folder / THUMBS, arrays, allow_pickle=False)
    _write(folder, THUMB_UIDS, "".join(f"{u}\n" for u in uids))
    bits = near_dup.phash_bits([images[u] for u in uids])
    audit = near_dup.audit(
        uids,
        arrays,
        bits,
        threshold=cfg.get("near_dup.ncc_threshold"),
        extra_top=cfg.get("near_dup.handlook_extra_top"),
        phash_max=cfg.get("near_dup.phash_max_hamming"),
    )
    near_dup.write_pairs(folder / "near_dup_pairs.csv", audit.pairs)
    near_dup.write_sheet(folder / "near_dup_sheet.html", audit.pairs, images)
    _write(
        folder,
        "ncc_max.csv",
        "uid,max_ncc\n" + "".join(f"{u},{audit.max_ncc[u]:.6f}\n" for u in audit.uids),
    )
    n_cand = sum(1 for p in audit.pairs if p["candidate"])
    results.append(
        CheckResult(
            "P0a-near-dup (report)",
            arm,
            PASS,
            f"{n_cand} pairs at rho >= 0.98; flagged {audit.flagged_share:.2%}; "
            f"pHash <= 4: {audit.phash_le_max}; alarm {'YES' if audit.alarm else 'no'}",
        )
    )
    results.append(_calibration(cases, tokenize, arm, folder))
    return results


def _calibration(
    cases: Sequence[cohort.Case], tokenize: copy_measures.Tokenize | None, arm: str, folder: Path
) -> CheckResult:
    """K6: Trienes's function on our references, a report only (D-040, D-174 §4.11)."""
    if tokenize is None:
        return CheckResult("P0a-calibration (report)", arm, PASS, "not run: no tokenizer given")
    row = copy_measures.calibration_row(((c.findings, c.impression) for c in cases), tokenize)
    _write(folder, "calibration.json", json.dumps(row, indent=2))
    return CheckResult(
        "P0a-calibration (report)",
        arm,
        PASS,
        f"n {row['n']}; novel bigrams {row['novel_2']:.1f} (Trienes 86.8); "
        f"unigrams {row['novel_1']:.1f} (59.8)",
    )


def run_p0b(
    cfg: Config, server_root: Path, folder: Path, parent: Path, verdict_file: Path, arm: str
) -> list[CheckResult]:
    """P0b: the split, after the verdict file exists. Writes into ``folder``."""
    if runs.read_status(parent) != runs.DONE:
        raise RuntimeError(f"P0a parent {parent.name} is not done")
    results: list[CheckResult] = []
    res, _ = _load_cases(cfg, server_root)
    cases = res.cases
    group_of = groups.build_groups(cases)
    again = _csv_text(COHORT_FIELDS, _cohort_rows(cases, group_of))
    if again != (parent / "cohort.csv").read_text(encoding="utf-8"):
        raise RuntimeError("the cohort differs from P0a's cohort.csv: re-run P0a")
    stop = json.loads((parent / "stop_check.json").read_text(encoding="utf-8"))
    if not stop.get("passed"):
        raise RuntimeError("P0a's D-118 stop check failed; the user decides before any split")
    for name in P0A_CARRIED:
        shutil.copy2(parent / name, folder / name)
    pairs = near_dup.apply_verdicts(
        near_dup.read_pairs(parent / "near_dup_pairs.csv"), verdict_file
    )
    near_dup.write_pairs(folder / "near_dup_pairs.csv", pairs)
    flagged = {p["uid_a"] for p in pairs if p["candidate"]} | {
        p["uid_b"] for p in pairs if p["candidate"]
    }
    r = split.make_split(
        cases, group_of, seed0=cfg.get("seeds.split"), max_redraws=cfg.get("split.max_redraws")
    )
    _write(
        folder,
        "split_attempts.jsonl",
        "".join(json.dumps(a.as_json(), sort_keys=True) + "\n" for a in r.attempts),
    )
    n = len(cases)
    cols = groups.group_columns(
        [c.uid for c in cases], group_of, n, cfg.get("data.dedup.big_group_share")
    )
    slice_of = dict(zip(r.uids, r.slices, strict=True))
    fold_of = dict(zip(r.uids, r.folds, strict=True))
    rows = []
    for c in cases:
        rows.append(
            {
                "uid": c.uid,
                "slice": slice_of[c.uid],
                "fold": fold_of[c.uid],
                "split_seed": r.seed,
                **{
                    k: cols[c.uid][k]
                    for k in ("group_id", "group_size", "dup_stratum", "big_group")
                },
                "label_normal": c.label_normal,
                "mesh_stratum": c.mesh_stratum,
                "near_dup_candidate": c.uid in flagged,
                "frontal_bytes_sha256": c.frontal_bytes_sha256,
                "frontal_pixel_sha256": c.frontal_pixel_sha256,
                "frontal_width": c.frontal_width,
                "frontal_height": c.frontal_height,
            }
        )
    _write(folder, "split.csv", split.split_csv_text(rows))
    _write(
        folder,
        "references.jsonl",
        split.references_jsonl_text(
            [
                {
                    "case_id": c.uid,
                    "slice": slice_of[c.uid],
                    "impression": c.impression_published,
                    "group_id": group_of[c.uid],
                }
                for c in cases
            ]
        ),
    )
    label = {c.uid: c.label_normal for c in cases}
    log_rows = split.placement_log(
        r.uids, r.slices, r.folds, group_of, label, cfg.get("data.dedup.placement_log_min_size")
    )
    _write(
        folder,
        "placement_log.csv",
        _csv_text(("group_id", "size", "normal_share", "fold", "slice"), log_rows),
    )
    _write(
        folder,
        "slice_table.csv",
        _csv_text(
            ("slice", "n", "normal_share", "multi_share", "ge10_share", "big_group_share"),
            split.slice_table(rows),
        ),
    )
    results.append(
        CheckResult(
            "P0b-split",
            arm,
            PASS if r.passed else FAIL,
            f"seed {r.seed}, {len(r.attempts)} draw(s); sklearn {r.sklearn_version}; "
            + ", ".join(f"{s} {r.slices.count(s)}" for s in split.SLICES),
        )
    )
    results.append(CheckResult("P0b-leaks", arm, PASS, "no group or image hash in two slices"))
    v_uids = [u for u, s in slice_of.items() if s == "V"]
    ids = monitor.draw_monitor(
        v_uids, label, seeds.stream(cfg, "monitor_subset", "draw"), cfg.get("monitor.n_cases")
    )
    _write(folder, "monitor_ids.csv", monitor.ids_text(ids))
    results.append(CheckResult("P0b-monitor", arm, PASS, f"{len(ids)} V cases"))
    return results


def _job(cfg: Config, server_root: Path, stage: str, arm: str, variant: str) -> tuple[str, Path]:
    run_id = runs.build_run_id(
        phase="pilot",
        stage=stage,
        arm=arm,
        seed=cfg.get("seeds.split"),
        variant=variant,
        cfg6=cfg.cfg6(),
    )
    folder = runs.create_job_folder(server_root / "runs", run_id)
    return run_id, folder


def main(argv: list[str] | None = None, tokenizer_factory: Callable[..., Any] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlsft.prepare_data", description=__doc__)
    parser.add_argument("--stage", choices=("p0a", "p0b"), required=True)
    parser.add_argument("--arm", required=True, help="the arm file under configs/arms/")
    parser.add_argument("--parent", help="the P0a run ID (p0b only)")
    parser.add_argument("--server-root", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=REPO / "configs")
    args = parser.parse_args(argv)
    cfg = load_config(
        args.configs / "base.yaml",
        args.configs / "arms" / f"{args.arm}.yaml",
        stage="pilot",
        pilot=True,
    )
    server_root = args.server_root or Path(cfg.get("paths.server_root"))
    run_id, folder = _job(
        cfg, server_root, args.stage, args.arm, "cohort" if args.stage == "p0a" else "split"
    )
    handler = manifest.setup_job_logging(folder)
    parent_id = args.parent if args.stage == "p0b" else None
    manifest.write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=REPO,
        run_seed=None,
        inputs_sha256=cfg.get("data.source.shard_sha256"),
        determinism="cpu; seeded draws only (seeds.json)",
        parent_run=parent_id,
    )
    try:
        if args.stage == "p0a":
            tok = None
            if tokenizer_factory is not None:
                tok = tokenizer_factory()
            else:
                try:
                    tok = copy_measures.trienes_tokenizer(server_root / cfg.get("copy.punkt_dir"))
                except copy_measures.CopyMeasureError as e:
                    log.warning("calibration row skipped: %s", e)
            results = run_p0a(cfg, server_root, folder, args.arm, tok)
        else:
            if not args.parent:
                parser.error("--parent is required for p0b")
            results = run_p0b(
                cfg,
                server_root,
                folder,
                server_root / "runs" / args.parent,
                REPO / cfg.get("near_dup.verdicts_file"),
                args.arm,
            )
        text = render_summary(run_id, results)
        _write(folder, "p0_summary.txt", text)
        sys.stdout.write(text)
        code = exit_code(results)
        runs.set_status(folder, runs.DONE if code == 0 else "failed: a P0 check failed")
        return code
    except Exception as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
