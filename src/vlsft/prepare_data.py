"""P0: the data prep entry point (M1 spec §1.2; D-037, D-089, D-099, D-101, D-105, D-113, D-118).

Two stages, with people in between:
- ``p0a`` (draft): shard hashes and 3,851 rows; the cohort funnel and the decode pass; labels;
  duplicate groups and the D-118 stop check; the D-105 NCC + pHash audit and hand-look sheet.
- ``p0b`` (split, after the team's verdict file is committed): re-checks P0a; the split, leak
  checks, placement log, per-slice table, ``references.jsonl`` and the 64 monitor IDs.
Then the user signs off and runs ``python -m vlsft.frozen freeze --preset split …`` (M0).

P0 runs once for both arms (one shared split, D-089 item 8): its run IDs carry the arm label
``all``; the config is read through the A1 arm file (P0 reads no arm-specific key).

One line on the server, e.g.:
``python -m vlsft.prepare_data --stage p0a``
``python -m vlsft.prepare_data --stage p0b --parent <P0a run ID>``

If P0a reports a count FAIL or the D-118 stop check fails, the user decides; the route is a
config change (with its decision) and a new P0a run (S4 review m-15).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vlsft import copy_measures, frozen, manifest, prompts, runs, seeds
from vlsft.config import Config, load_config, pilot_banner
from vlsft.data import cohort, groups, monitor, near_dup, source, split
from vlsft.data.text import is_empty_text, model_input_text
from vlsft.m1_config import check_m1_config
from vlsft.summary import FAIL, FALLBACK, NOT_RUN, PASS, CheckResult, exit_code, render_summary

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
P0_ARM = "all"  # the run-ID arm label for the shared P0 (S4 review m-13)
CONFIG_ARM = "A1"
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
P0A_CARRIED = (
    "funnel.json",
    "stop_check.json",
    "near_dup_summary.json",
    THUMBS,
    THUMB_UIDS,
)
P0A_SUMS = "P0A_SHA256SUMS"
STOP_SAMPLES = "stop_check_samples.json"  # report text: server only (scripts/push_results.sh)


def _csv_text(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("1" if v is True else "0" if v is False else v) for k, v in r.items()})
    return buf.getvalue()


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(cfg: Config, server_root: Path) -> tuple[list[dict[str, Any]], cohort.CohortResult]:
    local_dir = server_root / cfg.get("data.source.local_dir")
    shard_sha = cfg.get("data.source.shard_sha256")
    source.check_shards(local_dir, shard_sha)
    rows = source.load_rows(local_dir, shard_sha)
    source.check_rows(rows, cfg.get("data.source.expected_rows"))
    return rows, cohort.build_cohort(rows)


def _cohort_rows(cases: Sequence[cohort.Case], group_of: Mapping[int, int]) -> list[dict[str, Any]]:
    return [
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
        for c in cases
    ]


def _sanity_prints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D-104's whitespace-changed count and L4's MeSH values, for the P0 sign-off (S4 m-6)."""
    changed = sum(
        1
        for r in rows
        if not is_empty_text(r.get("findings")) and model_input_text(r["findings"]) != r["findings"]
    )
    mesh = Counter(
        (r.get("MeSH") or "").strip()
        for r in rows
        if "normal" in (r.get("MeSH") or "").lower() or "indexing" in (r.get("MeSH") or "").lower()
    )
    return {"findings_changed_by_whitespace": changed, "mesh_values_normal_or_indexing": dict(mesh)}


def run_p0a(
    cfg: Config,
    server_root: Path,
    folder: Path,
    arm: str = P0_ARM,
    tokenize: copy_measures.Tokenize | None = None,
    spacy_check: Callable[[Sequence[str]], dict[str, Any]] | None = None,
) -> list[CheckResult]:
    """P0a: everything up to the hand-look sheet. Writes into ``folder``; returns the checks."""
    check_m1_config(cfg)
    results: list[CheckResult] = []
    rows, res = _load(cfg, server_root)
    results.append(CheckResult("P0a-source", arm, PASS, "shard hashes; row count; distinct uids"))
    cases = res.cases
    f = res.funnel
    sanity = _sanity_prints(rows)
    _write(
        folder,
        "funnel.json",
        json.dumps(
            {
                "funnel": f,
                "excluded": res.excluded,
                "lateral_failures": res.lateral_failures,
                **sanity,
            },
            indent=2,
        ),
    )
    exp_pairs = cfg.get("data.cohort.expected_pairs")
    exp_frontal = cfg.get("data.cohort.expected_frontal")
    ok = f["both_texts"] == exp_pairs and f["with_frontal"] == exp_frontal
    detail = (
        f"pairs {f['both_texts']} (exp {exp_pairs}); frontal {f['with_frontal']} "
        f"(exp {exp_frontal}); decodable {f['decodable']}; "
        f"whitespace-changed findings {sanity['findings_changed_by_whitespace']} (D-104: 2)"
    )
    results.append(CheckResult("P0a-counts", arm, PASS if ok else FAIL, detail))
    results.append(
        CheckResult(
            "P0a-mesh-values (report)",
            arm,
            PASS,
            json.dumps(sanity["mesh_values_normal_or_indexing"]),
        )
    )
    results.append(_row_check(cases, arm))
    group_of = groups.build_groups(cases)
    try:
        stop = groups.stop_check(cases, group_of, cfg.get("data.dedup.stop_component_share"))
        results.append(CheckResult("P0a-stop-check", arm, PASS, "no component > 5% of N"))
    except groups.StopCheckError as e:
        # Report text stays on the server (D-143 P-5): stop_check.json may go to the results
        # repo, the sample findings go to their own file, which push_results.sh never pushes.
        stop = {
            "passed": False,
            "report": [{k: v for k, v in r.items() if k != "sample_findings"} for r in e.report],
        }
        samples = [
            {"group_id": r["group_id"], "sample_findings": r["sample_findings"]} for r in e.report
        ]
        _write(folder, STOP_SAMPLES, json.dumps(samples, indent=2))
        sizes_txt = "; ".join(f"group {r['group_id']} size {r['size']}" for r in e.report)
        results.append(
            CheckResult("P0a-stop-check", arm, FAIL, f"D-118: the user decides ({sizes_txt})")
        )
    _write(folder, "stop_check.json", json.dumps(stop, indent=2))
    _write(folder, "cohort.csv", _csv_text(COHORT_FIELDS, _cohort_rows(cases, group_of)))
    sizes = groups.group_sizes(group_of)
    _write(
        folder,
        "groups.csv",
        _csv_text(
            ("group_id", "size"), [{"group_id": g, "size": s} for g, s in sorted(sizes.items())]
        ),
    )
    images = {c.uid: Image.open(io.BytesIO(c.frontal)) for c in cases}
    uids = [c.uid for c in cases]
    arrays = near_dup.thumbs([images[u] for u in uids])
    np.save(folder / THUMBS, arrays, allow_pickle=False)
    _write(folder, THUMB_UIDS, "".join(f"{u}\n" for u in uids))
    bits = near_dup.phash_bits([images[u] for u in uids])
    threshold = cfg.get("near_dup.ncc_threshold")
    audit = near_dup.audit(
        uids,
        arrays,
        bits,
        threshold=threshold,
        extra_top=cfg.get("near_dup.handlook_extra_top"),
        phash_max=cfg.get("near_dup.phash_max_hamming"),
    )
    nd_summary = near_dup.summary(audit, threshold, cfg.get("near_dup.alarm_share"))
    _write(folder, "near_dup_summary.json", json.dumps(nd_summary, indent=2))
    near_dup.write_pairs(folder / "near_dup_pairs.csv", audit.pairs)
    _write(
        folder,
        "ncc_max.csv",
        "uid,max_ncc\n" + "".join(f"{u},{audit.max_ncc[u]:.6f}\n" for u in audit.uids),
    )
    print(f"P0a: {nd_summary['n_candidates']} pairs at rho >= {threshold}; writing the sheet")
    near_dup.write_sheet(folder / "near_dup_sheet.html", audit.pairs, images)
    results.append(
        CheckResult(
            "P0a-near-dup (report)",
            arm,
            PASS,
            f"{nd_summary['n_candidates']} pairs at rho >= {threshold}; flagged "
            f"{audit.flagged_share:.2%}; pHash <= 4: {audit.phash_le_max}; "
            f"alarm {'YES' if audit.alarm else 'no'}",
        )
    )
    results.append(_calibration(rows, tokenize, arm, folder))
    results.append(_spacy_report(rows, spacy_check, arm, folder))
    # A hash list of what P0b takes over, so it can check nothing changed (S4 m-4).
    carried = [*P0A_CARRIED, "near_dup_pairs.csv", "cohort.csv"]
    _write(folder, P0A_SUMS, "".join(f"{_sha256(folder / n)}  {n}\n" for n in sorted(carried)))
    header = near_dup.VERDICT_HEADER + _sha256(folder / "near_dup_pairs.csv")
    results.append(CheckResult("P0a-verdict-file (report)", arm, PASS, f"its first line: {header}"))
    return results


def _row_check(cases: Sequence[cohort.Case], arm: str) -> CheckResult:
    """Build a dry ``no_image`` row per case: an ``Indication:`` line or another prompt-rule
    break fails P0 (A19), and B16's two flags are counted, not raised."""
    flags = prompts.Flags()
    bad: list[int] = []
    rows = []
    for c in cases:
        try:
            rows.append(
                prompts.build_row(
                    case_id=c.uid,
                    findings=c.findings,
                    impression=c.impression,
                    condition="no_image",
                    arm_has_image=False,
                    flags=flags,
                )
            )
        except prompts.PromptError:
            bad.append(c.uid)
    if rows:
        prompts.check_rows(rows)
    detail = (
        f"{len(rows)} rows built; prompt-rule breaks {len(bad)} {bad[:5]}; impression inside "
        f"its findings {flags.impression_in_prompt}; impression header in findings "
        f"{flags.impression_header_in_findings}"
    )
    return CheckResult("P0a-rows", arm, PASS if not bad else FAIL, detail)


def _calibration(
    rows: Sequence[Mapping[str, Any]],
    tokenize: copy_measures.Tokenize | None,
    arm: str,
    folder: Path,
) -> CheckResult:
    """K6 on every row with both texts (Trienes had no image rule; S4 m-7). A report only."""
    if tokenize is None:
        return CheckResult("P0a-calibration (report)", arm, NOT_RUN, "no tokenizer (see log.txt)")
    pairs = [
        (r["findings"], r["impression"])
        for r in rows
        if not is_empty_text(r.get("findings")) and not is_empty_text(r.get("impression"))
    ]
    row = copy_measures.calibration_row(pairs, tokenize)
    _write(folder, "calibration.json", json.dumps(row, indent=2))
    return CheckResult(
        "P0a-calibration (report)",
        arm,
        PASS,
        f"n {row['n']}; novel bigrams {row['novel_2']:.1f} (Trienes 86.8); "
        f"unigrams {row['novel_1']:.1f} (59.8)",
    )


def spacy_blank_check(texts: Sequence[str]) -> dict[str, Any]:
    """D-174 §4.4: the model's tokenizer equals ``spacy.blank("en")`` on every text."""
    import spacy

    nlp = spacy.load("en_core_web_sm")
    blank = spacy.blank("en")
    diff = [
        t
        for t in texts
        if [x.text for x in nlp.tokenizer(t)] != [x.text for x in blank.tokenizer(t)]
    ]
    return {
        "n_texts": len(texts),
        "n_different": len(diff),
        "examples": diff[:5],
        "spacy_version": spacy.__version__,
        "model_version": nlp.meta.get("version"),
        "model_spacy_version": nlp.meta.get("spacy_version"),
    }


def _spacy_report(
    rows: Sequence[Mapping[str, Any]],
    check: Callable[[Sequence[str]], dict[str, Any]] | None,
    arm: str,
    folder: Path,
) -> CheckResult:
    if check is None:
        return CheckResult("P0a-spacy-tokenizer (report)", arm, NOT_RUN, "no spaCy check given")
    texts = [r[k] for r in rows for k in ("findings", "impression") if not is_empty_text(r.get(k))]
    out = check(texts)
    _write(folder, "spacy_tokenizer_check.json", json.dumps(out, indent=2))
    # A report: the copy measures use the model's own tokenizer, so a difference here only
    # means a blank-English stand-in would not match it (D-174 §4.4).
    return CheckResult(
        "P0a-spacy-tokenizer (report)",
        arm,
        PASS,
        f"{out['n_different']} of {out['n_texts']} texts differ; spaCy {out['spacy_version']}, "
        f"model {out['model_version']}",
    )


def run_p0b(
    cfg: Config,
    server_root: Path,
    folder: Path,
    parent: Path,
    verdict_file: Path,
    arm: str = P0_ARM,
) -> list[CheckResult]:
    """P0b: the split, after the verdict file exists. Writes into ``folder``."""
    check_m1_config(cfg)
    if runs.read_status(parent) != runs.DONE:
        raise RuntimeError(f"P0a parent {parent.name} is not done")
    sums = frozen.parse_sums((parent / P0A_SUMS).read_text(encoding="utf-8"))
    bad = sorted(n for n, h in sums.items() if _sha256(parent / n) != h)
    if bad:
        raise RuntimeError(f"P0a files changed since P0a wrote them: {bad}")
    results: list[CheckResult] = []
    _, res = _load(cfg, server_root)
    cases = res.cases
    group_of = groups.build_groups(cases)
    again = _csv_text(COHORT_FIELDS, _cohort_rows(cases, group_of))
    if again != (parent / "cohort.csv").read_text(encoding="utf-8"):
        raise RuntimeError("the cohort differs from P0a's cohort.csv: re-run P0a")
    thumb_uids = [int(x) for x in (parent / THUMB_UIDS).read_text(encoding="utf-8").split()]
    if thumb_uids != [c.uid for c in cases]:
        raise RuntimeError("thumbs64_uids.txt doesn't list the cohort's uids in order")
    stop = json.loads((parent / "stop_check.json").read_text(encoding="utf-8"))
    if not stop.get("passed"):
        raise RuntimeError("P0a's D-118 stop check failed; the user decides before any split")
    for name in P0A_CARRIED:
        shutil.copy2(parent / name, folder / name)
    pairs = near_dup.apply_verdicts(
        near_dup.read_pairs(parent / "near_dup_pairs.csv"),
        verdict_file,
        sums["near_dup_pairs.csv"],
    )
    near_dup.write_pairs(folder / "near_dup_pairs.csv", pairs)
    flagged = {p["uid_a"] for p in pairs if p["candidate"]} | {
        p["uid_b"] for p in pairs if p["candidate"]
    }
    n = len(cases)
    tol = split.feasible_tolerances(n, max(groups.group_sizes(group_of).values()))
    _write(folder, "split_tolerances.json", json.dumps(tol, indent=2, sort_keys=True))  # MJ-2
    r = split.make_split(
        cases,
        group_of,
        seed0=cfg.get("seeds.split"),
        max_redraws=cfg.get("split.max_redraws"),
        tolerances=tol,
    )
    _write(
        folder,
        "split_attempts.jsonl",
        "".join(json.dumps(a.as_json(), sort_keys=True) + "\n" for a in r.attempts),
    )
    cols = groups.group_columns(
        [c.uid for c in cases], group_of, n, cfg.get("data.dedup.big_group_share")
    )
    slice_of = dict(zip(r.uids, r.slices, strict=True))
    fold_of = dict(zip(r.uids, r.folds, strict=True))
    rows = [
        {
            "uid": c.uid,
            "slice": slice_of[c.uid],
            "fold": fold_of[c.uid],
            "split_seed": r.seed,
            **{k: cols[c.uid][k] for k in ("group_id", "group_size", "dup_stratum", "big_group")},
            "label_normal": c.label_normal,
            "mesh_stratum": c.mesh_stratum,
            "near_dup_candidate": c.uid in flagged,
            "frontal_bytes_sha256": c.frontal_bytes_sha256,
            "frontal_pixel_sha256": c.frontal_pixel_sha256,
            "frontal_width": c.frontal_width,
            "frontal_height": c.frontal_height,
        }
        for c in cases
    ]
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
    counts = ", ".join(f"{s} {r.slices.count(s)}" for s in split.SLICES)
    detail = f"seed {r.seed}, {len(r.attempts)} draw(s); sklearn {r.sklearn_version}; {counts}"
    # D-089 item 4: no draw passed -> the least-deviation draw is kept and reported (S4 m-2).
    results.append(CheckResult("P0b-split", arm, PASS if r.passed else FALLBACK, detail))
    results.append(CheckResult("P0b-leaks", arm, PASS, "no group or image hash in two slices"))
    v_uids = [u for u, s in slice_of.items() if s == "V"]
    ids = monitor.draw_monitor(
        v_uids, label, seeds.stream(cfg, "monitor_subset", "draw"), cfg.get("monitor.n_cases")
    )
    _write(folder, "monitor_ids.csv", monitor.ids_text(ids))
    results.append(CheckResult("P0b-monitor", arm, PASS, f"{len(ids)} V cases"))
    return results


def _job(cfg: Config, server_root: Path, stage: str) -> tuple[str, Path]:
    run_id = runs.build_run_id(
        phase="pilot",
        stage=stage,
        arm=P0_ARM,
        seed=cfg.get("seeds.split"),
        variant="cohort" if stage == "p0a" else "split",
        cfg6=cfg.cfg6(),
    )
    return run_id, runs.create_job_folder(server_root / "runs", run_id)


def main(argv: list[str] | None = None, tokenizer_factory: Callable[[], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlsft.prepare_data", description=__doc__)
    parser.add_argument("--stage", choices=("p0a", "p0b"), required=True)
    parser.add_argument("--parent", help="the P0a run ID (p0b only)")
    parser.add_argument("--server-root", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=REPO / "configs")
    args = parser.parse_args(argv)
    if args.stage == "p0b" and not args.parent:  # before any folder exists (S4 m-1)
        parser.error("--parent is required for p0b")
    cfg = load_config(
        args.configs / "base.yaml",
        args.configs / "arms" / f"{CONFIG_ARM}.yaml",
        stage="pilot",
        pilot=True,
    )
    from vlsft import paths

    server_root = paths.resolve_server_root(cfg, args.server_root)
    sys.stdout.write(pilot_banner(cfg))
    run_id, folder = _job(cfg, server_root, args.stage)
    handler = manifest.setup_job_logging(folder)
    manifest.write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=REPO,
        run_seed=None,
        inputs_sha256=cfg.get("data.source.shard_sha256"),
        determinism="cpu; seeded draws only (seeds.json)",
        parent_run=args.parent if args.stage == "p0b" else None,
    )
    try:
        if args.stage == "p0a":
            tok = None
            check = None
            try:
                tok = (
                    tokenizer_factory()
                    if tokenizer_factory is not None
                    else copy_measures.trienes_tokenizer(server_root / cfg.get("copy.punkt_dir"))
                )
                check = spacy_blank_check if tokenizer_factory is None else None
            except copy_measures.CopyMeasureError as e:
                log.warning("calibration and spaCy check not run: %s", e)
            results = run_p0a(cfg, server_root, folder, P0_ARM, tok, check)
        else:
            results = run_p0b(
                cfg,
                server_root,
                folder,
                server_root / "runs" / args.parent,
                REPO / cfg.get("near_dup.verdicts_file"),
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
