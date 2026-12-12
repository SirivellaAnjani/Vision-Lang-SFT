"""D-147 positive control, the perturbation job: one (arm, model seed) per run (rule 27).

Reads the comparator's test-set generations (``--gen``: the run(s) covering T20 + T10, N = 962,
D-196; ``--a20``: T20 only, N = 640), the frozen references (``split-v1/references.jsonl``) and the
pinned lexicon; applies ``vlsft.positive_control.assign`` (spec §5 items 2-8) and writes, in
``runs/<phase>-pc-<arm>-s<seed>-d147-...``:
- ``assignment.jsonl``: uid, type, tier, site index, original and edited output (§5 item 16),
  with its SHA-256 in ``pc_summary.json``;
- ``pairs.jsonl``: the edited outputs for ``score.py ... pairs --pairs <file> --what d147``;
- ``pc_summary.json``: N, n_inj, quotas, pools, achieved count per type and tier, dose shortfall,
  the NumPy version, the lexicon pin;
- ``read_sheet.md``: the D-200 read (40 edits: 10 per type and tier, D-212 use 1), written for the
  type (i) comparator (the image arm without its image) at the lowest main seed, or with ``--read``.
  It is read and filled in **before any perturbed output is scored**.

    python -m vlsft.perturb --gen <gen run ID> [<gen run ID> ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs, schema
from vlsft import positive_control as pc
from vlsft.config import Config
from vlsft.seeds import stream

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("perturb")
TIER = {"fp1": "specific", "fn": "specific", "lat": "specific", "fp2": "generic"}
TYPE_I_COMPARATOR = ("A1", "no_image")  # D-145 type (i): the image arm without its image


class PerturbError(RuntimeError):
    """The generation runs don't make one clean (arm, seed) test set."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_outputs(folders: Sequence[Path]) -> tuple[dict[str, Any], dict[str, str]]:
    """One (arm, seed, condition, checkpoint) across the given runs; uid -> output."""
    head: dict[str, Any] | None = None
    outs: dict[str, str] = {}
    for f in folders:
        if runs.read_status(f) != runs.DONE:
            raise PerturbError(f"{f.name} is not done ({runs.read_status(f)})")
        for r in schema.read_generations(f / "generations.jsonl"):
            h = {
                k: r[k]
                for k in ("arm", "seed", "input_condition", "donor_pass", "checkpoint", "split")
            }
            if head is None:
                head = h
            elif h != head:
                raise PerturbError(f"{f.name}: rows differ in arm/seed/condition/checkpoint/split")
            if r["donor_pass"] not in (None, "opposite_label"):
                # D-245: the gate of the mismatched TOST family runs on the opposite-label donor
                # outputs (one perturbation run, restricted per direction in the analysis)
                raise PerturbError(f"donor pass {r['donor_pass']!r} is not a D-147 comparator")
            uid = str(r["case_id"])
            if uid in outs:
                raise PerturbError(f"case {uid} appears twice across the runs")
            outs[uid] = r["output"]
    if head is None:
        raise PerturbError("no generations")
    if head["split"] != "T":
        raise PerturbError(f"split {head['split']}: the positive control runs on the test set")
    return head, outs


def read_sheet(edits: Sequence[pc.Edit], refs: Mapping[str, str], where: str) -> str:
    lines = [
        "# D-200 edit read (fill in before any perturbed output is scored)",
        "",
        f"{where}. Each row: does the edit add exactly one clinically significant error? "
        "Record yes / no / unclear. No rule changes after this read (D-200).",
        "",
        "| # | Type | Tier | uid | Output | Reference | Edited | Adds exactly one error? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, e in enumerate(edits, 1):
        cells = [e.original, refs[e.uid], e.edited]
        # every line break (CR, U+2028, NEL, ...) becomes a space, so a row stays one line (D-200)
        cells = [" ".join(c.replace("|", "\\|").splitlines()) for c in cells]
        lines.append(
            f"| {i} | {e.kind.upper()} | {TIER[e.kind]} | {e.uid} | {cells[0]} | {cells[1]} | "
            f"{cells[2]} |  |"
        )
    return "\n".join(lines) + "\n"


def perturb_job(
    cfg: Config,
    root: Path,
    *,
    gen_ids: Sequence[str],
    refs: Mapping[str, str],
    expected_uids: Sequence[str],
    inputs: Mapping[str, str],
    read: bool | None = None,
    variant_suffix: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    folders = [root / "runs" / g for g in gen_ids]
    head, outs = read_outputs(folders)
    if sorted(outs) != sorted(expected_uids):
        raise PerturbError(
            f"the runs cover {len(outs)} cases, not the {len(expected_uids)} expected test cases"
        )
    pin = cfg.get("analysis.positive_control_lexicon")
    rules = pc.Rules(pc.load_lexicon(REPO, pin))
    rate = float(cfg.get("analysis.positive_control")["rate"])
    arm, seed = head["arm"], int(head["seed"])
    phase = gen_ids[0].split("-")[0]
    if read is None:
        read = (arm, head["input_condition"]) == TYPE_I_COMPARATOR and seed == min(
            cfg.get("seeds.main")
        )
    variant = "d147-mismopp" if head["donor_pass"] == "opposite_label" else "d147"
    if variant_suffix:
        variant = f"{variant}-{variant_suffix}"
    run_id = runs.build_run_id(
        phase=phase, stage="pc", arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
    )
    folder = runs.create_job_folder(root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    try:
        ins = dict(inputs) | {
            f"{g}/generations.jsonl": _sha(f / "generations.jsonl")
            for g, f in zip(gen_ids, folders, strict=True)
        }
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=seed,
            inputs_sha256=ins,
            determinism="seed streams positive_control/injection and /read_sample (D-158, D-212); "
            f"numpy {np.__version__}",
            parent_run=gen_ids[0],
        )
        cases = [(u, outs[u], refs[u]) for u in sorted(outs)]
        edits, summary = pc.assign(rules, cases, stream(cfg, "positive_control", "injection"), rate)
        with (folder / "assignment.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
            for e in sorted(edits.values(), key=lambda e: e.uid):
                rec = {
                    "uid": e.uid,
                    "type": e.kind,
                    "tier": TIER[e.kind],
                    "site_index": e.site_index,
                    "n_sites": e.n_sites,
                    "original": e.original,
                    "edited": e.edited,
                }
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        with (folder / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
            for e in sorted(edits.values(), key=lambda e: e.uid):
                rec = {
                    "pair_id": f"d147-{e.uid}",
                    "label": f"d147-{e.kind}",
                    "case_id": e.uid,
                    "arm": arm,
                    "seed": seed,
                    "reference": refs[e.uid],
                    "output": e.edited,
                }
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        result = {
            "check": "d147_perturb",
            "run_id": run_id,
            "arm": arm,
            "seed": seed,
            "input_condition": head["input_condition"],
            "donor_pass": head["donor_pass"],
            "checkpoint": head["checkpoint"],
            **summary,
            "achieved_by_tier": {
                "specific": sum(v for k, v in summary["achieved"].items() if TIER[k] == "specific"),
                "generic": summary["achieved"]["fp2"],
            },
            "assignment_sha256": _sha(folder / "assignment.jsonl"),
            "lexicon": pin,
            "numpy": np.__version__,
            "read_sheet": bool(read),
        }
        if read:
            sample = pc.read_sample(edits, stream(cfg, "positive_control", "read_sample"))
            where = f"{arm} {head['input_condition']} seed {seed} ({run_id})"
            (folder / "read_sheet.md").write_text(read_sheet(sample, refs, where), encoding="utf-8")
            result["read_sheet_n"] = {t: sum(e.kind == t for e in sample) for t in pc.READ_ORDER}
        (folder / "pc_summary.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        print(
            f"D-147 {run_id}: {summary['edits']}/{summary['n_inj']} edits "
            f"{summary['achieved']}; shortfall {summary['dose_shortfall']}; "
            f"read sheet {'written' if read else 'no'}",
            flush=True,
        )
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
    p = argparse.ArgumentParser(prog="python -m vlsft.perturb", description=__doc__.splitlines()[0])
    p.add_argument("--gen", nargs="+", required=True, help="the comparator's test generation runs")
    p.add_argument("--a20", action="store_true", help="ablation A20: T20 only (N 640, D-196)")
    p.add_argument("--read", action="store_true", help="also write the D-200 read sheet")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.p7 import groups_of
    from vlsft.train import load_cfg

    phase = a.gen[0].split("-")[0]
    arm = a.gen[0].split("-")[2]
    cfg = load_cfg(arm, stage=phase, pilot=phase == "pilot")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        split_folder = M.frozen_split(cfg, root)
        slices = ("T20",) if a.a20 else ("T20", "T10")
        expected = [str(u) for u, (s, _) in groups_of(split_folder).items() if s in slices]
        refs = {}
        for line in (split_folder / "references.jsonl").read_text("utf-8").splitlines():
            rec = json.loads(line)
            refs[str(rec["case_id"])] = rec["impression"]
        folder, _ = perturb_job(
            cfg,
            root,
            gen_ids=a.gen,
            refs=refs,
            expected_uids=expected,
            inputs={"split/SHA256SUMS": cfg.get("frozen.split")["sha256"]},
            read=True if a.read else None,
        )
    except (PerturbError, pc.LexiconError, schema.SchemaError) as e:
        print(f"D-147 PERTURB STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
