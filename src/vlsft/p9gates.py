"""D-113's P9 gates on P8's V generations, read before S-1 (D-113 order; D-114 item 2).

An analysis job (rule 27) over one or more generation runs (``runs/<gen ID>/generations.jsonl``
on slice V). For each run it reads, on the 64 frozen monitor IDs **and** on all of V:
- **empty outputs** (D-093, D-113): must be 0 on both; a hard gate (D-093's after-fail rule);
- **cap-hit** (D-093): more than ``p9_gates.cap_hit_rate`` of outputs at ``max_new_tokens`` ->
  inspect each hit first (not a fail);
- **S4** (D-068, D-113): the top-1 generated share minus the references' top-1 share on the same
  cases, both under the distinct-output matcher (D-104 item 3: the D-037 key with ``XXXX`` kept;
  D-042 puts the top-1 share in the distinct-output family). Either reading above
  ``p9_gates.s4_points`` -> go/no-go pauses for a bug hunt (P0, P3); not a fail. The
  normal/abnormal split is reported beside it (D-042), never gated.

Gated readings are seed 9000 in each arm's own trained input condition (D-113); any other run
given is reported only. ``vlsft.s1`` reads ``gates.json``.

    python -m vlsft.p9gates --gen <gen run ID> [<gen run ID> ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, runs, schema
from vlsft.config import Config
from vlsft.data.labels import is_normal
from vlsft.data.text import distinct_output_key, is_empty_text

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p9gates")
TRAINED_CONDITION = {"A1": "real", "Bt": "no_image"}


class GatesError(RuntimeError):
    """The generation runs don't make a clean gate read."""


def top1_share(texts: Sequence[str]) -> tuple[float, str]:
    keys = Counter(distinct_output_key(t) for t in texts)
    key, count = keys.most_common(1)[0]
    return count / len(texts), key


def readings(
    outputs: Mapping[str, Mapping[str, Any]],
    refs: Mapping[str, str],
    ids: Sequence[str],
    *,
    s4_points: float,
    cap_rate: float,
) -> dict[str, Any]:
    """Empty, cap-hit and S4 on the case set ``ids``."""
    missing = [i for i in ids if i not in outputs or i not in refs]
    if missing:
        raise GatesError(f"{len(missing)} cases have no output or reference (e.g. {missing[:3]})")
    outs = [outputs[i]["output"] for i in ids]
    rf = [refs[i] for i in ids]
    empty = sum(is_empty_text(o) for o in outs)
    caps = sum(bool(outputs[i]["hit_cap"]) for i in ids)
    g_share, g_key = top1_share(outs)
    r_share, r_key = top1_share(rf)
    s4 = 100.0 * (g_share - r_share)
    split = {}
    for label, sel in (("normal", True), ("abnormal", False)):
        sub = [i for i in ids if is_normal(refs[i]) is sel]
        if sub:
            gs, _ = top1_share([outputs[i]["output"] for i in sub])
            rs, _ = top1_share([refs[i] for i in sub])
            split[label] = {"n": len(sub), "s4_points": 100.0 * (gs - rs)}
    return {
        "n": len(ids),
        "empty": empty,
        "empty_pass": empty == 0,
        "cap_hits": caps,
        "cap_rate": caps / len(ids),
        "cap_inspect": caps / len(ids) > cap_rate,
        "top1_generated_share": g_share,
        "top1_generated_key": g_key,
        "top1_reference_share": r_share,
        "top1_reference_key": r_key,
        "s4_points": s4,
        "s4_fires": s4 > s4_points,
        "s4_by_label_report_only": split,
    }


def read_gen(folder: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if runs.read_status(folder) != runs.DONE:
        raise GatesError(f"{folder.name} is not done ({runs.read_status(folder)})")
    rows = list(schema.read_generations(folder / "generations.jsonl"))
    if not rows:
        raise GatesError(f"{folder.name}: no generations")
    head = {
        k: rows[0][k]
        for k in ("arm", "seed", "split", "input_condition", "checkpoint", "parent_run")
    }
    out = {}
    for r in rows:
        if any(r[k] != head[k] for k in ("arm", "seed", "split", "input_condition", "checkpoint")):
            raise GatesError(f"{folder.name}: mixed arm/seed/split/condition/checkpoint rows")
        if r["case_id"] in out:
            raise GatesError(f"{folder.name}: case {r['case_id']} twice")
        out[str(r["case_id"])] = r
    if head["split"] != "V":
        raise GatesError(f"{folder.name}: split {head['split']}, the gates read V")
    return head, out


def gates_job(
    cfg: Config,
    root: Path,
    *,
    gen_ids: Sequence[str],
    refs: Mapping[str, str],
    v_ids: Sequence[str],
    monitor: Sequence[str],
    inputs: Mapping[str, str],
) -> tuple[Path, dict[str, Any]]:
    s4_points = float(cfg.get("p9_gates.s4_points"))
    cap_rate = float(cfg.get("p9_gates.cap_hit_rate"))
    gated_seed = cfg.get("seeds.pilot")[1]
    if not set(monitor) <= set(v_ids):
        raise GatesError("the monitor IDs are not all V cases")
    loaded = [(g, *read_gen(root / "runs" / g)) for g in gen_ids]

    def is_gated(head: Mapping[str, Any]) -> bool:
        return (
            head["seed"] == gated_seed
            and TRAINED_CONDITION.get(head["arm"]) == head["input_condition"]
        )

    if not any(is_gated(h) for _, h, _ in loaded):  # checked before any folder is made
        raise GatesError("no gated run given: seed 9000 in the arm's own trained condition")
    analysis_id = runs.build_analysis_id(phase="pilot", what="p9gates")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        ins = dict(inputs)
        for g, _, _ in loaded:
            path = root / "runs" / g / "generations.jsonl"
            ins[f"{g}/generations.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=ins,
            determinism="none (counts only)",
        )
        runs.write_sources(folder, list(gen_ids))
        per_run = []
        for g, head, outs in loaded:
            gated = is_gated(head)
            per_run.append(
                {
                    "gen_run": g,
                    **head,
                    "gated": gated,
                    "monitor64": readings(
                        outs, refs, monitor, s4_points=s4_points, cap_rate=cap_rate
                    ),
                    "V": readings(outs, refs, v_ids, s4_points=s4_points, cap_rate=cap_rate),
                }
            )
        gated = [r for r in per_run if r["gated"]]
        result = {
            "check": "p9gates",
            "analysis_id": analysis_id,
            "s4_points_threshold": s4_points,
            "cap_hit_rate_threshold": cap_rate,
            "empty_pass": all(r[s]["empty_pass"] for r in gated for s in ("monitor64", "V")),
            "s4_fires": any(r[s]["s4_fires"] for r in gated for s in ("monitor64", "V")),
            "cap_inspect": any(r[s]["cap_inspect"] for r in gated for s in ("monitor64", "V")),
            "gated_arms": sorted({r["arm"] for r in gated}),
            "runs": per_run,
        }
        (folder / "gates.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for r in per_run:
            for s in ("monitor64", "V"):
                x = r[s]
                print(
                    f"{'GATED ' if r['gated'] else 'report'} {r['arm']} s{r['seed']} "
                    f"{r['input_condition']} {s:9s}: empty {x['empty']}, "
                    f"cap {x['cap_hits']}/{x['n']}, "
                    f"S4 {x['s4_points']:+.1f} pts",
                    flush=True,
                )
        verdict = "EMPTY GATE FAILED (hard; D-093)" if not result["empty_pass"] else "empty 0"
        print(
            f"P9 gates {analysis_id}: {verdict}; S4 "
            f"{'FIRES: pause for a bug hunt (D-068)' if result['s4_fires'] else 'quiet'}; cap-hit "
            f"{'> threshold: inspect each hit' if result['cap_inspect'] else 'within threshold'}",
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
    p = argparse.ArgumentParser(prog="python -m vlsft.p9gates", description=__doc__.splitlines()[0])
    p.add_argument("--gen", nargs="+", required=True, help="generation run IDs on V")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.monitor_gen import monitor_ids
    from vlsft.p7 import groups_of
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        split_folder = M.frozen_split(cfg, root)
        v_ids = sorted(str(u) for u, (s, _) in groups_of(split_folder).items() if s == "V")
        refs = {}
        for line in (split_folder / "references.jsonl").read_text("utf-8").splitlines():
            rec = json.loads(line)
            refs[str(rec["case_id"])] = rec["impression"]
        ids, id_hash = monitor_ids(cfg, root)
        inputs = {"split/SHA256SUMS": cfg.get("frozen.split")["sha256"], **id_hash}
        folder, result = gates_job(
            cfg,
            root,
            gen_ids=a.gen,
            refs=refs,
            v_ids=v_ids,
            monitor=[str(i) for i in ids],
            inputs=inputs,
        )
    except (GatesError, schema.SchemaError) as e:
        print(f"P9 GATES STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0 if result["empty_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
