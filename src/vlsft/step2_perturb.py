"""Step 2 Phase A (CPU-only): generate D-147 comparator perturbations + D-200 40-edit read sheet.

Strictly obeys D-200 (planning/analysis_plan.md §10): generates perturbations and surfaces the
40-edit validity read sheet (A1 no_image, lowest main seed s1000) + blank answer CSV BEFORE
any perturbed output is scored on GPU.

Comparators perturbed (each across all 5 main seeds 1000..5000):
  - ``type_i_pick``:     A1, checkpoint-240, no_image       (D-200 + Type (i) GREEN P-6)
  - ``type_ii_pick``:    Bt, checkpoint-240, no_image       (certifies Type (ii) pick TOST)
  - ``mismatched_pick``: A1, checkpoint-240, opposite_label (certifies Mismatched §7.4 TOST)
  - ``type_ii_e5``:      Bt, checkpoint-600, no_image       (certifies Type (ii) e5 TOST)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import d200, frozen, manifest, paths, perturb, runs
from vlsft.analysis import labels as L
from vlsft.config import Config, load_config
from vlsft.train import load_cfg

REPO = Path(__file__).resolve().parents[2]

# (tag, arm, checkpoint, main_gen_condition, variant_suffix)
DEFAULT_COMPARATORS: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("type_i_pick", "A1", "checkpoint-240", "no_image", None),
    ("type_ii_pick", "Bt", "checkpoint-240", "no_image", None),
    ("mismatched_pick", "A1", "checkpoint-240", "opposite_label", None),
    ("type_ii_e5", "Bt", "checkpoint-600", "no_image", "e5"),
)

_XXXX_RE = re.compile(r"\bXXXX\b", re.IGNORECASE)


def _strip_xxxx(text: str) -> str:
    return L.normalize_ws(_XXXX_RE.sub("", L.normalize_ws(text)))


def _scored_text(text: str, form: str) -> str:
    return _strip_xxxx(text) if form == "stripped" else L.normalize_ws(text)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_comparator_gen_runs(
    t_rec: Mapping[str, Any],
    *,
    arm: str,
    checkpoint: str,
    condition: str,
    seeds: Sequence[int],
) -> dict[int, list[str]]:
    """Return {seed: [T20_gen_run, T10_gen_run]} for one comparator from main_gen_result.json."""
    by_seed: dict[int, dict[str, str]] = {int(s): {} for s in seeds}
    for g in t_rec.get("gens", []):
        if g.get("is_d055"):
            continue
        if (
            g.get("arm") == arm
            and g.get("checkpoint") == checkpoint
            and g.get("condition") == condition
            and g.get("result", "done") == "done"
            and not g.get("repeat")
            and int(g["seed"]) in by_seed
        ):
            sl = str(g["slice"])
            if sl in ("T20", "T10"):
                by_seed[int(g["seed"])][sl] = str(g["gen_run"])
    out: dict[int, list[str]] = {}
    for s in seeds:
        s = int(s)
        sl_map = by_seed[s]
        if set(sl_map) != {"T20", "T10"}:
            raise perturb.PerturbError(
                f"comparator ({arm}, {checkpoint}, {condition}) seed {s}: "
                f"expected T20+T10 gen runs, got {sorted(sl_map)}"
            )
        out[s] = [sl_map["T20"], sl_map["T10"]]
    return out


def run_step2_perturb(
    cfg: Config,
    root: Path,
    *,
    t_from: str,
    comparators: Sequence[tuple[str, str, str, str, str | None]] = DEFAULT_COMPARATORS,
) -> Path:
    t_rec = json.loads(
        (root / "analysis" / t_from / "main_gen_result.json").read_text(encoding="utf-8")
    )
    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    from vlsft.p7 import groups_of

    expected = [str(u) for u, (s, _) in groups_of(split_folder).items() if s in ("T20", "T10")]
    refs: dict[str, str] = {}
    for line in (split_folder / "references.jsonl").read_text("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            refs[str(rec["case_id"])] = rec["impression"]

    seed_list = [int(s) for s in cfg.get("seeds.main")]
    lowest_seed = min(seed_list)

    aid = runs.build_analysis_id(phase="main", what="step2prep")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": str(sp["sha256"])},
            determinism="SeedSequence(7005, spawn_key=(0,)) and (1,) (D-158, D-212)",
            extra_meta={"t_from": t_from, "comparators": [c[0] for c in comparators]},
        )

        pc_runs: dict[str, dict[str, Any]] = {}
        combined_pairs: list[dict[str, Any]] = []
        unique_all: set[tuple[str, str]] = set()
        per_cmp_unique: dict[str, int] = {}
        d200_info: dict[str, Any] | None = None
        sources: list[str] = [t_from]

        for tag, arm, ckpt, cond, suffix in comparators:
            arm_cfg = load_cfg(arm, stage="main", pilot=False)
            gen_map = select_comparator_gen_runs(
                t_rec, arm=arm, checkpoint=ckpt, condition=cond, seeds=seed_list
            )
            cmp_runs: dict[str, str] = {}
            cmp_summaries: dict[str, Any] = {}
            cmp_unique: set[tuple[str, str]] = set()

            for s in seed_list:
                gen_ids = gen_map[s]
                sources.extend(gen_ids)
                want_read = tag == "type_i_pick" and s == lowest_seed
                pc_dir, pc_res = perturb.perturb_job(
                    arm_cfg,
                    root,
                    gen_ids=gen_ids,
                    refs=refs,
                    expected_uids=expected,
                    inputs={"split/SHA256SUMS": str(sp["sha256"])},
                    read=want_read,
                    variant_suffix=suffix,
                )
                cmp_runs[str(s)] = pc_dir.name
                sources.append(pc_dir.name)
                cmp_summaries[str(s)] = {
                    "run_id": pc_dir.name,
                    "edits": pc_res["edits"],
                    "n_inj": pc_res["n_inj"],
                    "achieved": pc_res["achieved"],
                    "achieved_by_tier": pc_res["achieved_by_tier"],
                    "pools": pc_res["pools"],
                    "dose_shortfall": pc_res["dose_shortfall"],
                    "assignment_sha256": pc_res["assignment_sha256"],
                }

                # Collect into combined pairs file with guaranteed-unique pair_id
                for line in (pc_dir / "pairs.jsonl").read_text("utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    row["pair_id"] = f"{tag}-s{s}-{row['pair_id']}"
                    combined_pairs.append(row)
                    for form in ("stripped", "raw"):
                        key = (
                            _scored_text(row["reference"], form),
                            _scored_text(row["output"], form),
                        )
                        cmp_unique.add(key)
                        unique_all.add(key)

                if want_read:
                    sheet_path = pc_dir / "read_sheet.md"
                    blank_csv = folder / "d200_answers_blank.csv"
                    n_read = d200.blank(sheet_path, blank_csv)
                    d200_info = {
                        "pc_run_id": pc_dir.name,
                        "read_sheet_rel": f"runs/{pc_dir.name}/read_sheet.md",
                        "sheet_sha256": d200.sheet_sha256(sheet_path),
                        "blank_answers_rel": f"analysis/{aid}/d200_answers_blank.csv",
                        "n_rows": n_read,
                        "read_sheet_n": pc_res.get("read_sheet_n"),
                    }

            per_cmp_unique[tag] = len(cmp_unique)
            pc_runs[tag] = {
                "arm": arm,
                "checkpoint": ckpt,
                "condition": cond,
                "runs_by_seed": cmp_runs,
                "summaries_by_seed": cmp_summaries,
                "unique_scored_pairs": len(cmp_unique),
            }

        # Write combined pairs file (NEVER_PUSH — stays strictly on Fir!)
        pairs_path = folder / "d147_pairs_all.jsonl"
        with pairs_path.open("x", encoding="utf-8", newline="\n") as fh:
            for row in combined_pairs:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

        prep = {
            "analysis_id": aid,
            "t_from": t_from,
            "n_test_cases": len(expected),
            "seeds": seed_list,
            "comparators": pc_runs,
            "combined_pairs_rows": len(combined_pairs),
            "combined_pairs_sha256": _sha256_file(pairs_path),
            "unique_scored_pairs_per_comparator": per_cmp_unique,
            "unique_scored_pairs_combined": len(unique_all),
            "est_green_minutes_h100_upper_bound": round(len(unique_all) * 4.2 / 60.0, 1),
            "d200": d200_info,
        }
        (folder / "step2_prep.json").write_text(json.dumps(prep, indent=2) + "\n", encoding="utf-8")
        runs.write_sources(folder, list(dict.fromkeys(sources)))
        runs.set_status(folder, runs.DONE)
        print(
            f"step2_perturb done: analysis/{aid} | "
            f"rows={len(combined_pairs)} unique_pairs={len(unique_all)} "
            f"(~{prep['est_green_minutes_h100_upper_bound']} min H100 upper bound)",
            flush=True,
        )
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.step2_perturb", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--t-from", default="main-mgent-20261211-115922")
    p.add_argument("--out-file", type=Path, default=None)
    a = p.parse_args(argv)
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    folder = run_step2_perturb(cfg, root, t_from=a.t_from)
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
