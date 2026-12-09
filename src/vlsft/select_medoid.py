"""The medoid stage (D-185; M1 spec §2.12): its own jobs after the split freeze (rule 27).

Two jobs, with a person in between:
- ``rank``: reads the frozen ``split-v<N>`` only; writes ``medoid_ranking.csv`` (no report text),
  ``medoid_rank_summary.json`` and ``medoid_look_sheet.html`` (images + uids; server only).
- the team marks "is this a frontal chest radiograph?" in ``configs/medoid_look-v<N>.csv``
  (first line ``# ranking_sha256=<hash>``; then ``uid,is_frontal``), from the image only;
- ``pick``: reads the ranking and the look file; writes ``medoid.json`` (server only: it holds
  the medoid's impression) and ``medoid_pick_summary.txt``.
Then ``python -m vlsft.frozen freeze --preset medoid …`` makes ``medoid-v1`` (its own freeze).

One line on the server, e.g.:
``python -m vlsft.select_medoid --stage rank``
``python -m vlsft.select_medoid --stage pick --parent <rank run ID>``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vlsft import frozen, manifest, runs
from vlsft.config import Config, load_config, pilot_banner
from vlsft.data import medoid as M
from vlsft.data import near_dup, source

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
ARM = "all"  # one medoid for every arm that runs the pass
CONFIG_ARM = "A1"
RANKING = "medoid_ranking.csv"
RANK_FIELDS = (
    "rank_all",
    "uid",
    "mean_rho_to_R",
    "pct_among_R",
    "ratio_to_best_R",
    "grid_t",
    "grid_h",
    "grid_w",
    "skipped",
    "tier",
    "rank_eligible",
    "label_normal",
    "group_id",
    "group_size",
)
SHEET_ROWS = 20  # the top eligible rows shown for the look (batches of 5, D-185 item 5)
LOOK_HEADER = "# ranking_sha256="


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_rows(folder: Path) -> list[dict[str, str]]:
    with (folder / "split.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _frozen_split(cfg: Config, server_root: Path) -> Path:
    pin = cfg.get("frozen.split")
    return frozen.load_frozen(
        server_root / "data" / "processed", pin["name"], int(pin["version"]), pin["sha256"]
    )


def run_rank(cfg: Config, server_root: Path, folder: Path) -> dict[str, Any]:
    """Rank V frontals against R (D-185 items 1-4); write the ranking, summary and look sheet."""
    sp = _frozen_split(cfg, server_root)
    rows = _split_rows(sp)
    uids = [int(x) for x in (sp / "thumbs64_uids.txt").read_text(encoding="utf-8").split()]
    thumbs = np.load(sp / "thumbs64.npy")
    if len(uids) != len(thumbs):
        raise M.MedoidError("thumbs64.npy and thumbs64_uids.txt differ in length")
    at = {u: i for i, u in enumerate(uids)}
    by_uid = {int(r["uid"]): r for r in rows}
    mn, mx = cfg.get("processor.min_pixels"), cfg.get("processor.max_pixels")

    def grid(u: int) -> tuple[int, int, int]:
        r = by_uid[u]
        return M.grid_thw(int(r["frontal_width"]), int(r["frontal_height"]), mn, mx)

    r_uids = sorted(u for u, r in by_uid.items() if r["slice"] == "R")
    v_uids = sorted(u for u, r in by_uid.items() if r["slice"] == "V")
    centre = thumbs[[at[u] for u in r_uids]]
    cand = thumbs[[at[u] for u in v_uids]]
    summary_nd = json.loads((sp / "near_dup_summary.json").read_text(encoding="utf-8"))
    alarm = bool(summary_nd["alarm"])
    skip = M.skip_uids(near_dup.read_pairs(sp / "near_dup_pairs.csv"), alarm)
    r_self = M.centre_self_scores(centre)
    ranked, mode = M.rank(
        v_uids, M.mean_rho(cand, centre), [grid(u) for u in v_uids], [grid(u) for u in r_uids],
        r_self, skip,
    )  # fmt: skip
    out = []
    for r in ranked:
        s = by_uid[r.uid]
        out.append(
            {
                "rank_all": r.rank_all,
                "uid": r.uid,
                "mean_rho_to_R": f"{r.score:.9f}",  # fixed precision before hashing (m-D)
                "pct_among_R": f"{r.pct_among_r:.3f}",
                "ratio_to_best_R": f"{r.ratio_to_best_r:.9f}",
                "grid_t": r.grid[0],
                "grid_h": r.grid[1],
                "grid_w": r.grid[2],
                "skipped": int(r.skipped),
                "tier": "" if r.tier is None else r.tier,
                "rank_eligible": "" if r.rank_eligible is None else r.rank_eligible,
                "label_normal": s["label_normal"],
                "group_id": s["group_id"],
                "group_size": s["group_size"],
            }
        )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(RANK_FIELDS), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    (folder / RANKING).write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    ranking_sha = _sha256(folder / RANKING)
    # the look order: T1 rows by rank, then T2 rows by rank (D-185 items 4-5)
    eligible = sorted((r for r in ranked if r.tier is not None), key=lambda r: r.rank_eligible)
    summary = {
        "method": M.METHOD,
        "split_sha256": cfg.get("frozen.split")["sha256"],
        "ranking_sha256": ranking_sha,
        "n_R": len(r_uids),
        "n_V": len(v_uids),
        "modal_grid_R": list(mode),
        "n_R_on_modal_grid": sum(grid(u) == mode for u in r_uids),
        "alarm": alarm,
        "skip_basis": "verdicts" if alarm else "raw_list+verdicts",
        "n_skipped": sum(r.skipped for r in ranked),
        "n_tier1": sum(r.tier == 1 for r in ranked),
        "n_tier2": sum(r.tier == 2 for r in ranked),
        "best_R_mean_rho": float(r_self.max()),
        "top_eligible": [
            {"uid": r.uid, "tier": r.tier, "mean_rho_to_R": r.score, "pct_among_R": r.pct_among_r}
            for r in eligible[:SHEET_ROWS]
        ],
    }
    (folder / "medoid_rank_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    sheet = folder / "medoid_look_sheet.html"
    _write_sheet(cfg, server_root, sheet, eligible[:SHEET_ROWS], ranking_sha)
    return summary


def _write_sheet(
    cfg: Config, server_root: Path, path: Path, rows: Sequence[M.Ranked], ranking_sha: str
) -> None:
    """Image + uid only (n-7): the mark is judged on the image, not the report."""
    want = {r.uid for r in rows}
    local_dir = server_root / cfg.get("data.source.local_dir")
    data = {
        int(x["uid"]): x["img_frontal"]
        for x in source.load_rows(local_dir, cfg.get("data.source.shard_sha256"))
        if int(x["uid"]) in want
    }
    cells = []
    for r in rows:
        img = Image.open(io.BytesIO(data[r.uid]))
        cells.append(
            f"<tr><td>eligible rank {r.rank_eligible} (tier {r.tier})</td><td>uid {r.uid}</td>"
            f"<td><img src='{near_dup._data_uri(img, 384)}'></td>"
            "<td>is_frontal: ____</td></tr>"
        )
    body = (
        "<html><head><meta charset='utf-8'><title>D-185 medoid look</title></head><body>"
        "<p>Mark each image in rank order, 5 at a time: is this a frontal chest radiograph? "
        "(true / false; judge the image only). Write "
        "<code>configs/medoid_look-v&lt;N&gt;.csv</code>"
        f" starting with <code>{LOOK_HEADER}{ranking_sha}</code>, then <code>uid,is_frontal</code>."
        "</p><table border='1'>" + "".join(cells) + "</table></body></html>"
    )
    path.write_text(body, encoding="utf-8", newline="\n")


def read_look(path: Path, ranking_sha256: str) -> dict[int, bool]:
    """The team's look file; its first line ties it to one ranking (like the D-105 verdicts)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != LOOK_HEADER + ranking_sha256:
        raise M.MedoidError(f"{path.name}: first line must be {LOOK_HEADER}{ranking_sha256}")
    out: dict[int, bool] = {}
    for r in csv.DictReader(lines[1:]):
        v = r["is_frontal"].strip().lower()
        if v not in ("true", "false"):
            raise M.MedoidError(f"{path.name}: uid {r['uid']}: is_frontal must be true or false")
        out[int(r["uid"])] = v == "true"
    return out


def _read_ranking(path: Path) -> list[M.Ranked]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            M.Ranked(
                uid=int(r["uid"]),
                score=float(r["mean_rho_to_R"]),
                grid=(int(r["grid_t"]), int(r["grid_h"]), int(r["grid_w"])),
                skipped=r["skipped"] == "1",
                tier=int(r["tier"]) if r["tier"] else None,
                rank_all=int(r["rank_all"]),
                rank_eligible=int(r["rank_eligible"]) if r["rank_eligible"] else None,
                pct_among_r=float(r["pct_among_R"]),
                ratio_to_best_r=float(r["ratio_to_best_R"]),
            )
            for r in csv.DictReader(f)
        ]


def run_pick(cfg: Config, server_root: Path, folder: Path, parent: Path, look_file: Path) -> dict:
    """Choose the medoid from a done ``rank`` run and the look file (D-185 items 5-7)."""
    if runs.read_status(parent) != runs.DONE:
        raise RuntimeError(f"rank run {parent.name} is not done")
    rank_sum = json.loads((parent / "medoid_rank_summary.json").read_text(encoding="utf-8"))
    if _sha256(parent / RANKING) != rank_sum["ranking_sha256"]:
        raise RuntimeError("medoid_ranking.csv changed since the rank job wrote it")
    if rank_sum["split_sha256"] != cfg.get("frozen.split")["sha256"]:
        raise RuntimeError("the rank run used another split version")
    ranked = _read_ranking(parent / RANKING)
    chosen = M.pick(ranked, read_look(look_file, rank_sum["ranking_sha256"]))
    sp = _frozen_split(cfg, server_root)
    srow = {int(r["uid"]): r for r in _split_rows(sp)}[chosen.uid]
    refs = {}
    for line in (sp / "references.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        refs[int(rec["case_id"])] = rec
    order = sorted((r for r in ranked if r.tier is not None), key=lambda r: r.rank_eligible)
    margin = order[0].score - order[1].score if len(order) > 1 else None
    result = {
        "method": M.METHOD,
        "decision": "D-185",
        "medoid_uid": chosen.uid,
        "frontal_bytes_sha256": srow["frontal_bytes_sha256"],
        "grid": list(chosen.grid),
        "tier": chosen.tier,
        "rank_all": chosen.rank_all,
        "rank_eligible": chosen.rank_eligible,
        "skipped_above": sum(r.skipped for r in ranked if r.rank_all < chosen.rank_all),
        "mean_rho_to_R": chosen.score,
        "pct_among_R": chosen.pct_among_r,
        "pct_among_R_wording": M.pct_wording(chosen.pct_among_r),
        "ratio_to_best_R": chosen.ratio_to_best_r,
        "margin_rank1_rank2_eligible": margin,
        "readout_excluded_group_ids": [int(srow["group_id"])],  # pilot V triad only (item 6)
        "group_size": int(srow["group_size"]),
        "label_normal": srow["label_normal"] == "1",
        "mesh_stratum": srow["mesh_stratum"],
        "impression": refs[chosen.uid]["impression"],
        "look_file": look_file.name,
        "look_file_sha256": _sha256(look_file),
        "rank_run": parent.name,
        "split_sha256": rank_sum["split_sha256"],
        "pool": {"centre": "R frontals", "candidates": "V frontals"},
        "modal_grid_R": rank_sum["modal_grid_R"],
        "skip_basis": rank_sum["skip_basis"],
    }
    (folder / "medoid.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    return result


def _summary_text(run_id: str, stage: str, info: Mapping[str, Any]) -> str:
    keep = ("medoid_uid", "tier", "rank_eligible", "pct_among_R", "pct_among_R_wording",
            "group_size", "label_normal", "n_tier1", "n_tier2", "n_skipped", "modal_grid_R",
            "alarm", "n_R", "n_V")  # fmt: skip
    lines = [f"{run_id} ({stage})"] + [f"{k}: {info[k]}" for k in keep if k in info]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlsft.select_medoid", description=__doc__)
    parser.add_argument("--stage", choices=("rank", "pick"), required=True)
    parser.add_argument("--parent", help="the rank run ID (pick only)")
    parser.add_argument("--server-root", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=REPO / "configs")
    args = parser.parse_args(argv)
    if args.stage == "pick" and not args.parent:
        parser.error("--parent is required for pick")
    cfg = load_config(
        args.configs / "base.yaml",
        args.configs / "arms" / f"{CONFIG_ARM}.yaml",
        stage="pilot",
        pilot=True,
    )
    from vlsft import paths

    server_root = paths.resolve_server_root(cfg, args.server_root)
    sys.stdout.write(pilot_banner(cfg))
    run_id = runs.build_run_id(
        phase="pilot", stage="prep", arm=ARM, seed=cfg.get("seeds.split"),
        variant=f"medoid-{args.stage}", cfg6=cfg.cfg6(),
    )  # fmt: skip
    folder = runs.create_job_folder(server_root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    manifest.write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=REPO,
        run_seed=None,
        inputs_sha256={
            "split-v{}/SHA256SUMS".format(cfg.get("frozen.split")["version"]): (
                cfg.get("frozen.split")["sha256"]
            )
        },
        determinism="cpu; no seed (D-185)",
        parent_run=args.parent,
    )
    try:
        if args.stage == "rank":
            info = run_rank(cfg, server_root, folder)
        else:
            info = run_pick(
                cfg,
                server_root,
                folder,
                server_root / "runs" / args.parent,
                args.configs.parent / cfg.get("medoid.look_file"),
            )
        text = _summary_text(run_id, args.stage, info)
        (folder / f"medoid_{args.stage}_summary.txt").write_text(text, encoding="utf-8")
        sys.stdout.write(text)
        runs.set_status(folder, runs.DONE)
        return 0
    except Exception as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
