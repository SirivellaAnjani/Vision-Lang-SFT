"""P8: rule S-1 picks 70/10/20 or 60/10/30 (D-114, D-153, D-154; track m6, plan v2 step 7).

An analysis job (rule 27). Inputs, each by its run or analysis ID:
- ``--score``: the M5 score runs (``scores.jsonl``) of the image arm's V passes, seeds 9000 and
  8000, conditions ``real`` and ``no_image`` (D-112, D-141 item 4, D-145 type (i)); primary form;
- ``--gates``: the ``vlsft.p9gates`` result (D-114 item 2: gates first). An empty-output failure
  refuses; an S4 fire refuses until ``--s4-bug-hunt-done`` (D-068);
- ``--grid``: the ``vlsft.s1_grid`` table (D-153), built before V was scored; its hash and build
  time go into the result;
- ``--refpool``: the ``refpool.json`` with D-154's frozen predictions (pre-P2); which primaries
  count toward the switch.

n_m^70 = |T20| (1 - f_m), n_m^60 = (|T20| + |T10|)(1 - f_m), f_m = the share of V cases not scored
in all four cells (D-114 item 5; D-130's complete-case rule). S-1 uses all of V (m6 reading of
D-185: its drop is for the medoid triad only; plan §9.1).

Writes ``s1_result.json`` and ``s1_replicates.npz`` (per primary ``{m}__sd_case``, ``{m}__rho``,
``{m}__delta``, ``{m}__n70``, ``{m}__n60``, plus ``bootstrap_seed``: the contract with track
``tau-lexicon``'s tau* job, D-153 item 4).

    python -m vlsft.s1 --score <id> [<id> ...] --gates <id> --grid <id> --refpool <id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs
from vlsft.config import Config
from vlsft.refpool import PRIMARIES, break_even, gate_z, predicted_lhs
from vlsft.seeds import stream
from vlsft.stats.errors import StatsError
from vlsft.stats.resample import draw_indices
from vlsft.stats.s1power import PowerLookup
from vlsft.stats.s1rule import choose_split, metric_s1

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("s1")
CONDITIONS = ("real", "no_image")
REACHABILITY = "procedure_aware_p10_power_ge_0.80"  # D-153; the constants live in stats.s1rule


class S1Error(RuntimeError):
    """The inputs don't make one clean S-1 read."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _done(folder: Path) -> None:
    if runs.read_status(folder) != runs.DONE:
        raise S1Error(f"{folder.name} is not done ({runs.read_status(folder)})")


def read_gates(folder: Path, *, s4_cleared: bool) -> dict[str, Any]:
    _done(folder)
    g = json.loads((folder / "gates.json").read_text("utf-8"))
    if not g["empty_pass"]:
        raise S1Error("D-113 empty-output gate failed (hard; D-093's after-fail rule)")
    if g["s4_fires"] and not s4_cleared:
        raise S1Error("S4 fired: go/no-go pauses for the bug hunt (D-068); then --s4-bug-hunt-done")
    if "A1" not in g["gated_arms"]:
        raise S1Error("the gates were not read on the image arm")
    return g


def read_grid(folder: Path) -> tuple[dict[str, PowerLookup], dict[str, Any]]:
    _done(folder)
    meta = json.loads((folder / "power_table.json").read_text("utf-8"))
    path = folder / "power_table.npz"
    if _sha(path) != meta["table_sha256"]:
        raise S1Error(f"{folder.name}: power table hash differs from its record")
    d = np.load(path)
    lookups = {
        "n70": PowerLookup(d["u_grid"], d["rho_grid"], d["power_n70"]),
        "n60": PowerLookup(d["u_grid"], d["rho_grid"], d["power_n60"]),
    }
    return lookups, meta


def read_refpool(folder: Path) -> dict[str, Any]:
    _done(folder)
    rp = json.loads((folder / "refpool.json").read_text("utf-8"))
    preds = rp["predictions"]
    if set(preds) != set(PRIMARIES):
        raise S1Error(f"{folder.name}: predictions for {sorted(preds)}, need {PRIMARIES}")
    return rp


def score_cells(
    rows: Sequence[Mapping[str, Any]], *, form: str, seeds: Sequence[int]
) -> dict[tuple[int, str], dict[str, Mapping[str, Any]]]:
    """(seed, condition) -> case_id -> score row; the image arm, V, the primary form."""
    cells: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        if r.get("form") != form:
            continue
        if r.get("arm") != "A1" or r.get("split") != "V" or r.get("donor_pass") is not None:
            raise S1Error(f"score row outside S-1's inputs: {r.get('run_id')} {r.get('arm')}")
        key = (int(r["seed"]), str(r["input_condition"]))
        if key[0] not in seeds or key[1] not in CONDITIONS:
            raise S1Error(f"unexpected seed/condition {key} in {r.get('run_id')}")
        cell = cells.setdefault(key, {})
        if str(r["case_id"]) in cell:
            raise S1Error(f"case {r['case_id']} twice in cell {key}")
        cell[str(r["case_id"])] = r
    want = {(s, c) for s in seeds for c in CONDITIONS}
    if set(cells) != want:
        raise S1Error(f"cells {sorted(cells)}, need {sorted(want)}")
    return cells


def deltas(
    cells: Mapping[tuple[int, str], Mapping[str, Mapping[str, Any]]],
    metric: str,
    v_ids: Sequence[str],
    seeds: Sequence[int],
) -> tuple[list[str], dict[int, np.ndarray], float]:
    """Complete cases (scored in all four cells), Delta = real - no_image per seed, f_m."""

    def val(cell: Mapping[str, Mapping[str, Any]], c: str) -> float:
        v = cell.get(c, {}).get(metric)
        return math.nan if v is None else float(v)

    keep = [
        c
        for c in v_ids
        if all(math.isfinite(val(cells[(s, k)], c)) for s in seeds for k in CONDITIONS)
    ]
    out = {
        s: np.array([val(cells[(s, "real")], c) - val(cells[(s, "no_image")], c) for c in keep])
        for s in seeds
    }
    return keep, out, 1.0 - len(keep) / len(v_ids)


def s1_job(
    cfg: Config,
    root: Path,
    *,
    score_ids: Sequence[str],
    gates_id: str,
    grid_id: str,
    refpool_id: str,
    split: Mapping[int, tuple[str, int]],
    split_sha: str,
    s4_cleared: bool = False,
) -> tuple[Path, dict[str, Any]]:
    if cfg.get("split_rule.reachability") != REACHABILITY:
        raise S1Error("split_rule.reachability changed; the code implements D-153's P10 >= 0.80")
    ana = root / "analysis"
    gates = read_gates(ana / gates_id, s4_cleared=s4_cleared)
    lookups, grid = read_grid(ana / grid_id)
    refpool = read_refpool(ana / refpool_id)
    seeds = sorted(cfg.get("seeds.pilot"), reverse=True)  # [9000, 8000]
    form = cfg.get("scoring.forms")["primary"]
    rows: list[dict[str, Any]] = []
    for sid in score_ids:
        folder = root / "runs" / sid
        _done(folder)
        for line in (folder / "scores.jsonl").read_text("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    cells = score_cells(rows, form=form, seeds=seeds)
    v_ids = sorted(str(u) for u, (s, _) in split.items() if s == "V")
    t20 = sum(1 for s, _ in split.values() if s == "T20")
    t10 = sum(1 for s, _ in split.values() if s == "T10")
    margins = cfg.get("analysis.margins.primary")
    analysis_id = runs.build_analysis_id(phase="pilot", what="s1")
    folder = runs.create_job_folder(ana, analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        inputs = {"split/SHA256SUMS": split_sha}
        inputs |= {f"{s}/scores.jsonl": _sha(root / "runs" / s / "scores.jsonl") for s in score_ids}
        inputs |= {
            f"{gates_id}/gates.json": _sha(ana / gates_id / "gates.json"),
            f"{grid_id}/power_table.npz": grid["table_sha256"],
            f"{refpool_id}/refpool.json": _sha(ana / refpool_id / "refpool.json"),
        }
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="seed stream bootstrap/s1_case_bootstrap (D-158)",
        )
        runs.write_sources(folder, [*score_ids, gates_id, grid_id, refpool_id])
        rng = stream(cfg, "bootstrap", "s1_case_bootstrap")
        B = int(cfg.get("split_rule.bootstrap_resamples"))
        alpha = float(cfg.get("analysis.alpha"))
        rate = float(cfg.get("analysis.positive_control")["rate"])
        per_metric: dict[str, Any] = {}
        reps: dict[str, Any] = {
            "bootstrap_seed": np.array([cfg.get("seeds.bootstrap")]),
            "bootstrap_use": np.array(["s1_case_bootstrap"]),
        }
        counts: dict[str, bool] = {}
        for m in PRIMARIES:
            keep, d, f_m = deltas(cells, m, v_ids, seeds)
            groups = np.array([split[int(c)][1] for c in keep])
            n70, n60 = t20 * (1 - f_m), (t20 + t10) * (1 - f_m)
            idx_case = draw_indices(rng, len(keep), B)
            idx_group = draw_indices(rng, len(np.unique(groups)), B)
            res, rep = metric_s1(
                d[seeds[0]],
                d[seeds[1]],
                groups,
                delta=float(margins[m]),
                n70=n70,
                n60=n60,
                lookups=lookups,
                idx_case=idx_case,
                idx_group=idx_group,
                multiplier=float(cfg.get("split_rule.multiplier")),
                se_pct=float(cfg.get("split_rule.se_percentile")),
                alpha_step=float(cfg.get("split_rule.alpha_step")),
            )
            pred = refpool["predictions"][m]
            counts[m] = bool(pred["counts"])
            res |= {"f_missing": f_m, "n_complete_V": len(keep), "refpool_prediction": pred}
            if (
                "c_bar" in pred
            ):  # D-154 verdict at the realised n_m^60, reported beside the frozen one
                z = gate_z(alpha)
                lhs = predicted_lhs(pred["c_bar"], n60, rate, z)
                res["refpool_at_realised_n60"] = {
                    "verdict": "pass" if lhs >= pred["delta"] else "fail",
                    "break_even_c_bar": break_even(int(n60), pred["delta"], rate, z),
                    "differs_from_frozen": (lhs >= pred["delta"]) != (pred["verdict"] == "pass"),
                }
            per_metric[m] = res
            reps |= {
                f"{m}__sd_case": rep["sd_case"],
                f"{m}__rho": rep["rho"],
                f"{m}__delta": np.array(float(margins[m])),
                f"{m}__n70": np.array(n70),
                f"{m}__n60": np.array(n60),
            }
        split_choice = choose_split(per_metric, counts)
        np.savez(folder / "s1_replicates.npz", **reps)
        result = {
            "check": "s1",
            "analysis_id": analysis_id,
            "split": split_choice,
            "counted": counts,
            "per_metric": per_metric,
            "grid": {
                "id": grid_id,
                "built_utc": grid.get("built_utc"),
                "draws": grid["draws"],
                "table_sha256": grid["table_sha256"],
            },
            "gates": {
                "id": gates_id,
                "s4_fires": gates["s4_fires"],
                "s4_bug_hunt_done": s4_cleared,
            },
            "assumption": "true seed x image spread 0 (D-153 item 5); tau* from track tau-lexicon",
            "final": not [
                leaf.key
                for leaf in cfg.placeholders()
                if leaf.key.startswith(("split_rule.", "analysis.margins"))
            ],
        }
        (folder / "s1_result.json").write_text(
            json.dumps(result, indent=2, default=float) + "\n", "utf-8"
        )
        print(box(result), flush=True)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder, result


def box(result: Mapping[str, Any]) -> str:
    lines = [f"S-1 {result['analysis_id']}: SPLIT {result['split']}"]
    for m, r in result["per_metric"].items():
        a, b = r["n70"], r["n60"]
        lines.append(
            f"  {m}: counts {'yes' if result['counted'][m] else 'NO (D-154)'}; SD_case "
            f"{r['point']['sd_case']:.4f}, rho {r['point']['rho']:.2f}; P10 power "
            f"{a['M']['power_p10']:.3f} at n {a['M']['n']:.0f} / {b['M']['power_p10']:.3f} at n "
            f"{b['M']['n']:.0f}; K {'reach' if a['K']['reachable'] else 'no'}/"
            f"{'reach' if b['K']['reachable'] else 'no'}"
        )
    if not result["final"]:
        lines.append("  NOT FINAL: an S-1 key is not decided (D-094)")
    width = max(len(x) for x in lines)
    border = "+" + "-" * (width + 2) + "+"
    return "\n".join([border, *[f"| {x.ljust(width)} |" for x in lines], border])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.s1", description=__doc__.splitlines()[0])
    p.add_argument("--score", nargs="+", required=True, help="M5 score run IDs (V passes)")
    p.add_argument("--gates", required=True, help="vlsft.p9gates analysis ID")
    p.add_argument("--grid", required=True, help="vlsft.s1_grid analysis ID")
    p.add_argument("--refpool", required=True, help="vlsft.refpool analysis ID")
    p.add_argument("--s4-bug-hunt-done", action="store_true")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.p7 import groups_of
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        split_folder = M.frozen_split(cfg, root)
        folder, _ = s1_job(
            cfg,
            root,
            score_ids=a.score,
            gates_id=a.gates,
            grid_id=a.grid,
            refpool_id=a.refpool,
            split=groups_of(split_folder),
            split_sha=cfg.get("frozen.split")["sha256"],
            s4_cleared=a.s4_bug_hunt_done,
        )
    except (S1Error, StatsError, FileNotFoundError, KeyError) as e:
        print(f"S-1 STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
