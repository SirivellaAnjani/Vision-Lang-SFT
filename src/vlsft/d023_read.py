"""The D-023 validation pilot's "reachable" read (D-231; track m6, 2026-11-27).

An analysis job (rule 27). It reads M5 score runs (``scores.jsonl``) of the image arm's V passes,
conditions ``real`` and ``no_image`` (type (i), D-145), for the three primaries:

- ``--mode final``: the final models' five seeds (``seeds.main``). **Binding**: M labels the
  headline claim, K the narrower claim (D-231 items 1-3). Refuses unless the frozen code hash
  (``split_rule.d023.code_sha256``, D-231 item 8) matches the files that compute the numbers;
- ``--mode p8``: P8's two pilot seeds (``seeds.pilot``), with D-114 item 3's projection to five
  seeds. **Report-only**: it never decides (D-231 item 2). P8's driver doesn't call it; it runs
  alone on P8's score folders.

Per primary: complete cases (scored in all runs, D-130), n = round_half_up((|T20| + |T10|) x the
complete share) (D-231 item 3; m6 reading: whole cases), 10,000 case-bootstrap redraws (binding)
plus the duplicate-group bootstrap (reported), the D-130 two-part power simulated at n with
100,000 draws from seed 7006 (D-231 item 4), the self-check first (a failure stops the job before
any label), then M, K and the report-only rows (item 5). See ``vlsft.stats.reach``.

Writes ``analysis/<phase>-d023read-<time>/``: ``d023_result.json``, ``self_check.json``,
``d023_replicates.npz``, ``SOURCES`` and the manifest.

    python -m vlsft.d023_read --mode final --score <id> [<id> ...]
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import inspect
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from vlsft import manifest, runs
from vlsft.config import Config
from vlsft.seeds import USE_INDEX, stream
from vlsft.stats.errors import StatsError
from vlsft.stats.reach import (
    SE_PCT,
    five_seed_point,
    five_seed_weighted,
    metric_read,
    round_half_up,
    seed_shift_power,
    two_seed_point,
)
from vlsft.stats.resample import draw_indices
from vlsft.stats.s1power import (
    RealisedNPower,
    draw_stats,
    grid_values,
    self_check,
)
from vlsft.stats.s1rule import case_weights, group_weights, weighted_sd_rho

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("d023_read")
PRIMARIES = ("rougeL_f1", "radgraph_partial", "green_sig_count")  # D-146
CONDITIONS = ("real", "no_image")
REACHABILITY = "procedure_aware_p10_power_ge_0.80"  # D-153 item 3, D-231
MODES = ("final", "p8")
# D-231 item 8: every file whose code computes a number in this read (LF-normalised SHA-256).
FROZEN_FILES = (
    "src/vlsft/d023_read.py",
    "src/vlsft/stats/reach.py",
    "src/vlsft/stats/s1power.py",
)
# Shared modules: only the functions this read uses are pinned, so an unrelated edit elsewhere in
# the module doesn't trip the freeze.
FROZEN_FUNCTIONS = (
    "vlsft.stats.s1rule:seed_pair",
    "vlsft.stats.s1rule:weighted_sd_rho",
    "vlsft.stats.s1rule:case_weights",
    "vlsft.stats.s1rule:group_weights",
    "vlsft.stats.resample:draw_indices",
    "vlsft.seeds:stream",
    "vlsft.seeds:seed_sequence",
    "vlsft.seeds:_spawn_index",
)
FROZEN_SEED_USES = (
    ("power_grid", "d023_label"),
    ("power_grid", "d023_seed_shift"),
    ("bootstrap", "d023_case_bootstrap"),
)
# Every config value the read uses (rule check F1, 2026-11-27); the pin key itself is excluded.
FROZEN_CONFIG = (
    "split_rule.reachability",
    "split_rule.se_percentile",
    "split_rule.multiplier",
    "split_rule.alpha_step",
    "split_rule.power_grid_draws",
    "split_rule.power_grid_draws_min",
    "split_rule.power_grid.resid_share",
    "split_rule.d023.read",
    "split_rule.d023.rho_estimator",
    "split_rule.d023.bootstrap",
    "split_rule.d023.n_rule",
    "split_rule.d023.seed_bound_level",
    "split_rule.d023.power_levels",
    "split_rule.d023.k_multipliers",
    "split_rule.d023.true_effect_fractions",
    "split_rule.d023.seed_shift_sd_points",
    "split_rule.d023.self_check",
    "seeds.power_grid",
    "seeds.bootstrap",
    "seeds.main",
    "seeds.pilot",
    "analysis.margins.primary",
    "scoring.forms",
)
# Open keys that don't touch this read: the u grid is ablation A20's (D-231).
NOT_READ = ("split_rule.power_grid.sd_case",)


class D023Error(RuntimeError):
    """The inputs don't make one clean D-023 read."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _h(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def code_sha256(cfg: Config, repo: Path = REPO) -> dict[str, str]:
    """The D-231 item 8 fingerprint ("the script, seed and library versions frozen"):

    - SHA-256 of each frozen file and frozen function's source (LF-normalised);
    - SHA-256 of the config values this read uses (``FROZEN_CONFIG``, the pin itself excluded);
    - the spawn indices of the three seed uses it draws from;
    - the NumPy and SciPy versions, as strings.
    """
    out = {rel: _h((repo / rel).read_bytes().decode("utf-8")) for rel in FROZEN_FILES}
    for ref in FROZEN_FUNCTIONS:
        mod, name = ref.split(":")
        out[ref] = _h(inspect.getsource(getattr(importlib.import_module(mod), name)))
    values = {k: cfg.peek(k) for k in FROZEN_CONFIG}
    out["config_values"] = _h(json.dumps(values, sort_keys=True, default=str))
    out["seed_uses"] = json.dumps(
        {f"{p}/{u}": USE_INDEX[p][u] for p, u in FROZEN_SEED_USES}, sort_keys=True
    )
    out["numpy"] = np.__version__
    out["scipy"] = scipy.__version__
    return out


def check_freeze(cfg: Config, repo: Path = REPO) -> dict[str, str]:
    """Final mode: the frozen fingerprint must match what runs (D-231 item 8)."""
    pin = cfg.get("split_rule.d023.code_sha256")  # MissingValueError while "???"
    now = code_sha256(cfg, repo)
    if dict(pin) != now:
        bad = sorted(k for k in set(pin) | set(now) if pin.get(k) != now.get(k))
        raise D023Error(f"code differs from the D-231 freeze (split_rule.d023.code_sha256): {bad}")
    return now


def score_cells(
    rows: Sequence[Mapping[str, Any]], *, form: str, seeds: Sequence[int]
) -> dict[tuple[int, str], dict[str, Mapping[str, Any]]]:
    """(seed, condition) -> case_id -> score row; the image arm, V, the primary form."""
    cells: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        if r.get("form") != form:
            continue
        if r.get("arm") != "A1" or r.get("split") != "V" or r.get("donor_pass") is not None:
            raise D023Error(
                f"score row outside the read's inputs: {r.get('run_id')} {r.get('arm')}"
            )
        key = (int(r["seed"]), str(r["input_condition"]))
        if key[0] not in seeds or key[1] not in CONDITIONS:
            raise D023Error(f"unexpected seed/condition {key} in {r.get('run_id')}")
        cell = cells.setdefault(key, {})
        if str(r["case_id"]) in cell:
            raise D023Error(f"case {r['case_id']} twice in cell {key}")
        cell[str(r["case_id"])] = r
    want = {(s, c) for s in seeds for c in CONDITIONS}
    if set(cells) != want:
        raise D023Error(f"cells {sorted(cells)}, need {sorted(want)}")
    return cells


def delta_matrix(
    cells: Mapping[tuple[int, str], Mapping[str, Mapping[str, Any]]],
    metric: str,
    v_ids: Sequence[str],
    seeds: Sequence[int],
) -> tuple[list[str], np.ndarray, float]:
    """Complete cases (scored in every run), the (n x S) matrix of Delta = real - no_image, and
    the share of V cases left out."""

    def val(cell: Mapping[str, Mapping[str, Any]], c: str) -> float:
        v = cell.get(c, {}).get(metric)
        return math.nan if v is None else float(v)

    keep = [
        c
        for c in v_ids
        if all(math.isfinite(val(cells[(s, k)], c)) for s in seeds for k in CONDITIONS)
    ]
    d = np.array(
        [[val(cells[(s, "real")], c) - val(cells[(s, "no_image")], c) for s in seeds] for c in keep]
    ).reshape(len(keep), len(seeds))
    return keep, d, 1.0 - len(keep) / len(v_ids)


def _open_keys(cfg: Config) -> list[str]:
    return [
        leaf.key
        for leaf in cfg.placeholders()
        if leaf.key.startswith(("split_rule.", "analysis.margins", "seeds."))
        and leaf.key not in NOT_READ
    ]


def d023_job(
    cfg: Config,
    root: Path,
    *,
    mode: str,
    score_ids: Sequence[str],
    split: Mapping[int, tuple[str, int]],
    split_sha: str,
    repo: Path = REPO,
) -> tuple[Path, dict[str, Any]]:
    if mode not in MODES:
        raise D023Error(f"mode {mode!r}; known {MODES}")
    if cfg.get("split_rule.reachability") != REACHABILITY:
        raise D023Error("split_rule.reachability changed; the code implements D-231's P10 >= 0.80")
    if float(cfg.get("split_rule.se_percentile")) != SE_PCT:
        raise D023Error("split_rule.se_percentile changed; the code implements K's P90 (D-114)")
    code = check_freeze(cfg, repo) if mode == "final" else code_sha256(cfg, repo)
    d023 = {
        k: cfg.get(f"split_rule.d023.{k}")
        for k in (
            "seed_bound_level",
            "power_levels",
            "k_multipliers",
            "true_effect_fractions",
            "seed_shift_sd_points",
            "self_check",
        )
    }
    for k in ("read", "rho_estimator", "bootstrap", "n_rule"):
        cfg.get(f"split_rule.d023.{k}")  # recorded as read; the code implements these values
    seeds = (
        list(cfg.get("seeds.main"))
        if mode == "final"
        else sorted(cfg.get("seeds.pilot"), reverse=True)
    )
    form = cfg.get("scoring.forms")["primary"]
    rows: list[dict[str, Any]] = []
    for sid in score_ids:
        folder = root / "runs" / sid
        if runs.read_status(folder) != runs.DONE:
            raise D023Error(f"{sid}: STATUS is not done")
        for line in (folder / "scores.jsonl").read_text("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    cells = score_cells(rows, form=form, seeds=seeds)
    v_ids = sorted(str(u) for u, (s, _) in split.items() if s == "V")
    n_test = sum(1 for s, _ in split.values() if s in ("T20", "T10"))
    margins = cfg.get("analysis.margins.primary")
    alpha = float(cfg.get("split_rule.alpha_step"))
    draws = int(cfg.get("split_rule.power_grid_draws"))
    if draws < int(cfg.get("split_rule.power_grid_draws_min")):
        raise StatsError(f"power_grid_draws {draws} below the minimum")
    rho_grid = grid_values(cfg.get("split_rule.power_grid.resid_share"))
    B = int(cfg.get("split_rule.d023.bootstrap")["resamples"])
    multiplier = float(cfg.get("split_rule.multiplier"))
    fractions = [float(c) for c in d023["true_effect_fractions"]]
    sc = d023["self_check"]
    ana = root / "analysis"
    analysis_id = runs.build_analysis_id(
        phase="main" if mode == "final" else "pilot", what="d023read"
    )
    folder = runs.create_job_folder(ana, analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        inputs = {"split/SHA256SUMS": split_sha}
        inputs |= {f"{s}/scores.jsonl": _sha(root / "runs" / s / "scores.jsonl") for s in score_ids}
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=repo,
            run_seed=None,
            inputs_sha256=inputs,
            determinism=(
                "seed streams power_grid/d023_label, power_grid/d023_seed_shift, "
                "bootstrap/d023_case_bootstrap (D-158, D-231)"
            ),
        )
        runs.write_sources(folder, list(score_ids))
        rng_boot = stream(cfg, "bootstrap", "d023_case_bootstrap")
        prep: dict[str, dict[str, Any]] = {}
        checks: dict[str, Any] = {}
        # 1. Per primary: data, simulation, self-check. No label before every check passes.
        degenerate: dict[str, dict[str, Any]] = {}
        for m in PRIMARIES:
            keep, d, f_m = delta_matrix(cells, m, v_ids, seeds)
            n_unr = n_test * (1 - f_m)
            n = round_half_up(n_unr)
            # Missing scores are an input failure, never a label (re-check N1): stop the read.
            if len(keep) < 3:
                raise D023Error(f"{m}: {len(keep)} complete V cases (scores missing); not read")
            # D-209's reading carried over: a constant Delta (or SD_case 0) is "degenerate,
            # undetermined"; the other primaries are still read (check F4). "Zero" means below
            # 1e-12 of the score scale (at least 1), so float noise counts too (re-check N3).
            level = float(d023["seed_bound_level"])
            tiny = 1e-12 * max(float(np.max(np.abs(d))), 1.0)  # float noise on the score scale
            point: dict[str, Any] = {}
            if float(np.ptp(d)) <= tiny:
                why = "Delta is constant over every complete case and seed"
            else:
                point = five_seed_point(d, level) if mode == "final" else two_seed_point(d, level)
                why = "" if point["sd_case"] > tiny else "SD_case is 0 on V"
            if why:
                degenerate[m] = {
                    "degenerate": True,
                    "label": "undetermined (degenerate)",
                    "reason": why,
                    "n_complete_V": len(keep),
                    "f_missing": f_m,
                    "n_unrounded": n_unr,
                }
                continue
            st = draw_stats(
                n,
                draws,
                stream(cfg, "power_grid", "d023_label"),
                shift_rng=stream(cfg, "power_grid", "d023_seed_shift"),
            )
            delta = float(margins[m])
            x_pt = delta / point["sd_case"]
            rows_sc = self_check(
                st,
                n,
                alpha,
                x_values=[x_pt / float(f) for f in sc["spread_factors"]]
                + [float(v) / math.sqrt(n) for v in sc["x_sqrt_n"]],
                rho_values=sc["rho"],
                effects=sc["effects"],
                max_rate=float(sc["max_pass_rate"]),
            )
            checks[m] = {"n": n, "rows": rows_sc, "ok": all(r["ok"] for r in rows_sc)}
            prep[m] = {
                "keep": keep,
                "d": d,
                "f_m": f_m,
                "n": n,
                "n_unr": n_unr,
                "point": point,
                "st": st,
                "delta": delta,
            }
        (folder / "self_check.json").write_text(json.dumps(checks, indent=2) + "\n", "utf-8")
        failed = [m for m, c in checks.items() if not c["ok"]]
        if failed:
            raise D023Error(
                f"self-check failed for {failed}: a pass rate at a true effect of +-delta is above "
                f"{sc['max_pass_rate']} (D-231 item 4); no label is read"
            )
        # 2. Labels and report-only rows.
        per_metric: dict[str, Any] = {}
        reps: dict[str, Any] = {"bootstrap_seed": np.array([cfg.get("seeds.bootstrap")])}
        for m in PRIMARIES:
            if m in degenerate:
                per_metric[m] = degenerate[m]
                continue
            p = prep[m]
            d, n, delta, point = p["d"], p["n"], p["delta"], p["point"]
            groups = np.array([split[int(c)][1] for c in p["keep"]])
            idx_case = draw_indices(rng_boot, len(p["keep"]), B)
            idx_group = draw_indices(rng_boot, len(np.unique(groups)), B)
            wc, wg = case_weights(len(d), idx_case), group_weights(groups, idx_group)
            if mode == "final":
                sd_b, rho_b = five_seed_weighted(d, wc)
                sd_g, rho_g = five_seed_weighted(d, wg)
            else:
                sd_b, rho_b = weighted_sd_rho(d[:, 0], d[:, 1], wc)
                sd_g, rho_g = weighted_sd_rho(d[:, 0], d[:, 1], wg)
            power = RealisedNPower.build(p["st"], n, rho_grid, alpha, effects=(0.0, *fractions))
            shift_power = functools.partial(
                seed_shift_power,
                p["st"],
                power,
                alpha=alpha,
                delta=delta,
                sd_b=sd_b,
                rho_b=rho_b,
                sd_points=int(d023["seed_shift_sd_points"]),
            )

            res = metric_read(
                point,
                sd_b,
                rho_b,
                sd_g,
                rho_g,
                delta=delta,
                n=n,
                n_unrounded=p["n_unr"],
                power=power,
                seed_shift_power=shift_power,
                alpha=alpha,
                multiplier=multiplier,
                power_levels=d023["power_levels"],
                k_multipliers=d023["k_multipliers"],
                effect_fractions=fractions,
            )
            res |= {"f_missing": p["f_m"], "n_complete_V": len(p["keep"])}
            per_metric[m] = res
            reps |= {f"{m}__sd_case": sd_b, f"{m}__rho": rho_b}
        np.savez(folder / "d023_replicates.npz", **reps)
        open_keys = _open_keys(cfg)
        result = {
            "check": "d023_read",
            "analysis_id": analysis_id,
            "mode": mode,
            "binding": mode == "final",
            "report_only": mode != "final",
            "decision": "D-231",
            "seeds": seeds,
            "alpha_step": alpha,
            "k_multiplier": multiplier,
            "draws": draws,
            "n_test": n_test,
            "per_metric": per_metric,
            "self_check_ok": bool(checks) and all(c["ok"] for c in checks.values()),
            "self_check_ran_for": sorted(checks),
            "code_sha256": code,
            "code_frozen": mode == "final",
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
            "assumptions": "D-231 item 7: true seed x image spread 0; true effect 0 (sized by "
            "the report-only rows); independent cases; z case leg; no D-136 group x seed term; "
            "normal data. Optimistic: 'reachable' is a best case.",
            "wording_rule": "D-231 item 6: the label only sets pre-written wording; a test pass "
            "stands whatever the label, a non-pass reads 'undetermined' whatever the label.",
            "open_keys": open_keys,
            "final": not open_keys,
        }
        (folder / "d023_result.json").write_text(
            json.dumps(result, indent=2, default=float) + "\n", "utf-8"
        )
        text = box(result)
        (folder / "d023_summary.txt").write_text(text + "\n", "utf-8")
        print(text, flush=True)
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
    tag = "BINDING" if result["binding"] else "REPORT-ONLY (P8, never decides)"
    k = result["k_multiplier"]
    lines = [f"D-023 read {result['analysis_id']}: {tag}"]
    for m, r in result["per_metric"].items():
        if r.get("degenerate"):
            lines.append(f"  {m}: UNDETERMINED (degenerate: {r['reason']}; D-209's reading)")
            continue
        pt = r["point"]
        te = r["report_only"]["true_effect"]
        lines.append(
            f"  {m}: n {r['n_realised']}, SD_case {pt['sd_case']:.4f}, rho {pt['rho']:.2f}; "
            f"M {'REACHABLE' if r['M']['reachable'] else 'not reachable'} "
            f"(P10 power {r['M']['power_p10']:.3f}); "
            f"K {'REACHABLE' if r['K']['reachable'] else 'not reachable'} "
            f"({k} x P90 SE {k * r['K']['se_p90']:.4f} vs delta {r['delta']})"
        )
        se = r["report_only"]["seed_effect"]
        lines.append(
            "    report-only: M power at "
            + ", ".join(f"mu={c}d {v['M_power_p10']:.3f}" for c, v in te.items())
            + f"; at sigma_s {se['sigma_s_sq']['M_power_p10']:.3f}"
            + f", at its bound {se['sigma_s_sq_bound']['M_power_p10']:.3f}"
        )
        if r["m_without_k"]:
            lines.append("    CHECK: M reachable but K not (should not happen beyond noise)")
    if not result["final"]:
        lines.append(f"  NOT FINAL: open keys {result['open_keys']} (D-094)")
    width = max(len(x) for x in lines)
    border = "+" + "-" * (width + 2) + "+"
    return "\n".join([border, *[f"| {x.ljust(width)} |" for x in lines], border])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.d023_read", description=__doc__.splitlines()[0]
    )
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--score", nargs="+", required=True, help="M5 score run IDs (A1, V passes)")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--out-file", type=Path, default=None, help="write the job folder path here")
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.config import MissingValueError
    from vlsft.p7 import groups_of
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        split_folder = M.frozen_split(cfg, root)
        folder, _ = d023_job(
            cfg,
            root,
            mode=a.mode,
            score_ids=a.score,
            split=groups_of(split_folder),
            split_sha=cfg.get("frozen.split")["sha256"],
        )
    except (D023Error, StatsError, MissingValueError, FileNotFoundError, KeyError) as e:
        print(f"D-023 READ STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    if a.out_file:
        a.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
