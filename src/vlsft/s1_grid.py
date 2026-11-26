"""D-153's power table for S-1, built once before V is scored (track m6, plan v2 step 5).

An analysis job (rule 27): simulates D-130's two-leg power on the (u, rho) grid at the nominal
test sizes n^70 = |T20| and n^60 = |T20| + |T10| from the frozen split, and writes
``power_table.npz`` (u grid, rho grid, one table per n) plus ``power_table.json``. ``vlsft.s1``
reads it at P8 and records its hash.

Grid keys ``split_rule.power_grid.sd_case`` / ``resid_share`` are the user's (proposal:
``research/d153_power_grid_values_choice.md``); while they are ``???`` the job refuses before it
creates a folder. The sd_case grid is in u = SD_case / (delta_m * sqrt(n_m)) units (scale-free
in delta, near-constant in n: that file §3.1-3.2), so one table serves all three primaries.

    python -m vlsft.s1_grid
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs
from vlsft.config import Config, MissingValueError
from vlsft.seeds import stream
from vlsft.stats.errors import StatsError
from vlsft.stats.s1power import grid_values, power_table

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("s1_grid")
U_UNIT = "SD_case/(delta_m*sqrt(n_m))"
TABLE = "power_table.npz"


def grid_spec(cfg: Config) -> tuple[np.ndarray, np.ndarray, int]:
    """The u grid, the rho grid and the draws, checked (refuses on ``???``)."""
    sd = cfg.get("split_rule.power_grid.sd_case")
    rho = cfg.get("split_rule.power_grid.resid_share")
    if sd.get("unit") != U_UNIT:
        raise StatsError(f"split_rule.power_grid.sd_case unit must be {U_UNIT!r}, got {sd}")
    u, r = grid_values(sd), grid_values(rho)
    if u[0] != 0.0 or r[0] != 0.0 or r[-1] != 1.0:
        raise StatsError("the grids must start at u 0 and cover rho 0..1")
    draws = int(cfg.get("split_rule.power_grid_draws"))
    if draws < int(cfg.get("split_rule.power_grid_draws_min")):
        raise StatsError(f"{draws} draws is below D-153's minimum")
    return u, r, draws


def nominal_n(split: dict[int, tuple[str, int]]) -> tuple[int, int]:
    t20 = sum(1 for s, _ in split.values() if s == "T20")
    t10 = sum(1 for s, _ in split.values() if s == "T10")
    if not t20 or not t10:
        raise StatsError("the split has no T20 or T10 cases")
    return t20, t20 + t10


def grid_job(
    cfg: Config,
    root: Path,
    *,
    split: dict[int, tuple[str, int]],
    split_sha: str,
    split_source: str,
) -> tuple[Path, dict[str, Any]]:
    u, r, draws = grid_spec(cfg)  # before any folder: an open key never leaves a failed job
    alpha = float(cfg.get("split_rule.alpha_step"))
    n70, n60 = nominal_n(split)
    analysis_id = runs.build_analysis_id(phase="pilot", what="s1grid")
    folder = runs.create_job_folder(root / "analysis", analysis_id)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=analysis_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": split_sha},
            determinism="seed stream power_grid/simulation (D-158)",
        )
        runs.write_sources(folder, [split_source])  # the P0b run that froze the split
        rng = stream(cfg, "power_grid", "simulation")
        t0 = time.time()
        tables = {}
        for name, n in (("n70", n70), ("n60", n60)):
            tables[name] = power_table(n, u, r, draws, rng, alpha)
            log.info("table %s (n %d) done at %.0f s", name, n, time.time() - t0)
        np.savez(
            folder / TABLE,
            u_grid=u,
            rho_grid=r,
            n_values=np.array([n70, n60]),
            power_n70=tables["n70"],
            power_n60=tables["n60"],
        )
        sha = hashlib.sha256((folder / TABLE).read_bytes()).hexdigest()
        result = {
            "check": "s1_grid",
            "analysis_id": analysis_id,
            "n70": n70,
            "n60": n60,
            "draws": draws,
            "alpha_step": alpha,
            "u_points": len(u),
            "rho_points": len(r),
            "table_sha256": sha,
            "seconds": round(time.time() - t0, 1),
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mcse_at_0.8": float(np.sqrt(0.8 * 0.2 / draws)),
        }
        (folder / "power_table.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        print(f"S-1 power table {analysis_id}: n70 {n70}, n60 {n60}, {draws} draws, sha {sha[:12]}")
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
    p = argparse.ArgumentParser(prog="python -m vlsft.s1_grid", description=__doc__.splitlines()[0])
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft.p7 import groups_of
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")  # arm-independent keys only (S-1 reads the image arm, D-145)
    root = a.server_root or Path(cfg.get("paths.server_root"))
    try:
        grid_spec(cfg)
        split_folder = M.frozen_split(cfg, root)
        grid_job(
            cfg,
            root,
            split=groups_of(split_folder),
            split_sha=cfg.get("frozen.split")["sha256"],
            split_source=(split_folder / "SOURCE").read_text("utf-8").strip(),
        )
    except (MissingValueError, StatsError) as e:
        print(f"S-1 GRID STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
