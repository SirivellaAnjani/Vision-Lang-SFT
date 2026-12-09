"""D-039's two donor maps on the test set, drawn once (D-158: ``seeds.donor_map`` 7001, use 0
``opposite_label``, use 1 ``same_label``), identical across model seeds (plan sections 7.4, 7.7).

A prep job (rule 27): reads the frozen ``split-v1/split.csv``, deals the opposite-label pass and
the same-label derangement over T20 + T10 (D-196) with ``vlsft.donors`` (hard rules: no
self-donor, no identical image bytes or pixels; soft rules: no same D-037 group, no near-duplicate
pair; D-105's verdict file lists no near-duplicate pair, so none is barred, D-182), and writes
``donor_map_opposite_label.csv`` and ``donor_map_same_label.csv`` (``donors.DONOR_FIELDS``) with
their SHA-256 in ``donor_maps.json``. Generation (donor passes) and ``vlsft.nll`` (donor
conditions) read the maps from this run's folder.

    python -m vlsft.donor_maps [--server-root /data/DLproject]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import donors, manifest, runs
from vlsft.seeds import stream

REPO = Path(__file__).resolve().parents[2]
TEST_SLICES = ("T20", "T10")
FILES = {p: f"donor_map_{p}.csv" for p in donors.PASSES}
log = logging.getLogger("donor_maps")


def build_maps(
    split_rows: Sequence[Mapping[str, str]], rngs: Mapping[str, Any]
) -> dict[str, donors.DonorMap]:
    items = donors.items_from_split([dict(r) for r in split_rows], set(TEST_SLICES))
    if not items:
        raise donors.DonorError("no test cases in split.csv")
    return {
        "opposite_label": donors.opposite_label_pass(items, rngs["opposite_label"]),
        "same_label": donors.same_label_pass(items, rngs["same_label"]),
    }


def read_map(path: Path) -> dict[str, dict[str, str]]:
    """recipient uid -> its row (``donor_uid``, ``pass``, ``direction``, ...)."""
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {r["recipient_uid"]: r for r in rows}
    if len(out) != len(rows):
        raise donors.DonorError(f"{path}: a recipient appears twice")
    return out


def maps_job(cfg: Any, root: Path, split_folder: Path, split_sha: str) -> Path:
    run_id = runs.build_run_id(
        phase="main",
        stage="prep",
        arm="A1",
        seed=cfg.get("seeds.donor_map"),
        variant="donormap",
        cfg6=cfg.cfg6(),
    )
    folder = runs.create_job_folder(root / "runs", run_id)
    handler = manifest.setup_job_logging(folder)
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split/SHA256SUMS": split_sha},
            determinism="seed stream donor_map/opposite_label and /same_label (D-158)",
        )
        with (split_folder / "split.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rngs = {p: stream(cfg, "donor_map", p) for p in donors.PASSES}
        maps = build_maps(rows, rngs)
        out: dict[str, Any] = {"seed": cfg.get("seeds.donor_map"), "files": {}}
        for p, m in maps.items():
            text = donors.donor_map_csv(m, cfg.get("seeds.donor_map"), p)
            (folder / FILES[p]).write_text(text, encoding="utf-8", newline="\n")
            out["files"][FILES[p]] = hashlib.sha256(text.encode()).hexdigest()
            out[p] = {
                "n": len(m.pairs),
                "caps": m.caps,
                "tries": m.tries,
                "repaired": m.repaired,
                "soft_violations": sum(not x.soft_ok for x in m.pairs),
            }
        (folder / "donor_maps.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")
        print(f"donor maps {run_id}: {json.dumps({p: out[p]['n'] for p in maps})}", flush=True)
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return folder


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.donor_maps", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import model as M
    from vlsft import paths
    from vlsft.train import load_cfg

    cfg = load_cfg("A1")
    root = paths.resolve_server_root(cfg, a.server_root)
    split_folder = M.frozen_split(cfg, root)
    folder = maps_job(cfg, root, split_folder, cfg.get("frozen.split")["sha256"])
    print(f"donor maps job {folder}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
