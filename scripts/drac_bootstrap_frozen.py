"""Rebuild and SHA-verify frozen inputs (split-v1, monitor_ids-v1, medoid-v1) on DRAC.

Runs P0a -> P0b -> freeze split-v1 & monitor_ids-v1 -> medoid rank -> medoid pick -> freeze
medoid-v1 against the SHA-verified local Open-i shards, writes the canonical original ``SOURCE``
run IDs so ``SHA256SUMS`` is directly comparable to ``configs/base.yaml``'s pinned hashes, and
**fails closed** if a single byte diverges from the university server's frozen artifacts.

Usage (inside a DRAC CPU Slurm job, offline):
    python scripts/drac_bootstrap_frozen.py --server-root "$ACTIVE_ROOT"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from vlsft import frozen, paths  # noqa: E402
from vlsft.config import load_config  # noqa: E402

# Canonical original SOURCE run IDs recorded in configs/base.yaml (D-182, D-185).
CANONICAL_SOURCES: dict[str, str] = {
    "split": "pilot-p0b-all-s42-split-20261123-160847-7d30d9",
    "monitor_ids": "pilot-p0b-all-s42-split-20261123-160847-7d30d9",
    "medoid": "pilot-prep-all-s42-medoid-pick-20261125-063317-45ef92",
}
# Canonical medoid-rank parent run ID embedded inside medoid.json ("rank_run") on the
# university server (select_medoid.py:266). All 25 other fields in medoid.json are deterministic.
CANONICAL_MEDOID_RANK_RUN = "pilot-prep-all-s42-medoid-rank-20261123-195858-afdec5"


def freeze_with_canonical_source(
    *,
    run_folder: Path,
    preset: str,
    processed_root: Path,
    version: int,
    expected_sha256: str,
    canonical_source: str | None = None,
) -> tuple[Path, str]:
    """Freeze ``preset`` from ``run_folder``, normalize ``SOURCE``, and verify pinned SHA-256.

    If the target ``<preset>-v<version>`` already exists and already passes ``frozen.load_frozen``
    against ``expected_sha256``, return it immediately without rewriting.
    """
    target = processed_root / f"{preset}-v{version}"
    if target.is_dir():
        frozen.load_frozen(processed_root, preset, version, expected_sha256)
        return target, expected_sha256

    files = list(frozen.PRESETS[preset])
    folder, _pin = frozen.freeze(
        run_folder=run_folder,
        files=files,
        processed_root=processed_root,
        name=preset,
        version=version,
    )
    source_id = canonical_source or CANONICAL_SOURCES[preset]
    if preset == "medoid":
        med_path = folder / "medoid.json"
        med_data = json.loads(med_path.read_text(encoding="utf-8"))
        med_data["rank_run"] = CANONICAL_MEDOID_RANK_RUN
        med_path.write_text(
            json.dumps(med_data, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
    (folder / frozen.SOURCE_FILE).write_text(source_id + "\n", encoding="utf-8")
    (folder / frozen.SUMS_FILE).write_text(frozen.sums_text(folder), encoding="utf-8")
    actual_sha = frozen.sha256_file(folder / frozen.SUMS_FILE)
    if actual_sha != expected_sha256:
        shutil.rmtree(folder)
        raise frozen.HashMismatchError(
            f"{preset}-v{version} rebuilt on DRAC does NOT match configs/base.yaml pin!\n"
            f"  actual   SHA256SUMS: {actual_sha}\n"
            f"  expected SHA256SUMS: {expected_sha256}\n"
            f"  source run folder  : {run_folder}\n"
            "Removed mismatched folder; inspect library versions (scikit-learn/numpy/pillow)."
        )
    frozen.load_frozen(processed_root, preset, version, expected_sha256)
    return folder, actual_sha


def _newest_run(runs_dir: Path, prefix: str, before: set[str]) -> Path:
    found = sorted(
        p
        for p in runs_dir.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and p.name not in before
    )
    if len(found) != 1:
        raise RuntimeError(
            f"expected 1 new {prefix}* run in {runs_dir}, found {[p.name for p in found]}"
        )
    return found[0]


def _run_module(module: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"=== running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(f"{module} failed with exit code {proc.returncode}")


def bootstrap(server_root: Path, *, configs_dir: Path | None = None) -> dict[str, str]:
    """Run P0a, P0b, medoid rank/pick (skipping already-verified frozen dirs) and verify hashes."""
    cfg_dir = configs_dir or (REPO / "configs")
    cfg = load_config(
        cfg_dir / "base.yaml", cfg_dir / "arms" / "A1.yaml", stage="pilot", pilot=True
    )
    paths.make_skeleton(server_root)
    processed = server_root / "data" / "processed"
    runs_dir = server_root / "runs"

    pins = {name: cfg.get(f"frozen.{name}") for name in ("split", "monitor_ids", "medoid")}
    verified: dict[str, str] = {}

    need_p0 = not (
        (processed / f"split-v{pins['split']['version']}").is_dir()
        and (processed / f"monitor_ids-v{pins['monitor_ids']['version']}").is_dir()
    )
    if need_p0:
        before = {p.name for p in runs_dir.iterdir() if p.is_dir()}
        _run_module(
            "vlsft.prepare_data",
            ["--stage", "p0a", "--server-root", str(server_root), "--configs", str(cfg_dir)],
        )
        p0a = _newest_run(runs_dir, "pilot-p0a-", before)
        before.add(p0a.name)
        _run_module(
            "vlsft.prepare_data",
            [
                "--stage",
                "p0b",
                "--parent",
                p0a.name,
                "--server-root",
                str(server_root),
                "--configs",
                str(cfg_dir),
            ],
        )
        p0b = _newest_run(runs_dir, "pilot-p0b-", before)
        for name in ("split", "monitor_ids"):
            pin = pins[name]
            _, sha = freeze_with_canonical_source(
                run_folder=p0b,
                preset=name,
                processed_root=processed,
                version=int(pin["version"]),
                expected_sha256=pin["sha256"],
            )
            verified[name] = sha
    else:
        for name in ("split", "monitor_ids"):
            pin = pins[name]
            frozen.load_frozen(processed, name, int(pin["version"]), pin["sha256"])
            verified[name] = pin["sha256"]

    med_pin = pins["medoid"]
    med_dir = processed / f"medoid-v{med_pin['version']}"
    if not med_dir.is_dir():
        before = {p.name for p in runs_dir.iterdir() if p.is_dir()}
        _run_module(
            "vlsft.select_medoid",
            ["--stage", "rank", "--server-root", str(server_root), "--configs", str(cfg_dir)],
        )
        rank_run = _newest_run(runs_dir, "pilot-prep-", before)
        before.add(rank_run.name)
        _run_module(
            "vlsft.select_medoid",
            [
                "--stage",
                "pick",
                "--parent",
                rank_run.name,
                "--server-root",
                str(server_root),
                "--configs",
                str(cfg_dir),
            ],
        )
        pick_run = _newest_run(runs_dir, "pilot-prep-", before)
        _, sha = freeze_with_canonical_source(
            run_folder=pick_run,
            preset="medoid",
            processed_root=processed,
            version=int(med_pin["version"]),
            expected_sha256=med_pin["sha256"],
        )
        verified["medoid"] = sha
    else:
        frozen.load_frozen(processed, "medoid", int(med_pin["version"]), med_pin["sha256"])
        verified["medoid"] = med_pin["sha256"]

    return verified


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--configs", type=Path, default=REPO / "configs")
    a = p.parse_args(argv)
    cfg = load_config(
        a.configs / "base.yaml", a.configs / "arms" / "A1.yaml", stage="pilot", pilot=True
    )
    root = paths.resolve_server_root(cfg, a.server_root)
    verified = bootstrap(root, configs_dir=a.configs)
    print("DRAC frozen bootstrap OK (all SHA256SUMS match configs/base.yaml):")
    print(json.dumps(verified, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
