"""Post-training integrity and A100-vs-H100 scientific parity gate for DRAC main runs.

Runs on CPU (even on the Fir login node — zero torch import, stdlib only) to verify all 11
main training runs + all 11 F5 NLL runs archived under ``--runs-dir`` before proceeding to
Stage V / Stage T or publishing results.

Checks enforced:
  1. Completeness: all 11 required (arm, seed, merger_lr) training runs + 11 paired F5 NLL runs
     have ``STATUS == done`` and all 10 half-epoch checkpoints (``checkpoint-60``..``600``).
  2. Code & hardware symmetry: all 22 runs share ONE identical ``code.txt`` commit, clean
     ``env.txt`` torch/package provenance (zero ``+computecanada`` wheels), and identical GPU
     hardware across all 11 training runs (zero mixed A100/H100 or MIG/full mixing).
  3. Exact parameter & gradient wiring (catches optimizer/DeepSpeed/PEFT/data bugs):
     - ``trainable == 66,642,176`` (A1) / ``29,933,568`` (Bt)
     - ``first_step_grads`` exact: 504/252/504 LoRA, 5/5 merger (A1) or 0/0 (Bt), 0 vision
     - ``first_epoch_target_tokens == 30,791`` (exact split/collator/label parity)
     - ``loss_finite == True`` and ``merger_frac_changed > 0.99`` (A1)
  4. Scientific parity against the university A100-80GB reference (``20261201-*``):
     - ``eval_loss["0"]`` within ``2.4446 +/- 0.025`` (A1) / ``2.5577 +/- 0.025`` (Bt)
     - ``min(eval_loss)`` within ``[0.80, 0.98]``
     - ``grad_norm_p90`` within ``[1.8, 3.0]``
  5. Optional ``--check-sha256``: verifies ``ARCHIVE_SHA256SUMS`` integrity on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_ITEMS: list[tuple[str, int, float | None]] = [
    ("A1", 1000, 1e-5),
    ("A1", 2000, 1e-5),
    ("A1", 3000, 1e-5),
    ("A1", 4000, 1e-5),
    ("A1", 5000, 1e-5),
    ("Bt", 1000, None),
    ("Bt", 2000, None),
    ("Bt", 3000, None),
    ("Bt", 4000, None),
    ("Bt", 5000, None),
    ("A1", 1000, 1e-4),  # D-055 sensitivity
]

EXPECTED_CKPTS = [f"checkpoint-{step}" for step in range(60, 601, 60)]
REF_EVAL0 = {"A1": 2.4446, "Bt": 2.5577}
EVAL0_TOL = 0.025
REF_TARGET_TOKENS = 30791
MLR_RE = re.compile(r"-mlr(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)-")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_commit(folder: Path) -> str:
    p = folder / "code.txt"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("commit:"):
            return line.split(":", 1)[1].strip()
    return ""


def _read_env_fields(folder: Path) -> tuple[str, str, list[str]]:
    """Return (gpus_str, torch_str, leaked_computecanada_pkgs) from env.txt."""
    p = folder / "env.txt"
    if not p.is_file():
        return "", "", []
    gpus, torch_s = "", ""
    leaked: list[str] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("gpus:"):
            gpus = line.split(":", 1)[1].strip()
        elif line.startswith("torch:"):
            torch_s = line.split(":", 1)[1].strip()
        elif "computecanada" in line.lower():
            leaked.append(line.strip())
    return gpus, torch_s, leaked


def _verify_sha256sums(folder: Path) -> list[str]:
    sums_file = folder / "ARCHIVE_SHA256SUMS"
    if not sums_file.is_file():
        return [f"{folder.name}: missing ARCHIVE_SHA256SUMS"]
    errs: list[str] = []
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        target = folder / rel.lstrip("*./")
        if not target.is_file():
            errs.append(f"{folder.name}: missing archived file {rel}")
            continue
        h = hashlib.sha256()
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            errs.append(f"{folder.name}: sha256 mismatch on {rel}")
    return errs


def _item_key(arm: str, seed: int, merger_lr: float | None) -> str:
    if arm == "A1" and merger_lr is not None and abs(merger_lr - 1e-5) > 1e-12:
        return f"{arm}:s{seed}:mlr={merger_lr:g}"
    return f"{arm}:s{seed}"


def verify_runs(
    runs_dir: Path, *, check_sha256: bool = False, require_ckpts_on_disk: bool = True
) -> tuple[list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []

    if not runs_dir.is_dir():
        return [f"runs_dir does not exist: {runs_dir}"], rows

    # Index all STATUS==done train runs and paired F5 NLL runs
    train_by_item: dict[str, list[Path]] = {}
    for d in sorted(runs_dir.glob("main-train-*")):
        st = d / "STATUS"
        if not (d.is_dir() and st.is_file() and st.read_text(encoding="utf-8").strip() == "done"):
            continue
        ts_path = d / "train_summary.json"
        sd_path = d / "seeds.json"
        if not (ts_path.is_file() and sd_path.is_file()):
            continue
        ts = _read_json(ts_path)
        sd = _read_json(sd_path)
        arm = str(ts.get("arm", ""))
        seed = int(sd.get("run_seed", -1))
        if arm == "A1":
            mm = MLR_RE.search(d.name)
            eff_mlr: float | None = float(mm.group(1)) if mm else 1e-5
        else:
            eff_mlr = None
        key = _item_key(arm, seed, eff_mlr)
        train_by_item.setdefault(key, []).append(d)

    nll_by_train: dict[str, list[Path]] = {}
    for d in sorted(runs_dir.glob("main-nll-*")):
        st = d / "STATUS"
        rm_path = d / "run_meta.json"
        if not (
            d.is_dir()
            and st.is_file()
            and st.read_text(encoding="utf-8").strip() == "done"
            and rm_path.is_file()
        ):
            continue
        meta = _read_json(rm_path)
        parent = str(meta.get("parent_run") or "")
        if parent:
            nll_by_train.setdefault(parent, []).append(d)

    commits: set[str] = set()
    gpus: set[str] = set()
    torches: set[str] = set()

    for arm, seed, mlr in REQUIRED_ITEMS:
        key = _item_key(arm, seed, mlr)
        candidates = train_by_item.get(key, [])
        if not candidates:
            errors.append(f"[{key}] MISSING completed main-train run")
            continue
        tr_dir = candidates[-1]
        ts = _read_json(tr_dir / "train_summary.json")

        commit = _read_commit(tr_dir)
        if commit:
            commits.add(commit)
        gpu_s, torch_s, leaked = _read_env_fields(tr_dir)
        if gpu_s:
            gpus.add(gpu_s)
        if torch_s:
            torches.add(torch_s)
        if leaked:
            errors.append(f"[{key}] Alliance +computecanada wheel leaked: {leaked[:3]}")

        # 1. Parameter count & gradient wiring
        want_trainable = 66642176 if arm == "A1" else 29933568
        if ts.get("trainable") != want_trainable:
            errors.append(f"[{key}] trainable={ts.get('trainable')} != expected {want_trainable}")
        fsg = ts.get("first_step_grads") or {}
        want_fsg = {
            "lora_grad_not_none": 504,
            "lora_grad_nonzero": 252,
            "lora_total": 504,
            "merger_with_grad": 5 if arm == "A1" else 0,
            "merger_total": 5 if arm == "A1" else 0,
            "vision_with_grad": 0,
        }
        if fsg != want_fsg:
            errors.append(f"[{key}] first_step_grads mismatch: {fsg} != {want_fsg}")
        if ts.get("loss_finite") is not True:
            errors.append(f"[{key}] loss_finite is not True: {ts.get('loss_finite')}")
        if ts.get("first_epoch_target_tokens") != REF_TARGET_TOKENS:
            errors.append(
                f"[{key}] first_epoch_target_tokens={ts.get('first_epoch_target_tokens')} "
                f"!= {REF_TARGET_TOKENS}"
            )
        if arm == "A1":
            mfc = float(ts.get("merger_frac_changed") or 0.0)
            if mfc < 0.99:
                errors.append(f"[{key}] merger_frac_changed={mfc:.4f} < 0.99")

        # 2. Checkpoints
        listed_ckpts = sorted(ts.get("checkpoints") or [])
        if listed_ckpts != sorted(EXPECTED_CKPTS):
            errors.append(f"[{key}] checkpoint list mismatch: {listed_ckpts}")
        if require_ckpts_on_disk:
            ckpt_root = tr_dir / "checkpoints"
            missing_disk = [c for c in EXPECTED_CKPTS if not (ckpt_root / c).is_dir()]
            if missing_disk:
                errors.append(f"[{key}] checkpoints missing on disk: {missing_disk}")

        # 3. Scientific parity bounds (vs university A100 reference)
        ev = ts.get("eval_loss") or {}
        e0 = float(ev.get("0", "nan"))
        emin = min(float(v) for v in ev.values()) if ev else float("nan")
        gn90 = float(ts.get("grad_norm_p90", "nan"))
        if abs(e0 - REF_EVAL0[arm]) > EVAL0_TOL:
            errors.append(
                f"[{key}] eval_loss[0]={e0:.4f} outside A100 ref "
                f"{REF_EVAL0[arm]:.4f} +/- {EVAL0_TOL}"
            )
        if not (0.80 <= emin <= 0.98):
            errors.append(f"[{key}] min(eval_loss)={emin:.4f} outside [0.80, 0.98]")
        if not (1.8 <= gn90 <= 3.0):
            errors.append(f"[{key}] grad_norm_p90={gn90:.3f} outside [1.8, 3.0]")

        # 4. Paired F5 NLL run
        nll_cands = nll_by_train.get(tr_dir.name, [])
        nll_name = ""
        if not nll_cands:
            errors.append(f"[{key}] MISSING paired completed main-nll run for {tr_dir.name}")
        else:
            nll_dir = nll_cands[-1]
            nll_name = nll_dir.name
            nll_commit = _read_commit(nll_dir)
            if nll_commit:
                commits.add(nll_commit)
            if check_sha256:
                errors.extend(_verify_sha256sums(nll_dir))

        if check_sha256:
            errors.extend(_verify_sha256sums(tr_dir))

        rows.append(
            {
                "item": key,
                "train_run": tr_dir.name,
                "nll_run": nll_name,
                "e0": e0,
                "emin": emin,
                "gn90": gn90,
                "wall_min": round(float(ts.get("sec_per_step_wall", 0.0)) * 600.0 / 60.0, 1),
                "peak_gib": ts.get("peak_allocated_gib"),
            }
        )

    if len(commits) > 1:
        errors.append(f"CODE PIN DRIFT: multiple commits across runs: {sorted(commits)}")
    if len(gpus) > 1:
        errors.append(f"HARDWARE MIXING: multiple GPU models across runs: {sorted(gpus)}")
    if len(torches) > 1:
        errors.append(f"TORCH DRIFT: multiple torch builds across runs: {sorted(torches)}")

    return errors, rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", type=Path, required=True, help="Path to archive/runs or runs/")
    p.add_argument(
        "--check-sha256",
        action="store_true",
        help="Verify ARCHIVE_SHA256SUMS on every train and NLL folder (slower)",
    )
    p.add_argument(
        "--no-disk-ckpts",
        action="store_true",
        help="Skip on-disk checkpoint-* check (for summary-only results repo)",
    )
    args = p.parse_args(argv)

    errors, rows = verify_runs(
        args.runs_dir,
        check_sha256=args.check_sha256,
        require_ckpts_on_disk=not args.no_disk_ckpts,
    )

    print(f"{'ITEM':<18} {'E0':>7} {'MIN_V':>7} {'GN90':>6} {'WALLm':>6} {'PEAK_G':>7}  TRAIN_RUN")
    print("-" * 92)
    for r in rows:
        print(
            f"{r['item']:<18} {r['e0']:>7.4f} {r['emin']:>7.4f} {r['gn90']:>6.3f} "
            f"{r['wall_min']:>6.1f} {r['peak_gib']!s:>7}  {r['train_run']}"
        )

    if errors:
        print(f"\nFAIL ({len(errors)} issue(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"\nPASS: all {len(rows)}/11 main-train + F5 NLL runs verified & within parity bounds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
