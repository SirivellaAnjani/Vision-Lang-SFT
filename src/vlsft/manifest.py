"""The job manifest, written first into each job folder (M0 spec §2.3; D-094, D-143, D-144).

Never dumps the environment: ``env.sh`` exports ``WANDB_API_KEY`` (plan v6.9). Only the named,
non-secret variables in ``RECORDED_ENV_VARS`` are read, one by one.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from vlsft.config import Config
from vlsft.placeholders import write_run_placeholders
from vlsft.runs import TIMESTAMP_ZONE
from vlsft.seeds import seeds_json

RECORDED_ENV_VARS = ("HF_HUB_OFFLINE", "HF_HOME", "CUDA_VISIBLE_DEVICES", "WANDB_MODE", "TZ")
SECRET_ENV_VARS = ("WANDB_API_KEY",)
REDACTED = "[REDACTED]"

MANIFEST_FILES = (
    "config.resolved.yaml",
    "placeholders.md",
    "code.txt",
    "env.txt",
    "seeds.json",
    "inputs.sha256",
    "run_meta.json",
)
FINAL_FILES = ("keys_read.json",)

# Named slots from considerations B75; M3 fills them.
B75_SLOTS = (
    "chosen_lr",
    "chosen_epoch",
    "gpu_hours",
    "trainable_count",
    "adapter_family",
    "off_settings",
    "lrs",
    "processor_fingerprint",
    "green_revision",
)


def _git(repo: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"(git {' '.join(args)} unavailable: {type(exc).__name__})"
    return out.stdout


def code_txt(repo: Path) -> str:
    return (
        f"commit: {_git(repo, 'rev-parse', 'HEAD').strip()}\n"
        f"--- git status --porcelain ---\n{_git(repo, 'status', '--porcelain')}"
        f"--- git diff ---\n{_git(repo, 'diff')}"
    )


def env_txt() -> str:
    dists = sorted(
        {f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()},
        key=str.lower,
    )
    lines = [
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
    ]
    torch = sys.modules.get("torch")  # never import torch here; record it only if loaded
    if torch is not None:
        lines.append(f"torch: {torch.__version__} cuda {torch.version.cuda}")
        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            lines.append(f"gpus: {names}")
    lines.append("env (named variables only):")
    lines.extend(f"  {name}={os.environ.get(name, '(unset)')}" for name in RECORDED_ENV_VARS)
    lines.append("--- distributions ---")
    lines.extend(dists)
    return "\n".join(lines) + "\n"


def write_manifest(
    folder: Path,
    cfg: Config,
    *,
    run_id: str,
    repo: Path,
    run_seed: int | None,
    inputs_sha256: Mapping[str, str],
    determinism: str,
    parent_run: str | None = None,
    checkpoint: str | None = None,
) -> None:
    """Write the manifest files into a freshly created job folder, before any work."""
    resolved = cfg.to_nested()
    (folder / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=True, allow_unicode=True), encoding="utf-8"
    )
    write_run_placeholders(cfg, folder, run_id)
    (folder / "code.txt").write_text(code_txt(repo), encoding="utf-8")
    (folder / "env.txt").write_text(env_txt(), encoding="utf-8")
    (folder / "seeds.json").write_text(
        json.dumps(seeds_json(cfg, run_seed), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (folder / "inputs.sha256").write_text(
        "".join(f"{h}  {name}\n" for name, h in sorted(inputs_sha256.items())), encoding="utf-8"
    )
    meta: dict[str, Any] = {
        "run_id": run_id,
        "cfg_sha256": cfg.cfg_hash(),
        "parent_run": parent_run,
        "checkpoint": checkpoint,
        "determinism": determinism,
        "pilot": cfg.pilot,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "timestamp_zone": TIMESTAMP_ZONE,
        "b75": dict.fromkeys(B75_SLOTS),
    }
    (folder / "run_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def finalize_manifest(folder: Path, cfg: Config) -> None:
    """Record which keys the job read (C10), at the end of the job."""
    (folder / "keys_read.json").write_text(
        json.dumps(sorted(cfg.keys_read), indent=2) + "\n", encoding="utf-8"
    )


def _flat_values(nested: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, node in nested.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(node, Mapping) and "status" in node and "value" in node:
            out[key] = node
        elif isinstance(node, Mapping):
            out.update(_flat_values(node, key))
        else:
            out[key] = node
    return out


def load_resolved(folder: Path) -> dict[str, Any]:
    text = (folder / "config.resolved.yaml").read_text(encoding="utf-8")
    return _flat_values(yaml.safe_load(text))


def diff_manifests(a: Path, b: Path) -> list[str]:
    """Keys whose value or status differs between two job folders' resolved configs (D-094)."""
    fa, fb = load_resolved(a), load_resolved(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def runs_to_rerun(changed: Iterable[str], folders: Iterable[Path]) -> list[Path]:
    """Job folders whose ``keys_read.json`` names a changed key (D-094's re-run rule)."""
    changed_set = set(changed)
    out = []
    for folder in folders:
        read = set(json.loads((folder / "keys_read.json").read_text(encoding="utf-8")))
        if read & changed_set:
            out.append(folder)
    return sorted(out)


class SecretRedactingFilter(logging.Filter):
    """Replace the exact value of each secret variable in log messages (spec M3)."""

    def __init__(self) -> None:
        super().__init__()
        self._secrets = [v for name in SECRET_ENV_VARS if (v := os.environ.get(name))]

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secrets:
            message = record.getMessage()
            for secret in self._secrets:
                message = message.replace(secret, REDACTED)
            record.msg, record.args = message, None
        return True


def setup_job_logging(folder: Path) -> logging.Handler:
    """Send this process's logs to ``log.txt`` in the job folder, secrets redacted."""
    handler = logging.FileHandler(folder / "log.txt", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(SecretRedactingFilter())
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    return handler
