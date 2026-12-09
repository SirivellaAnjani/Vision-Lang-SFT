"""The job manifest, written first into each job folder (M0 spec §2.3; D-094, D-143, D-144).

Never dumps the environment: ``env.sh`` exports ``WANDB_API_KEY`` (plan v6.9). Only the named,
non-secret variables in ``RECORDED_ENV_VARS`` are read, one by one.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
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

RECORDED_ENV_VARS = (
    "HF_HUB_OFFLINE",
    "HF_HOME",
    "CUDA_VISIBLE_DEVICES",
    "WANDB_MODE",
    "TZ",
    "VLSFT_SERVER_ROOT",
    "SLURM_JOB_ID",
    "SLURM_CLUSTER_NAME",
)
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
    "keys_read.json",
)
FINAL_FILES = ("seed_uses.json",)
# W&B-key-like assignments in free text (spec M3); exact secret values are redacted too.
KEY_ASSIGNMENT_RE = re.compile(r"(?i)((?:wandb[_-]?)?api[_-]?key\s*[=:]\s*['\"]?)[^\s'\"]+")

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


class ManifestError(RuntimeError):
    """The manifest can't record what the job ran with; the job must not start."""


def _git(repo: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=60
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        raise ManifestError(f"git {' '.join(args)} failed in {repo}: {detail or exc}") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ManifestError(f"git {' '.join(args)} failed in {repo}: {exc}") from exc
    return out.stdout


def code_txt(repo: Path) -> str:
    """Commit, status and diff. A job without a known commit must not start (review M-3)."""
    commit = _git(repo, "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ManifestError(f"no commit hash from git in {repo}: {commit!r}")
    return (
        f"commit: {commit}\n"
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
    extra_meta: Mapping[str, Any] | None = None,
) -> None:
    """Write the manifest files into a freshly created job folder, before any work.

    ``extra_meta``: job-specific keys added to ``run_meta.json`` (e.g. F5's input condition);
    they may not replace a standard key."""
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
    clash = set(extra_meta or {}) & set(meta)
    if clash:
        raise ValueError(f"extra_meta may not replace run_meta keys {sorted(clash)}")
    meta.update(extra_meta or {})
    (folder / "run_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_keys_read(folder, cfg)  # rewritten at the end; present even if the job dies


def write_keys_read(folder: Path, cfg: Config) -> None:
    (folder / "keys_read.json").write_text(
        json.dumps(sorted(cfg.keys_read), indent=2) + "\n", encoding="utf-8"
    )


def finalize_manifest(folder: Path, cfg: Config) -> None:
    """At the end of a job (also a failed one): every key read (C10) and every seed use drawn."""
    write_keys_read(folder, cfg)
    uses = {purpose: sorted(names) for purpose, names in sorted(cfg.seed_uses.items())}
    (folder / "seed_uses.json").write_text(json.dumps(uses, indent=2) + "\n", encoding="utf-8")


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


_ABSENT = object()


def _value(entry: Any) -> Any:
    if isinstance(entry, Mapping) and "status" in entry and "value" in entry:
        return entry["value"]
    return entry


def diff_manifests(a: Path, b: Path) -> list[str]:
    """Keys whose *value* differs between two job folders' resolved configs (D-094).

    A change of status, source or another label alone is not a value change (review M-5).
    """
    fa, fb = load_resolved(a), load_resolved(b)
    return sorted(
        k for k in set(fa) | set(fb) if _value(fa.get(k, _ABSENT)) != _value(fb.get(k, _ABSENT))
    )


def runs_to_rerun(changed: Iterable[str], folders: Iterable[Path]) -> list[Path]:
    """Job folders that read a changed key (D-094's re-run rule). Deliberately conservative.

    - A failed job (``STATUS`` "failed: ...") feeds no result, so it is skipped.
    - A folder without ``keys_read.json`` is listed: over-listing costs a re-run, while
      under-listing could leave a stale number (review M-5).
    """
    changed_set = set(changed)
    out = []
    for folder in folders:
        status_file = folder / "STATUS"
        if status_file.is_file() and status_file.read_text(encoding="utf-8").startswith("failed"):
            continue
        keys_file = folder / "keys_read.json"
        if not keys_file.is_file():
            out.append(folder)
            continue
        if set(json.loads(keys_file.read_text(encoding="utf-8"))) & changed_set:
            out.append(folder)
    return sorted(out)


def redact(text: str) -> str:
    """Remove secret values and W&B-key-like assignments from text (spec M3).

    The secret values are read at call time, so a key set after logging starts is still caught.
    """
    for name in SECRET_ENV_VARS:
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, REDACTED)
    return KEY_ASSIGNMENT_RE.sub(lambda m: m.group(1) + REDACTED, text)


class RedactingFormatter(logging.Formatter):
    """Redacts the whole formatted record, tracebacks and stack info included (review M-1).

    Formatting errors happen inside ``Handler.emit``, which reports them instead of raising
    into the caller (review m-4).
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_job_logging(folder: Path) -> logging.Handler:
    """Send this process's logs to ``log.txt`` in the job folder, secrets redacted."""
    handler = logging.FileHandler(folder / "log.txt", encoding="utf-8")
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    return handler
