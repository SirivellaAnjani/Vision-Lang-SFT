"""The scoring job: run ID, job folder, STATUS, manifest, device pinning (M5 spec §3.7; D-144)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from vlsft.config import Config
from vlsft.frozen import sha256_file
from vlsft.manifest import write_manifest
from vlsft.runs import build_run_id, create_job_folder, set_status

DETERMINISM = (
    "scoring: GREEN greedy (do_sample=False), fp16, batch scoring.green.batch_size on one card; "
    "identical scored strings share one cached score (D-104, D-172 R5)"
)


class JobError(RuntimeError):
    """The scoring job can't start as set up."""


def set_visible_devices(device: str) -> str:
    """Pin the card before torch loads (spec §2.2): ``cuda:N`` → ``CUDA_VISIBLE_DEVICES=N``."""
    m = re.fullmatch(r"cuda:(\d+)", device)
    if m is None:
        raise ValueError(f"scoring.device {device!r} is not 'cuda:<n>'")
    if "torch" in sys.modules:
        raise JobError("torch is already imported; CUDA_VISIBLE_DEVICES would be ignored")
    os.environ["CUDA_VISIBLE_DEVICES"] = m.group(1)
    return m.group(1)


def score_run_id(
    *,
    phase: str,
    arms: Sequence[str],
    seed: int | None,
    variant: str,
    cfg6: str,
    now: datetime | None = None,
) -> str:
    """``<phase>-score-<arms>-s<seed>-<variant>-<stamp>-<cfg6>``; seed 0 for unseeded inputs."""
    arm = "".join(dict.fromkeys(arms)) or "pairs"
    return build_run_id(
        phase=phase,
        stage="score",
        arm=arm,
        seed=0 if seed is None else seed,
        variant=variant,
        cfg6=cfg6,
        now=now,
    )


ANNOUNCE_ENV = "VLSFT_JOB_ANNOUNCE"


def _failure_text(exc: BaseException) -> str:
    first = (str(exc).strip().splitlines() or [""])[0].strip()
    return f"failed: {type(exc).__name__}" + (f": {first}" if first else "")


@contextmanager
def run_unique_job(
    parent: Path, make_id: Callable[[], str], *, retries: int = 0
) -> Iterator[tuple[str, Path]]:
    """Claim a unique job folder (retrying on 1-second timestamp collision when parallel)."""
    parent_p = Path(parent)
    for attempt in range(retries + 1):
        job_id = make_id()
        try:
            folder = create_job_folder(parent_p, job_id)
            break
        except FileExistsError:
            if attempt >= retries:
                raise
            time.sleep(1.05)
    try:
        announce = os.environ.get(ANNOUNCE_ENV)
        if announce:
            Path(announce).write_text(str(folder) + "\n", encoding="utf-8")
        yield job_id, folder
    except BaseException as exc:
        set_status(folder, _failure_text(exc))
        raise
    set_status(folder, "done")


@contextmanager
def run_job(parent: Path, job_id: str) -> Iterator[Path]:
    """Create the job folder (fail-if-exists); STATUS ends ``done`` or ``failed: ...``.

    If ``VLSFT_JOB_ANNOUNCE`` names a file, the folder's path is written there at once, so a
    driver that has to stop this process (a stall, CLAUDE.md rule 36) can mark the folder failed
    instead of leaving it at ``running``, which blocks the guarded pull and the push.
    """
    with run_unique_job(parent, lambda: job_id, retries=0) as (_, folder):
        yield folder


def write_score_manifest(
    folder: Path,
    cfg: Config,
    *,
    run_id: str,
    repo: Path,
    inputs: Mapping[str, Path],
    parent_runs: Sequence[str],
    caches_read: Sequence[tuple[Path, str]],
    extra: Mapping[str, Any] | None = None,
) -> None:
    sums = {name: sha256_file(Path(p)) for name, p in inputs.items()}
    for path, digest in caches_read:
        sums[f"cache_from/{Path(path).parent.name}/{Path(path).name}"] = digest
    parents = sorted(set(parent_runs))
    write_manifest(
        folder,
        cfg,
        run_id=run_id,
        repo=repo,
        run_seed=None,
        inputs_sha256=sums,
        determinism=DETERMINISM,
        parent_run=",".join(parents) or None,
    )
    record = {
        "parent_runs": parents,
        "caches_read": [{"path": str(p), "sha256": d} for p, d in caches_read],
        **(extra or {}),
    }
    with (Path(folder) / "score_inputs.json").open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
