"""Run and analysis IDs, fail-if-exists job folders, and STATUS (M0 spec §2.2; D-144).

Run ID: ``<phase>-<stage>-<arm>-s<seed>-<variant>-<YYYYMMDD-HHMMSS>-<cfg6>``, at most 64 characters.
Analysis ID: ``<phase>-<what>-<YYYYMMDD-HHMMSS>``. Timestamps are UTC (R3).
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Code pin (D-191 follow-up, track p7-glue, 2026-11-25): a chain fixes the commit it starts on;
# every job refuses to create its folder if the code on disk is at another commit, so a `git pull`
# in the middle of a chain can never make a later step run new code.
CODE_PIN_ENV = "VLSFT_CODE_PIN"
MAX_ID_LENGTH = 64
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
TIMESTAMP_ZONE = "UTC"

PHASE_RE = re.compile(r"^(pilot|fixes|main|run2|ablA\d+[a-z]?|a\d+[a-z]?|x[a-z0-9]+)$")
_SHORT_ABL_RE = re.compile(r"^a\d+[a-z]?$")
STAGE_RE = re.compile(r"^[a-z][a-z0-9]*$")  # prep, train, gen, score, or a check tag (p1, p5, ssd)
ARM_RE = re.compile(r"^[A-Za-z0-9]+$")
VARIANT_RE = re.compile(r"^[A-Za-z0-9]+(-[A-Za-z0-9]+)*$")
WHAT_RE = re.compile(r"^[a-z0-9]+$")
CFG6_RE = re.compile(r"^[0-9a-f]{6}$")

# Rule 36 (track main-gen-score): a driver that watches a job sets this to a file; every job folder
# created in that process is appended to it, so a stopped job's folder can be marked failed.
# The same variable as score/vlsft_score/job.py's announce (which writes one path).
ANNOUNCE_ENV = "VLSFT_JOB_ANNOUNCE"
STATUS_FILE = "STATUS"
SOURCES_FILE = "SOURCES"
RUNNING = "running"
DONE = "done"


class RunIdError(ValueError):
    """A run or analysis ID breaks D-144's name rules."""


def utc_stamp(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise RunIdError("timestamps must be timezone-aware (UTC)")
    return now.astimezone(UTC).strftime(TIMESTAMP_FORMAT)


def _check(name: str, value: str, pattern: re.Pattern[str]) -> None:
    if not pattern.match(value):
        raise RunIdError(f"{name} {value!r} doesn't match {pattern.pattern}")


def build_run_id(
    *,
    phase: str,
    stage: str,
    arm: str,
    seed: int,
    variant: str,
    cfg6: str,
    now: datetime | None = None,
) -> str:
    """Build a run ID; ``cfg6`` comes from the config *before* the run ID is added (C11)."""
    _check("phase", phase, PHASE_RE)
    _check("stage", stage, STAGE_RE)
    _check("arm", arm, ARM_RE)
    _check("variant", variant, VARIANT_RE)
    _check("cfg6", cfg6, CFG6_RE)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise RunIdError(f"seed {seed!r} is not a non-negative integer")
    run_id = f"{phase}-{stage}-{arm}-s{seed}-{variant}-{utc_stamp(now)}-{cfg6}"
    if len(run_id) > MAX_ID_LENGTH:
        raise RunIdError(f"run ID has {len(run_id)} characters (max {MAX_ID_LENGTH}): {run_id}")
    return run_id


_PHASE_STAGE = {"pilot": "pilot", "fixes": "fixes", "main": "main", "run2": "run2"}


def check_phase_matches_stage(phase: str, stage: str) -> None:
    """The run ID's phase must match the config's ``run.stage`` (review m-10).

    ``abl<A#>`` needs stage ``ablation``; ``x<tag>`` (extra runs between phases) is allowed in
    any stage.
    """
    _check("phase", phase, PHASE_RE)
    if phase.startswith("x"):
        return
    expected = (
        "ablation"
        if (phase.startswith("abl") or _SHORT_ABL_RE.fullmatch(phase))
        else _PHASE_STAGE[phase]
    )
    if stage != expected:
        raise RunIdError(f"phase {phase!r} needs run.stage {expected!r}, got {stage!r}")


def build_analysis_id(*, phase: str, what: str, now: datetime | None = None) -> str:
    _check("phase", phase, PHASE_RE)
    _check("what", what, WHAT_RE)
    analysis_id = f"{phase}-{what}-{utc_stamp(now)}"
    if len(analysis_id) > MAX_ID_LENGTH:
        raise RunIdError(f"analysis ID has {len(analysis_id)} characters (max {MAX_ID_LENGTH})")
    return analysis_id


def create_job_folder(parent: Path, job_id: str) -> Path:
    """Create ``parent/job_id`` fail-if-exists and mark it running (R5, R7).

    ``parent`` (``runs/`` or ``analysis/``) must already exist; the skeleton creates it.
    """
    if not parent.is_dir():
        raise FileNotFoundError(f"{parent} doesn't exist; the server skeleton creates it")
    check_code_pin()  # before any folder exists: a refused job leaves nothing behind
    folder = parent / job_id
    folder.mkdir(exist_ok=False)
    set_status(folder, RUNNING)
    announce = os.environ.get(ANNOUNCE_ENV, "").strip()
    if announce:  # rule 36: a watching driver can mark this folder failed if it stops the job
        with Path(announce).open("a", encoding="utf-8") as fh:
            fh.write(f"{folder}\n")
    return folder


class CodePinError(RuntimeError):
    """The code on disk is not at the commit this chain was pinned to (a pull mid-chain)."""


def code_head(repo: Path = REPO) -> str:
    """The commit checked out in the code repo; raises if git can't say."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise CodePinError(f"can't read the code commit in {repo}: {e}") from e
    if not re.fullmatch(r"[0-9a-f]{40}", out):
        raise CodePinError(f"can't read the code commit in {repo}: {out!r}")
    return out


def check_code_pin(repo: Path = REPO) -> None:
    """Refuse when ``VLSFT_CODE_PIN`` is set and the checked-out commit differs from it."""
    pin = os.environ.get(CODE_PIN_ENV, "").strip().lower()
    if not pin:
        return
    if not re.fullmatch(r"[0-9a-f]{7,40}", pin):
        raise CodePinError(f"{CODE_PIN_ENV}={pin!r} is not a commit hash (7-40 hex characters)")
    head = code_head(repo)
    if not head.startswith(pin):
        raise CodePinError(
            f"STOP: code/ is at {head[:12]} but this chain started on {pin[:12]}; "
            "a git pull happened mid-chain. Nothing was run. Start a new chain "
            f"(its first line re-pins; or `unset {CODE_PIN_ENV}`)."
        )


def pin_code(repo: Path = REPO) -> str:
    """Pin this process and every child it starts to the current commit (unless already pinned)."""
    if not os.environ.get(CODE_PIN_ENV, "").strip():
        os.environ[CODE_PIN_ENV] = code_head(repo)
    check_code_pin(repo)
    return os.environ[CODE_PIN_ENV]


def set_status(folder: Path, status: str) -> None:
    """Write STATUS: ``running``, ``done`` or ``failed: <reason>`` (R7)."""
    if status not in (RUNNING, DONE) and not re.match(r"^failed: \S.*$", status):
        raise ValueError(f"bad STATUS {status!r}; use running, done or 'failed: <reason>'")
    (folder / STATUS_FILE).write_text(status + "\n", encoding="utf-8")


def read_status(folder: Path) -> str:
    return (folder / STATUS_FILE).read_text(encoding="utf-8").strip()


def write_sources(folder: Path, run_ids: Iterable[str]) -> None:
    """An analysis folder's SOURCES file: every run ID it read (R4)."""
    ids = sorted(set(run_ids))
    if not ids:
        raise ValueError("an analysis must name at least one source run")
    (folder / SOURCES_FILE).write_text("\n".join(ids) + "\n", encoding="utf-8")
