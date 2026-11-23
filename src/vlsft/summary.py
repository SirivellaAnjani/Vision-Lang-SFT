"""The P-check summary printer (M0 spec §2.9, C12; plan §4 S6).

A fixed-format block, one line per check, then the run ID; the exit code is 0 only if every
check passed. A pass judged on a non-final threshold prints ``PASS (provisional threshold)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vlsft.config import Config

PASS = "PASS"
PROVISIONAL = "PASS (provisional threshold)"
FAIL = "FAIL"
# M1 (S4 review m-2, MJ-3): verdicts that don't fail the run but must not read as PASS.
NOT_RUN = "NOT RUN"  # a report that could not run (e.g. a missing tokenizer)
FALLBACK = "FALLBACK (your sign-off)"  # D-089 item 4: no draw passed; least deviation kept
VERDICTS = (PASS, PROVISIONAL, FAIL, NOT_RUN, FALLBACK)


@dataclass(frozen=True)
class CheckResult:
    check: str  # e.g. "P4"
    arm: str
    verdict: str  # PASS, PROVISIONAL or FAIL
    detail: str = ""


def threshold_verdict(cfg: Config, threshold_key: str, passed: bool) -> str:
    """FAIL, PASS, or PASS (provisional threshold) when the threshold key isn't final (C12)."""
    leaf = cfg.leaf(threshold_key)
    if leaf is None:
        raise KeyError(f"{threshold_key} is not a labelled threshold key")
    cfg.get(threshold_key)  # records the read; raises if the threshold is missing
    if not passed:
        return FAIL
    return PASS if leaf.is_final else PROVISIONAL


def render_summary(run_id: str, results: Sequence[CheckResult]) -> str:
    if not results:
        raise ValueError("no check results to summarise")
    lines = ["=== P-check summary ==="]
    for r in results:
        if r.verdict not in VERDICTS:
            raise ValueError(f"bad verdict {r.verdict!r}")
        lines.append(f"{r.check} {r.arm} {r.verdict}" + (f" | {r.detail}" if r.detail else ""))
    lines.append(f"run: {run_id}")
    return "\n".join(lines) + "\n"


def exit_code(results: Sequence[CheckResult]) -> int:
    return 0 if results and all(r.verdict != FAIL for r in results) else 1
