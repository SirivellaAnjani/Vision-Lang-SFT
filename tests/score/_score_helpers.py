"""Shared helpers for tests/score (M5 spec §6), imported by basename (tests/ has no __init__.py).

Importing this module puts ``<repo>/score`` on ``sys.path`` so ``vlsft_score`` imports, as
``score/score.py`` does on the server (spec §2.2). Every test file in tests/score imports it
before ``vlsft_score``. There is no tests/score/conftest.py: a second ``conftest`` module would
shadow tests/conftest.py, which other tests import by name (``from conftest import leaf``).

- Core tests import only the standard library, NumPy, PyYAML and ``vlsft``.
- Shell tests carry ``@pytest.mark.radeval`` and import RadEval, torch or scikit-learn inside the
  test body, because CI still imports deselected files (spec §2.3).
- No code of ours does ``import tests...``: RadEval's wheel installs a top-level ``tests``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "score") not in sys.path:
    sys.path.insert(0, str(REPO / "score"))
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEXT_RULES = REPO / "tests" / "fixtures" / "text_rules.json"  # M1's shared fixture (D-174)


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def text_rules() -> dict[str, Any]:
    return json.loads(TEXT_RULES.read_text(encoding="utf-8"))


def gen_row(**over: Any) -> dict[str, Any]:
    """A valid schema-v1 generation row (vlsft.schema)."""
    row: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "pilot-gen-A1-s8000-img-20261123-000000-abcdef",
        "parent_run": None,
        "checkpoint": None,
        "arm": "A1",
        "seed": 8000,
        "case_id": "CXR1",
        "split": "V",
        "input_condition": "real",
        "donor_pass": None,
        "donor_case_id": None,
        "frontal_image_id": None,
        "flipped": False,
        "medoid_id": None,
        "output": "No acute disease.",
        "n_new_tokens": 5,
        "hit_cap": False,
        "starts_with_impression_prefix": False,
        "decoding": {"do_sample": False},
        "seconds": 0.5,
    }
    row.update(over)
    return row


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def ref_row(case_id: str, impression: str, slice_: str = "V", group: str = "g1") -> dict:
    return {"case_id": case_id, "slice": slice_, "impression": impression, "group_id": group}


SIG = "Clinically Significant Errors"
INSIG = "Clinically Insignificant Errors"
MATCHED = "Matched Findings"
LETTER_LABELS = (
    "(a) False report of a finding in the candidate",
    "(b) Missing a finding present in the reference",
    "(c) Misidentification of a finding's anatomic location/position",
    "(d) Misassessment of the severity of a finding",
    "(e) Mentioning a comparison that isn't in the reference",
    "(f) Omitting a comparison detailing a change from a prior study",
)


def judge_text(
    sig: Sequence[int] = (0,) * 6,
    insig: Sequence[int] = (0,) * 6,
    matched: int | str = 0,
    *,
    sig_body: str | None = None,
    insig_body: str | None = None,
    matched_body: str | None = None,
) -> str:
    """A judge text in RadEval's template; a ``*_body`` replaces that section's body."""

    def lines(counts: Sequence[int]) -> str:
        return "\n".join(
            f"{label}: {n}." + (" Finding one; Finding two." if n else "")
            for label, n in zip(LETTER_LABELS, counts, strict=True)
        )

    s = sig_body if sig_body is not None else lines(sig)
    i = insig_body if insig_body is not None else lines(insig)
    m = matched_body if matched_body is not None else f"{matched}."
    return f"\nExplanation.\n\n[{SIG}]:\n{s}\n\n[{INSIG}]:\n{i}\n\n[{MATCHED}]:\n{m}"


def basics_for_config(fix: dict[str, Any], nice_to_have: Sequence[str]) -> tuple[list, dict]:
    """T-RE-1's basics metrics and expected values, without nice-to-haves the config dropped.

    D-249 / B76: a nice-to-have that fails a gate is removed from ``scoring.metrics.nice_to_have``
    for every arm; T-RE-1 then leaves it out instead of failing P2's shell tests. Must-haves and
    test-only metrics (``temporal``) always stay.
    """
    from vlsft_score.radeval_run import OPTIONAL_KEYS

    dropped = {m for m in OPTIONAL_KEYS if m not in set(nice_to_have)}
    keys = {OPTIONAL_KEYS[m] for m in dropped}
    metrics = [m for m in fix["metrics"] if m not in dropped]
    expected = {k: v for k, v in fix["expected"].items() if k not in keys}
    return metrics, expected


def config_nice_to_have() -> list[str]:
    import yaml

    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
    return list(base["scoring"]["metrics"]["nice_to_have"]["value"])
