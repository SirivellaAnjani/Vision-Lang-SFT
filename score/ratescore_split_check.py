"""D-249 gate 1 (CI, before any server step): RaTEScore's chain imports and splits sentences.

Imports ``radeval.metrics.RaTEScore`` (medspacy -> PyRuSH -> spaCy -> thinc, the chain that failed
under numpy 2.4.6 with spaCy 3.7.5), then runs RaTEScore's two medspacy pipelines (RadEval
``d412dc2`` ``RaTEScore/utils.py`` and ``score.py``) with its ``sentence_split`` filter on RadEval's
6 ``test_basics`` references, and compares with the splits recorded in the research evidence
(spaCy 3.8.18, byte-identical to the numpy-1 stack for these texts). No model weights are needed.

    uv run --locked --project score python score/ratescore_split_check.py \\
        tests/score/fixtures/ratescore_split_expected.json
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def split_with(nlp: Callable[[str], Any], texts: Sequence[str]) -> list[list[str]]:
    """RaTEScore's ``sentence_split``: medspacy sentences, stripped, kept if >= 3 characters."""
    out = []
    for t in texts:
        sents = [str(s).strip() for s in nlp(t).sents]
        out.append([s for s in sents if len(s.split()) > 0 and len(s) >= 3])
    return out


def compare(got: dict[str, Any], fixture: dict[str, Any]) -> list[str]:
    """Problems (empty: gate 1 passes)."""
    problems = []
    for name, want in fixture["expected"].items():
        if got["pipe_names"].get(name) != fixture["expected_pipe_names"][name]:
            problems.append(f"{name}: pipeline {got['pipe_names'].get(name)}")
        if got["splits"].get(name) != want:
            problems.append(f"{name}: splits differ")
    return problems


def main(argv: list[str] | None = None) -> int:
    path = Path((argv or sys.argv[1:])[0])
    fixture = json.loads(path.read_text(encoding="utf-8"))
    import medspacy
    import numpy
    import radeval.metrics.RaTEScore  # noqa: F401  the import that failed before D-249
    import spacy

    got: dict[str, Any] = {"pipe_names": {}, "splits": {}}
    for name, enable in fixture["pipelines"].items():
        nlp = medspacy.load(medspacy_enable=enable)
        got["pipe_names"][name] = list(nlp.pipe_names)
        got["splits"][name] = split_with(nlp, fixture["texts"])
    problems = compare(got, fixture)
    print(f"numpy {numpy.__version__}, spaCy {spacy.__version__}")
    for p in problems:
        print(f"GATE 1 problem: {p}")
    print(f"GATE 1 (D-249): {'PASS' if not problems else 'FAIL'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
