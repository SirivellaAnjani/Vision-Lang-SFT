"""tests/score: M5 scoring tests (DLProject planning/specs/M5.md v1.0 §6; D-172).

- Core tests import only the standard library, NumPy, PyYAML and ``vlsft``; they run on the laptop,
  in CI ``fast`` and in ``server-mimic``.
- Shell tests carry ``@pytest.mark.radeval`` and import RadEval, torch or scikit-learn only inside
  the test body, because CI still imports deselected test files (spec §2.3).
- Rule: no code of ours ever does ``import tests...``; RadEval's wheel installs a top-level
  ``tests`` package (spec §2.3).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCORE_DIR = REPO / "score"
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))
