"""Normal/abnormal labels (M1 spec §2.3; D-039, D-102, D-113, D-174 §4.1).

The primary label is the narrow regex, case-insensitive, on impressions of at most 12
whitespace words: the rule the research numbers used (``research/01_dataset.md`` l.154-155;
``research/tables/template_placement_sim.py`` l.13-14). One function serves the split strata,
the donor passes, the monitor strata and the subgroup stratum.
"""

from __future__ import annotations

import re

NARROW_REGEX = r"\b(no acute|normal chest|no active|negative for acute|no evidence of active)\b"
MAX_WORDS = 12
_NARROW = re.compile(NARROW_REGEX, re.IGNORECASE)

MESH_NORMAL = "normal"
MESH_NO_INDEXING = "No Indexing"
STRATA = ("abnormal_ref", "no_acute_coded", "clean_normal", "unknown")


def is_normal(impression: str) -> bool:
    """The primary label: narrow regex (case-insensitive) and at most 12 whitespace words."""
    return bool(_NARROW.search(impression)) and len(impression.split()) <= MAX_WORDS


def mesh_stratum(impression: str, mesh: str | None) -> str:
    """D-102's secondary 3-level cut, plus the ``unknown`` bin for "No Indexing".

    Read only by the analysis, never by a prompt (D-102, D-041).
    """
    mesh_value = (mesh or "").strip()
    if mesh_value == MESH_NO_INDEXING:
        return "unknown"
    if not is_normal(impression):
        return "abnormal_ref"
    if mesh_value == MESH_NORMAL:
        return "clean_normal"
    return "no_acute_coded"
