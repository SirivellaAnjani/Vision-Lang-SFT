"""Named text normalisations: one function per use, never a shared cleaner (M1 spec §2.4; B14).

- ``model_input_text`` (D-104 item 1): whitespace only, for findings and targets in every arm.
- ``group_key_text`` (D-037 as clarified by D-174 §4.8): the duplicate-group key.
- ``distinct_output_key`` (D-104 item 3): the same rule, under its own name.
- ``strip_xxxx`` (D-091; D-174 §4.6): copy measures only. Scoring uses M5's own copy (D-172);
  both test suites assert ``tests/fixtures/text_rules.json``.

Scoring's whitespace normaliser is M5's ``normalize_ws`` (D-172); it is the same rule as
``model_input_text``.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:])")
XXXX = "XXXX"
GROUP_KEY_RULE = "non_word_to_space_lower_collapse"  # D-174 §4.8 (config name)


def model_input_text(text: str) -> str:
    """Strip, then collapse every run of whitespace to one space. Nothing else changes."""
    return _WS.sub(" ", text).strip()


def is_empty_text(text: str | None) -> bool:
    """True for null or whitespace-only text (the cohort rule's "empty")."""
    return text is None or model_input_text(text) == ""


def group_key_text(text: str) -> str:
    """Lowercase; replace every non-word character with a space; collapse whitespace.

    The exact rule every simulation behind D-089, D-099 and D-118 used
    (``research/tables/template_placement_sim.py`` l.12). ``XXXX`` stays (as ``xxxx``).
    """
    return _WS.sub(" ", _NON_WORD.sub(" ", text.lower())).strip()


def distinct_output_key(text: str) -> str:
    """The distinct-output / S-memo matcher: the D-037 key rule with ``XXXX`` kept (D-104)."""
    return _WS.sub(" ", _NON_WORD.sub(" ", text.lower())).strip()


def strip_xxxx(text: str) -> str:
    """D-091's strip: delete each substring ``XXXX``, collapse whitespace, re-attach ``.,;:``.

    Text with no ``XXXX`` comes back unchanged (D-091: unmasked impressions keep their " .").
    """
    if XXXX not in text:
        return text
    out = text.replace(XXXX, "")
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    return _WS.sub(" ", out).strip()
