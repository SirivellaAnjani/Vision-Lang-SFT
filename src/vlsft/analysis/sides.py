"""The rule-based side (laterality) flagger for the reading set (D-165 R3; design
``research/09_method_error_analysis.md`` §3.2 "DEFENSIBLE", lexicon §3.1 from ``01_dataset.md``
§6). It only flags; the human coder decides (§3.2).

- **Names a side** (stratum L membership): any lexicon word anywhere in the text.
- **Side set** (flagging, output vs output): split into clauses at ``.``, ``;`` and ``and``; keep
  positive clauses (no negation trigger before the side word: "no", "without", "negative for",
  "clear", "resolved", "normal"); per clause L, R or B (a bilateral word, or both L and R, or
  "right greater than left" -> B); skip side words in normal-anatomy phrases when the clause holds
  no abnormality word, and in non-chest or film-descriptor clauses ("decubitus", "foot",
  "shoulder").
- **Flagged pair:** the two outputs' side sets differ (SWAP, DROP, ADD or B<->U; §3.2 item 4).
"""

from __future__ import annotations

import re

LEFT = r"left|lul|lll|lingula|lingular"
RIGHT = r"right|rul|rml|rll"
BILATERAL = r"bilateral|bilaterally|bibasilar|bibasal|both|bilat"
_ANY = re.compile(rf"\b({LEFT}|{RIGHT}|{BILATERAL})\b", re.IGNORECASE)
_L = re.compile(rf"\b({LEFT})\b", re.IGNORECASE)
_R = re.compile(rf"\b({RIGHT})\b", re.IGNORECASE)
_B = re.compile(rf"\b({BILATERAL})\b", re.IGNORECASE)
_RGL = re.compile(r"\b(right|left) (is )?greater than (left|right)\b", re.IGNORECASE)
_SPLIT = re.compile(r"[.;]|\band\b", re.IGNORECASE)
_NEG = re.compile(r"\b(no|without|negative for|clear|resolved|normal)\b", re.IGNORECASE)
_ANATOMY = re.compile(
    r"\b(heart border|ventricle|ventricular|atrium|atrial|atrial appendage|hemidiaphragm|"
    r"aortic arch|hilum|hilar|costophrenic)\b",
    re.IGNORECASE,
)
_ABNORMAL = re.compile(
    r"\b(effusions?|opacit(y|ies)|consolidations?|atelectasis|atelectases|pneumothorax|"
    r"nodules?|mass(es)?|infiltrates?|edema|elevat(ed|ion)|scarring|granulomas?|pneumonia|"
    r"fractures?|airspace|enlarge(d|ment)|blunting|thickening|calcifi\w*|lesions?)\b",
    re.IGNORECASE,
)
_SKIP_CLAUSE = re.compile(r"\b(decubitus|foot|feet|shoulders?)\b", re.IGNORECASE)


def names_side(text: str | None) -> bool:
    return bool(text) and bool(_ANY.search(text))


def _clause_side(clause: str) -> str | None:
    if _SKIP_CLAUSE.search(clause):
        return None
    m = _ANY.search(clause)
    if not m:
        return None
    neg = _NEG.search(clause)
    if neg and neg.start() < m.start():
        return None  # a negation trigger before the side word: not a positive clause
    if _ANATOMY.search(clause) and not _ABNORMAL.search(clause):
        return None  # side-bearing normal anatomy with no abnormality word
    if _RGL.search(clause) or _B.search(clause):
        return "B"
    has_l, has_r = bool(_L.search(clause)), bool(_R.search(clause))
    if has_l and has_r:
        return "B"
    return "L" if has_l else "R"


def side_set(text: str | None) -> frozenset[str]:
    if not text:
        return frozenset()
    sides = {_clause_side(c) for c in _SPLIT.split(text)}
    return frozenset(s for s in sides if s is not None)


def flagged(a: str | None, b: str | None) -> bool:
    """§3.2 item 4: the side sets of two outputs differ (SWAP, DROP, ADD or B<->U)."""
    return side_set(a) != side_set(b)
