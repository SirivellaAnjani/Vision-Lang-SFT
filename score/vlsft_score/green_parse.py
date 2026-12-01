"""GREEN judge text → counts, by a strict template (M5 spec §3.3, §5 C2; D-077, D-080, D-283).

Rules per section (``parse_rule = strict_template_v2``, D-283):
1. Header missing → ``parse_failure``. For ``sig`` and ``insig`` (on both ``ok`` and ``no_errors``
   branches), the next non-whitespace text immediately after the section body MUST be the next
   fixed header (``[Clinically Insignificant Errors]:`` after ``sig``; ``[Matched Findings]:``
   after ``insig``); otherwise ``parse_failure`` (blocks end-of-text truncation, mid-section
   blank-line splits, and blank-line splits after "None.").
2. Single-line body (``len(lines) == 1``) matching the section's ``none_pattern`` with no count
   lines → ``no_errors``, value 0. A body that only *starts with* "No" (RadEval's test: "Note:",
   "Normal", "None of...", multi-line prose, or "No ..." followed by counts) is a
   ``parse_failure``.
3. Error sections: ``ok`` if 1..6 distinct markers (a)-(f) appear, each at the start of a line,
   covering every non-empty body line (``len(markers) == len(lines)``), each with a readable count
   in RadEval's format (``: <n>.``) and no second counted marker later on the same line; omitted
   categories count as 0 (matching RadEval). RadEval's numeric markers (1)-(6) are read the same
   way, only when no lettered marker exists (as in RadEval).
4. Matched findings: ``ok`` if the body starts with an integer followed by a period.
Everything else is missing, never 0 (D-080).

Equality guarantee: whenever a value is returned, it equals RadEval's own parse of the same text.
The section regex, the marker regexes and the count regex are RadEval's (``green.py`` @ d412dc2,
``parse_error_counts``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

PARSE_RULE = "strict_template_v2"
SIG = "Clinically Significant Errors"
INSIG = "Clinically Insignificant Errors"
MATCHED = "Matched Findings"
SECTIONS = {"sig": SIG, "insig": INSIG, "matched": MATCHED}
_NEXT_HEADER = {SIG: INSIG, INSIG: MATCHED}
LETTERS = "abcdef"
DEFAULT_NONE_PATTERNS: Mapping[str, str] = {
    "errors": r"^\s*(?:None\.?\s*$|No\b[^\n]*\berrors?\b)",
    "matched": r"^\s*(?:None\.?\s*$|No\b[^\n]*\bfindings?\b)",
}
MAX_LENGTH = 2048  # RadEval's GREEN.max_length (prompt + answer tokens)

OK, NO_ERRORS, FAILURE = "ok", "no_errors", "parse_failure"
_LETTERED = re.compile(r"\([a-f]\) .*")
_NUMBERED = re.compile(r"\([1-6]\) .*")
_COUNT = re.compile(r"(?<=: )\b\d+\b(?=\.)")
_EXTRA_MARKER = re.compile(r"\([a-f1-6]\)\s[^\n]*:\s+\d+\.")
_MATCHED_COUNT = re.compile(r"^\b\d+\b(?=\.)")
_MATCHED_ANY = re.compile(r"^\b\d+\b(?=\.)", re.MULTILINE)


@dataclass(frozen=True)
class SectionParse:
    status: str
    value: int | None
    sub_counts: tuple[int, ...] = ()
    sentences: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeOutput:
    """One judgement: the cleaned completion RadEval returns, and its token counts."""

    text: str
    prompt_tokens: int | None = None
    judge_tokens: int | None = None


def _section_match(text: str, header: str) -> re.Match[str] | None:
    return re.search(rf"\[{re.escape(header)}\]:\s*(.*?)(?:\n\s*\n|\Z)", text, re.DOTALL)


def _at_line_start(body: str, start: int) -> bool:
    line_start = body.rfind("\n", 0, start) + 1
    return body[line_start:start].strip() == ""


def _compile(patterns: Mapping[str, str]) -> dict[str, re.Pattern[str]]:
    return {k: re.compile(patterns[k], re.IGNORECASE) for k in ("errors", "matched")}


def _sentences_after_count(line: str, count_match: re.Match[str]) -> tuple[str, ...]:
    rest = line[count_match.end() + 1 :]  # skip the period after the count
    parts = (p.strip() for p in rest.split(";"))
    return tuple(p.rstrip(".").strip() for p in parts if p.rstrip(".").strip())


def parse_error_section(text: str, header: str, none_re: re.Pattern[str]) -> SectionParse:
    m = _section_match(text, header)
    if m is None:
        return SectionParse(FAILURE, None)
    next_header = _NEXT_HEADER.get(header)
    if next_header is not None and not text[m.end() :].lstrip().startswith(f"[{next_header}]:"):
        return SectionParse(FAILURE, None)
    body = m.group(1)
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if not lines:
        return SectionParse(FAILURE, None)
    lettered = list(_LETTERED.finditer(body))
    numbered = list(_NUMBERED.finditer(body))
    if len(lines) == 1 and none_re.search(lines[0]) and not lettered and not numbered:
        return SectionParse(NO_ERRORS, 0, (0,) * 6, dict.fromkeys(LETTERS, ()))
    if body.startswith("No"):
        return SectionParse(FAILURE, None)
    markers = lettered or numbered
    if not (1 <= len(markers) <= 6) or len(markers) != len(lines):
        return SectionParse(FAILURE, None)
    counts: dict[str, int] = {}
    sentences: dict[str, tuple[str, ...]] = {}
    for match in markers:
        if not _at_line_start(body, match.start()):
            return SectionParse(FAILURE, None)
        line = match.group(0)
        key = line[1]
        letter = key if key in LETTERS else LETTERS[int(key) - 1]
        num = _COUNT.search(line)
        if letter in counts or num is None:
            return SectionParse(FAILURE, None)
        if _EXTRA_MARKER.search(line[num.end() :]):
            return SectionParse(FAILURE, None)
        counts[letter] = int(num.group(0))
        sentences[letter] = _sentences_after_count(line, num) if counts[letter] else ()
    subs = tuple(counts.get(x, 0) for x in LETTERS)
    sents = {x: sentences.get(x, ()) for x in LETTERS}
    return SectionParse(OK, sum(subs), subs, sents)


def parse_matched_section(text: str, none_re: re.Pattern[str]) -> SectionParse:
    m = _section_match(text, MATCHED)
    if m is None:
        return SectionParse(FAILURE, None)
    body = m.group(1)
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if not lines:
        return SectionParse(FAILURE, None)
    if len(lines) == 1 and none_re.search(lines[0]) and not _MATCHED_ANY.search(body):
        return SectionParse(NO_ERRORS, 0)
    if body.startswith("No"):
        return SectionParse(FAILURE, None)
    mc = _MATCHED_COUNT.match(body)
    return SectionParse(OK, int(mc.group(0))) if mc else SectionParse(FAILURE, None)


@dataclass(frozen=True)
class GreenParse:
    sig: SectionParse
    insig: SectionParse
    matched: SectionParse
    rerun_sections: tuple[str, ...] = ()

    def section(self, name: str) -> SectionParse:
        return {"sig": self.sig, "insig": self.insig, "matched": self.matched}[name]

    @property
    def failed_sections(self) -> tuple[str, ...]:
        return tuple(n for n in SECTIONS if self.section(n).status == FAILURE)

    def columns(self) -> dict[str, float | str]:
        """Per-case GREEN columns; NaN where a section is missing (per-column rule, spec §3.3)."""
        nan = math.nan
        out: dict[str, float | str] = {}
        for name in ("sig", "insig"):
            s = self.section(name)
            out[f"green_{name}_count"] = nan if s.value is None else float(s.value)
            for i, letter in enumerate(LETTERS):
                out[f"green_{name}_{letter}"] = nan if s.value is None else float(s.sub_counts[i])
        sig, insig, matched = self.sig.value, self.insig.value, self.matched.value
        out["green_total_count"] = nan if sig is None or insig is None else float(sig + insig)
        out["green_matched"] = nan if matched is None else float(matched)
        if sig is None or matched is None:
            out["green_score"] = nan
        elif matched == 0:
            out["green_score"] = 0.0  # RadEval: 0 when matched = 0 (green.py L421-422)
        else:
            out["green_score"] = matched / (matched + sig)
        for name in SECTIONS:
            out[f"green_{name}_status"] = self.section(name).status
        return out


def parse_judge_text(text: str, none_patterns: Mapping[str, str]) -> GreenParse:
    res = _compile(none_patterns)
    return GreenParse(
        sig=parse_error_section(text, SIG, res["errors"]),
        insig=parse_error_section(text, INSIG, res["errors"]),
        matched=parse_matched_section(text, res["matched"]),
    )


def merge_parses(texts: Sequence[str], none_patterns: Mapping[str, str]) -> GreenParse:
    """Re-parse the kept judge texts: (first) or (first, re-run).

    Only sections that fail in the first text are taken from the re-run, so a valid primary is
    never redrawn (D-080 item 1, spec §3.3).
    """
    if not 1 <= len(texts) <= 2:
        raise ValueError(f"expected one or two judge texts, got {len(texts)}")
    first = parse_judge_text(texts[0], none_patterns)
    if len(texts) == 1:
        return first
    second = parse_judge_text(texts[1], none_patterns)
    taken = tuple(n for n in first.failed_sections if second.section(n).status != FAILURE)
    parts = {n: (second if n in taken else first).section(n) for n in SECTIONS}
    return GreenParse(parts["sig"], parts["insig"], parts["matched"], taken)


@dataclass(frozen=True)
class GreenResult:
    texts: tuple[str, ...]
    outputs: tuple[JudgeOutput, ...]
    parse: GreenParse

    @property
    def rerun_sections(self) -> tuple[str, ...]:
        return self.parse.rerun_sections


Judge = Callable[[Sequence[tuple[str, str]]], Sequence[JudgeOutput]]


def judge_with_rerun(
    pairs: Sequence[tuple[str, str]], judge: Judge, none_patterns: Mapping[str, str]
) -> list[GreenResult]:
    """Judge every pair once; judge each pair with a failed section once more, alone."""
    if not pairs:
        return []
    first = list(judge(list(pairs)))
    if len(first) != len(pairs):
        raise RuntimeError(f"judge returned {len(first)} texts for {len(pairs)} pairs")
    outputs: list[tuple[JudgeOutput, ...]] = [(o,) for o in first]
    for i, (pair, out) in enumerate(zip(pairs, first, strict=True)):
        if parse_judge_text(out.text, none_patterns).failed_sections:
            (again,) = judge([pair])
            outputs[i] = (out, again)
    return [
        GreenResult(
            tuple(o.text for o in outs), outs, merge_parses([o.text for o in outs], none_patterns)
        )
        for outs in outputs
    ]


def error_sentences(text: str, none_patterns: Mapping[str, str] | None = None) -> dict:
    """The error phrases per lettered category (a re-implementation of the original GREEN
    repo's ``parse_error_sentences``, Stanford-AIMI/GREEN @ 2956704 L338-377; research/
    code_map_evaluation_errors.md l.104).

    Differences, on purpose: only sections that parse ``ok`` under the strict rule give phrases;
    phrases are taken after the line's count marker (not after the last ":" of the line, which
    cut "10:50am"); a trailing period is dropped; a 0 count gives no phrases.
    """
    res = _compile(none_patterns or DEFAULT_NONE_PATTERNS)
    out: dict[str, dict[str, list[str]]] = {}
    for name, header in (("sig", SIG), ("insig", INSIG)):
        s = parse_error_section(text, header, res["errors"])
        out[name] = {x: list(s.sentences.get(x, ())) for x in LETTERS}
    return out


def judge_near_cap(
    prompt_tokens: int | None,
    judge_tokens: int | None,
    *,
    batch_size: int,
    margin: int,
    max_length: int = MAX_LENGTH,
) -> bool | None:
    """Descriptive guard: the judgement came within ``margin`` tokens of the 2048 cap.

    Valid at batch 1 only (at batch > 1 the budget depends on the batch's longest prompt).
    """
    if batch_size != 1 or prompt_tokens is None or judge_tokens is None:
        return None
    return prompt_tokens + judge_tokens >= max_length - margin
