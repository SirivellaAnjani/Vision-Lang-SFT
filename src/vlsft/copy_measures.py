"""F9: copy measures (M1 spec §2.11; D-040, D-174 §4.4, §4.6, §4.11).

Pipeline (Trienes et al.): whitespace-normalise → NLTK ``sent_tokenize`` → spaCy
``en_core_web_sm`` tokens per sentence → join (bigrams cross sentences) → Trienes's ``clean``
(remove ``string.punctuation``, collapse spaces, lowercase) → whitespace split. ``XXXX`` is
removed first with D-091's strip rule (D-174 §4.6). Novel n-gram % by unique types (headline)
and by tokens; NaN when the output has fewer than n tokens. Grusky coverage, density and
compression come from the vendored ``Fragments`` on the same tokens.

The tokenizer is injected, so the counting runs without spaCy; ``trienes_tokenizer`` builds the
real one from installed files only (no download at run time, considerations B3).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from vlsft.data.text import strip_xxxx
from vlsft.vendor import trienes_novelty as T
from vlsft.vendor.summeval_fragments import Fragments

Tokenize = Callable[[str], list[list[str]]]  # text -> sentences of tokens
NGRAM_N = (1, 2)
CALIBRATION_TARGETS = {"novel_1": 59.8, "novel_2": 86.8}  # Trienes et al. (D-040)
# NLTK punkt_tab @ nltk_data 4f15a3d8: the sha256 in nltk_data's index.xml (D-174 §4.4).
PUNKT_TAB_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
PUNKT_ZIP = "punkt_tab.zip"


class CopyMeasureError(RuntimeError):
    """A required tokenizer file is missing (never downloaded at run time)."""


def verify_punkt(root: Path, sha256: str = PUNKT_TAB_SHA256) -> None:
    """The pinned ``punkt_tab.zip`` is present with its hash, and every extracted file under
    ``root/tokenizers/`` equals the zip's copy (a changed or partial extraction raises)."""
    import hashlib
    import zipfile

    zpath = root / PUNKT_ZIP
    if not zpath.is_file():
        raise CopyMeasureError(f"{zpath} is missing (fetch it with scripts/fetch_test_assets.py)")
    if hashlib.sha256(zpath.read_bytes()).hexdigest() != sha256:
        raise CopyMeasureError(f"{zpath} does not have the pinned sha256 {sha256}")
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            target = root / "tokenizers" / name
            if not target.is_file() or target.read_bytes() != z.read(name):
                raise CopyMeasureError(f"extracted file {target} differs from {zpath.name}")


def trienes_tokenizer(punkt_dir: Path, model: str = "en_core_web_sm") -> Tokenize:
    """NLTK ``punkt_tab`` from a pinned folder + the installed spaCy model's tokenizer.

    Uses ``nlp.tokenizer`` directly: Trienes loaded the model with tagger/parser/NER disabled and
    read ``token.text``, which only the tokenizer sets.
    """
    try:
        import nltk
        import spacy
    except ImportError as e:  # pragma: no cover - environment problem
        raise CopyMeasureError(f"copy measures need spaCy and NLTK: {e}") from e
    if not (punkt_dir / "tokenizers" / "punkt_tab").is_dir():
        raise CopyMeasureError(f"punkt_tab not found under {punkt_dir} (install it; no downloads)")
    verify_punkt(punkt_dir)
    nltk.data.path[:] = [str(punkt_dir)]
    try:
        nlp = spacy.load(model)
    except OSError as e:
        raise CopyMeasureError(f"spaCy model {model!r} is not installed: {e}") from e

    def tokenize(text: str) -> list[list[str]]:
        return T.preprocess(text, nltk.sent_tokenize, lambda s: [t.text for t in nlp.tokenizer(s)])

    return tokenize


def tokens(text: str, tokenize: Tokenize, remove_xxxx: bool = True) -> tuple[list[str], int]:
    """Cleaned tokens (sentences joined) and the sentence count."""
    if remove_xxxx:
        text = strip_xxxx(text)
    sents = tokenize(text)
    joined = " ".join(" ".join(s) for s in sents)
    return T.clean(joined).split(), len(sents)


def _novel(src: list[str], out: list[str], n: int) -> tuple[float, float]:
    """(by types, by tokens) in percent; NaN when ``out`` has fewer than n tokens."""
    if len(out) < n:
        return math.nan, math.nan
    src_set = set(T.ngrams(src, n))
    out_list = list(T.ngrams(out, n))
    out_set = set(out_list)
    by_type = 100.0 * len(out_set - src_set) / len(out_set)
    by_token = 100.0 * sum(g not in src_set for g in out_list) / len(out_list)
    return by_type, by_token


@dataclass(frozen=True)
class CaseCopy:
    novel_1: float
    novel_2: float
    novel_1_tokens: float
    novel_2_tokens: float
    coverage: float
    density: float
    compression: float
    n_tokens: int
    n_sents: int


def case_measures(findings: str, output: str, tokenize: Tokenize) -> CaseCopy:
    """One case's copy measures (D-040): output vs its findings."""
    src, _ = tokens(findings, tokenize)
    out, n_sents = tokens(output, tokenize)
    n1, n1t = _novel(src, out, 1)
    n2, n2t = _novel(src, out, 2)
    if out:
        frag = Fragments(out, src)
        coverage, density, compression = frag.coverage(), frag.density(), frag.compression()
    else:
        # D-180: Grusky's ratios divide by the output length, so an empty output is undefined
        # (NaN, counted per arm like K3), not SummEval's 0, which would read as "copied nothing".
        coverage = density = compression = math.nan
    return CaseCopy(
        novel_1=n1,
        novel_2=n2,
        novel_1_tokens=n1t,
        novel_2_tokens=n2t,
        coverage=coverage,
        density=density,
        compression=compression,
        n_tokens=len(out),
        n_sents=n_sents,
    )


def in_trienes_cohort(findings: str, impression: str) -> bool:
    """Trienes et al.'s filter (D-174 §4.11): impression >= 2 words, findings >= 10 words,
    findings longer than the impression (whitespace words) [inferred word unit]."""
    f, i = len(findings.split()), len(impression.split())
    return i >= 2 and f >= 10 and f > i


def calibration_row(pairs: Iterable[tuple[str, str]], tokenize: Tokenize) -> dict[str, float | int]:
    """Trienes's exact function on our references (K6): ``XXXX`` kept, 0 for no n-grams,
    mean over their cohort filter, times 100. A report, never a gate."""
    uni, bi, n = 0.0, 0.0, 0
    for findings, impression in pairs:
        if not in_trienes_cohort(findings, impression):
            continue
        doc = " ".join(" ".join(s) for s in tokenize(findings))
        summ = " ".join(" ".join(s) for s in tokenize(impression))
        uni += T.novelty(doc, summ, 1)
        bi += T.novelty(doc, summ, 2)
        n += 1
    return {
        "n": n,
        "novel_1": 100.0 * uni / n if n else math.nan,
        "novel_2": 100.0 * bi / n if n else math.nan,
        "target_novel_1": CALIBRATION_TARGETS["novel_1"],
        "target_novel_2": CALIBRATION_TARGETS["novel_2"],
    }


def arm_means(values: Sequence[float]) -> tuple[float, int]:
    """Mean over defined cases and the count of undefined (NaN) cases."""
    defined = [v for v in values if not math.isnan(v)]
    return (sum(defined) / len(defined) if defined else math.nan), len(values) - len(defined)
