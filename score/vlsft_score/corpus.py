"""Corpus metrics over a run's full case list, with multiplicity (M5 spec §3.4; T-CORP-1).

BLEU-4 and the CheXbert corpus F1s are computed per run x condition x donor pass x form on the
expanded lists, never on the de-duplicated cache pairs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from vlsft_score.chexbert_f1 import corpus_f1

Bleu = Callable[[Sequence[str], Sequence[str]], float]


def corpus_metrics(
    refs: Sequence[str],
    hyps: Sequence[str],
    ref_labels: Sequence[Sequence[int]],
    hyp_labels: Sequence[Sequence[int]],
    bleu: Bleu,
) -> dict[str, Any]:
    n = len(refs)
    if not (len(hyps) == len(ref_labels) == len(hyp_labels) == n) or n == 0:
        raise ValueError("corpus inputs must be non-empty lists of one length")
    return {
        "n": n,
        "bleu4_corpus": float(bleu(list(refs), list(hyps))),
        **corpus_f1(ref_labels, hyp_labels),
    }
