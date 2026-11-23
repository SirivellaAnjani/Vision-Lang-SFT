"""Score-table column names and their meanings (M5 spec §3.4, §3.6; B48, B51)."""

from __future__ import annotations

import math
from typing import Any

from vlsft_score.green_parse import LETTERS

SCORE_SCHEMA_VERSION = 1

GREEN_COLUMNS = (
    "green_sig_count",
    *(f"green_sig_{x}" for x in LETTERS),
    "green_insig_count",
    *(f"green_insig_{x}" for x in LETTERS),
    "green_total_count",
    "green_matched",
    "green_score",
)
CORE_METRICS = (
    *GREEN_COLUMNS,
    "rougeL_f1",
    "bertscore_f1",
    "radgraph_simple",
    "radgraph_partial",
    "radgraph_complete",
    "radgraph_relation_f1",
    "chexbert_acc_all",
    "chexbert_acc_top5",
)
NICE_TO_HAVE = ("ratescore", "radeval_bertscore", "srrbert", "radcliq", "radgraph_radcliq")
NUMERIC_COLUMNS = frozenset((*CORE_METRICS, *NICE_TO_HAVE))
# Columns compared for B51's "output changed, score tied".
TIE_METRICS = ("rougeL_f1", "radgraph_partial", "green_sig_count")

MEANINGS = {
    "green_sig_count": "GREEN clinically significant error count, (a)-(f) summed (primary, D-077)",
    "green_score": "matched / (matched + significant), RadEval's definition; 0 when matched = 0",
    "rougeL_f1": "ROUGE-L F-measure (lexical primary, D-076)",
    "bertscore_f1": "BERTScore F1, DistilBERT layer 5, baseline-rescaled (can be negative)",
    "radgraph_partial": "RadGraph-XL partial reward (clinical primary, D-078)",
    "radgraph_simple": "RadGraph-XL simple reward, reported as entity F1 (D-172 R4a)",
    "radgraph_complete": "RadGraph-XL complete reward",
    "radgraph_relation_f1": "relation F1, RadCliQ-style tuple on RadGraph-XL (D-172 R4b, R4c)",
    "chexbert_acc_all": "per-case agreement over 14 CheXbert labels; not F1 (B48)",
    "chexbert_acc_top5": "per-case agreement over the top-5 CheXbert labels; not F1 (B48)",
    "bleu4_corpus": "corpus BLEU-4 per run x condition x donor pass x form; no per-case column",
    "srrbert": "per case precision = recall = F1 (B48)",
    "radcliq": "per case a distance, lower is better; the corpus value is 1/mean (B48)",
}


def as_float(value: Any) -> float:
    """A metric value as float; None (missing) becomes NaN, never 0 (D-080)."""
    if value is None:
        return math.nan
    if isinstance(value, bool):
        raise TypeError("a metric value can't be a bool")
    return float(value)
