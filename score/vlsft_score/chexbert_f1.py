"""F1-CheXbert from saved labels, in NumPy (M5 spec §3.4; D-079, B48).

``classification_report`` re-implements the recipe RadEval uses (scikit-learn's
``classification_report(..., output_dict=True)`` on 14 binary label columns, default
``zero_division``, which acts as 0; ``_chexbert_base.py`` @ d412dc2): per label, micro, macro
(over every label, including zero-support ones), weighted and samples averages. scikit-learn stays
a test oracle only (T-RE-4), so the core needs no scikit-learn.

Per-case columns hold label agreement, not F1 (B48).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CONDITION_NAMES = (
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)
TARGET_NAMES = (*CONDITION_NAMES, "No Finding")
TOP5 = ("Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion")
TOP5_IDX = tuple(TARGET_NAMES.index(n) for n in TOP5)
NO_FINDING_IDX = TARGET_NAMES.index("No Finding")


def _matrix(rows: Sequence[Sequence[int]], width: int) -> np.ndarray:
    m = np.asarray(rows, dtype=np.int64)
    if m.ndim != 2 or m.shape[1] != width:
        raise ValueError(f"label rows must have {width} columns, got shape {m.shape}")
    if not np.isin(m, (0, 1)).all():
        raise ValueError("labels must be binary (CheXbert 'rrg' mode)")
    return m


def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _prf(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> tuple[np.ndarray, ...]:
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    return precision, recall, f1


def classification_report(
    y_true: Sequence[Sequence[int]], y_pred: Sequence[Sequence[int]], names: Sequence[str]
) -> dict[str, dict[str, float]]:
    t, p = _matrix(y_true, len(names)), _matrix(y_pred, len(names))
    if t.shape != p.shape:
        raise ValueError(f"shapes differ: {t.shape} vs {p.shape}")
    tp = (t & p).sum(axis=0)
    fp = ((1 - t) & p).sum(axis=0)
    fn = (t & (1 - p)).sum(axis=0)
    support = t.sum(axis=0)
    prec, rec, f1 = _prf(tp, fp, fn)
    report: dict[str, dict[str, float]] = {
        name: {
            "precision": float(prec[j]),
            "recall": float(rec[j]),
            "f1-score": float(f1[j]),
            "support": float(support[j]),
        }
        for j, name in enumerate(names)
    }
    total = float(support.sum())
    mp, mr, mf = _prf(tp.sum(keepdims=True), fp.sum(keepdims=True), fn.sum(keepdims=True))
    report["micro avg"] = _avg(mp[0], mr[0], mf[0], total)
    report["macro avg"] = _avg(prec.mean(), rec.mean(), f1.mean(), total)
    w = support / total if total else np.zeros_like(support, dtype=float)
    report["weighted avg"] = _avg((prec * w).sum(), (rec * w).sum(), (f1 * w).sum(), total)
    stp = (t & p).sum(axis=1)
    sfp = ((1 - t) & p).sum(axis=1)
    sfn = (t & (1 - p)).sum(axis=1)
    sp, sr, sf = _prf(stp, sfp, sfn)
    report["samples avg"] = _avg(sp.mean(), sr.mean(), sf.mean(), total)
    return report


def _avg(p: float, r: float, f: float, support: float) -> dict[str, float]:
    return {"precision": float(p), "recall": float(r), "f1-score": float(f), "support": support}


def per_case_agreement(
    ref: Sequence[Sequence[int]], hyp: Sequence[Sequence[int]]
) -> tuple[list[float], list[float]]:
    """Per case: share of the 14 labels that agree, and of the top-5 (RadEval's sample_acc)."""
    t, p = _matrix(ref, 14), _matrix(hyp, 14)
    match = t == p
    idx = list(TOP5_IDX)
    return match.mean(axis=1).astype(float).tolist(), match[:, idx].mean(axis=1).astype(
        float
    ).tolist()


def top5_exact_match(
    ref: Sequence[Sequence[int]], hyp: Sequence[Sequence[int]]
) -> tuple[float, list[float]]:
    t, p = _matrix(ref, 14), _matrix(hyp, 14)
    idx = list(TOP5_IDX)
    per_case = (t[:, idx] == p[:, idx]).all(axis=1).astype(float)
    return float(per_case.mean()), per_case.tolist()


def corpus_f1(ref: Sequence[Sequence[int]], hyp: Sequence[Sequence[int]]) -> dict[str, float]:
    """Micro and macro F1 over all 14 labels and the top 5, on the full case list."""
    t, p = _matrix(ref, 14), _matrix(hyp, 14)
    idx = list(TOP5_IDX)
    full = classification_report(t.tolist(), p.tolist(), TARGET_NAMES)
    top = classification_report(t[:, idx].tolist(), p[:, idx].tolist(), TOP5)
    return {
        "chexbert_micro_f1_all": full["micro avg"]["f1-score"],
        "chexbert_macro_f1_all": full["macro avg"]["f1-score"],
        "chexbert_micro_f1_top5": top["micro avg"]["f1-score"],
        "chexbert_macro_f1_top5": top["macro avg"]["f1-score"],
    }
