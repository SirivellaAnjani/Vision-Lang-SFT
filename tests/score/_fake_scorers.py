"""Deterministic fake scorers for the core pipeline tests (no RadEval, no weights)."""

from __future__ import annotations

from collections.abc import Sequence

from _score_helpers import judge_text
from vlsft_score.green_parse import JudgeOutput


def labels_of(text: str) -> list[int]:
    row = [0] * 14
    if "effusion" in text.lower():
        row[9] = 1  # Pleural Effusion
    if "normal" in text.lower() or "no acute" in text.lower():
        row[13] = 1  # No Finding
    return row


class FakeScorers:
    """Every call is recorded; values depend only on the strings, like a deterministic scorer."""

    def __init__(self, *, optional_fail: Sequence[str] = (), judge_texts=None) -> None:
        self.judged: list[tuple[str, str]] = []
        self.judge_calls: list[int] = []
        self.rouge_calls: list[int] = []
        self.chexbert_texts: list[str] = []
        self.bleu_calls: list[tuple[list[str], list[str]]] = []
        self.optional_fail = set(optional_fail)
        self.judge_texts = judge_texts or {}

    def judge(self, pairs: Sequence[tuple[str, str]]) -> list[JudgeOutput]:
        self.judge_calls.append(len(pairs))
        self.judged.extend(pairs)
        out = []
        for ref, hyp in pairs:
            text = self.judge_texts.get((ref, hyp))
            if text is None:
                n = 0 if ref == hyp else 1 + len(hyp) % 2
                text = judge_text(sig=(n, 0, 0, 0, 0, 0), matched=1)
            out.append(JudgeOutput(text, 100, 200))
        return out

    def rouge_bertscore(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]:
        self.rouge_calls.append(len(refs))
        return [
            {"rougeL_f1": 1 if r == h else 0.5, "bertscore_f1": -2.0 if h == "" else 0.25}
            for r, h in zip(refs, hyps, strict=True)
        ]

    def radgraph(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]:
        out = []
        for r, h in zip(refs, hyps, strict=True):
            empty = r == "" or h == ""
            a = None if empty else {"text": h, "entities": {}}
            b = None if empty else {"text": r, "entities": {}}
            v = 0.0 if empty else (1.0 if r == h else 0.5)
            out.append(
                {
                    "radgraph_simple": v,
                    "radgraph_partial": v,
                    "radgraph_complete": v,
                    "hyp_ann": a,
                    "ref_ann": b,
                }
            )
        return out

    def chexbert(self, texts: Sequence[str]) -> list[list[int]]:
        self.chexbert_texts.extend(texts)
        return [labels_of(t) for t in texts]

    def bleu(self, refs: Sequence[str], hyps: Sequence[str]) -> float:
        self.bleu_calls.append((list(refs), list(hyps)))
        same = sum(r == h for r, h in zip(refs, hyps, strict=True))
        return same / len(refs) if refs else float("nan")

    def optional(self, name: str, refs: Sequence[str], hyps: Sequence[str]) -> list[float]:
        if name in self.optional_fail:
            raise RuntimeError(f"{name} failed to load")
        assert len(refs) == len(hyps)
        return [0.1 * len(h) for h in hyps]
