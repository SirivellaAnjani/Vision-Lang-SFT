"""Shell: the RadEval implementation of ``pipeline.Scorers`` (spec §3.3-3.4).

Each scorer is loaded on first use; nothing heavy is imported at module level (spec §2.3).
GREEN time per judged pair is accumulated for the v4 box's timing (spec §1 item 13).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlsft_score import chexbert_run, green_run, radeval_run, radgraph_run
from vlsft_score.green_parse import JudgeOutput


class RadEvalScorers:
    def __init__(
        self,
        *,
        green_dir: Path,
        output_dir: Path,
        batch_size: int,
        scorers_dir: Path,
        device: str = "cuda",
    ) -> None:
        self.green_dir = Path(green_dir)
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.scorers_dir = Path(scorers_dir)
        self.device = device
        self._green: Any = None
        self._judge: Any = None
        self._rouge_bert: Any = None
        self._radgraph: Any = None
        self._chexbert: Any = None
        self.green_seconds = 0.0
        self.green_pairs = 0

    def green_scorer(self) -> Any:
        if self._green is None:
            self._green = green_run.load_scorer(
                self.green_dir, output_dir=self.output_dir, batch_size=self.batch_size
            )
            self._judge = green_run.make_judge(self._green, batch_size=self.batch_size)
        return self._green

    def judge(self, pairs: Sequence[tuple[str, str]]) -> list[JudgeOutput]:
        self.green_scorer()
        start = time.perf_counter()
        out = self._judge(pairs)
        self.green_seconds += time.perf_counter() - start
        self.green_pairs += len(pairs)
        return out

    def rouge_bertscore(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]:
        if self._rouge_bert is None:
            self._rouge_bert = radeval_run.load_rouge_bertscore()
        return radeval_run.rouge_bertscore(self._rouge_bert, refs, hyps)

    def radgraph_scorer(self) -> Any:
        if self._radgraph is None:
            self._radgraph = radgraph_run.load(self.scorers_dir / "radgraph")
        return self._radgraph

    def radgraph(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]:
        return radgraph_run.score(refs, hyps, scorer=self.radgraph_scorer())

    def chexbert(self, texts: Sequence[str]) -> list[list[int]]:
        if self._chexbert is None:
            self._chexbert = chexbert_run.load(device=self.device, hf_cache=self.scorers_dir / "hf")
        return chexbert_run.labels(texts, scorer=self._chexbert)

    def bleu(self, refs: Sequence[str], hyps: Sequence[str]) -> float:
        return radeval_run.bleu_corpus(refs, hyps)

    def optional(self, name: str, refs: Sequence[str], hyps: Sequence[str]) -> list[float]:
        return radeval_run.optional(name, refs, hyps)

    def timing(self) -> dict[str, float | int | None]:
        per_pair = self.green_seconds / self.green_pairs if self.green_pairs else None
        return {
            "green_seconds": self.green_seconds,
            "green_pairs_judged": self.green_pairs,
            "green_seconds_per_pair": per_pair,
            **peak_gpu_memory(),
        }


def peak_gpu_memory() -> dict[str, float | None]:
    """This process's peak GPU memory on its card, in GiB (report-only; P2 sizing).

    Reads torch's own counters, so it covers every scorer this job loaded (GREEN dominates);
    other processes on the card are not counted. None when torch never touched CUDA.
    """
    import sys

    torch = sys.modules.get("torch")  # never import torch just to report
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return {"gpu_peak_allocated_gib": None, "gpu_peak_reserved_gib": None}
    gib = 1024**3
    return {
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
        "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
    }
