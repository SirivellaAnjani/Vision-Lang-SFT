"""Shell: the GREEN judge outside ``RadEval(...)`` (M5 spec §3.3; D-077, B49-B50, C1).

RadEval and torch are imported inside functions only (spec §2.3). The judge is RadEval's
``GREEN`` class at commit d412dc2, loaded from the pinned local snapshot with ``num_gpus=1``
(``None`` would shard across every visible GPU, green.py L146-176) and run at
``scoring.green.batch_size`` (1, C1). ``batch_size`` is an instance attribute read at call time
(green.py L155, L306, L336-337), so it is set on the instance before each call.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlsft_score.green_parse import JudgeOutput


def load_scorer(model_dir: Path, *, output_dir: Path, batch_size: int) -> Any:
    from radeval.metrics.green_score import GREEN

    scorer = GREEN(str(model_dir), output_dir=str(output_dir), cpu=False, num_gpus=1)
    scorer.batch_size = batch_size
    return scorer


def judge_texts(scorer: Any, refs: Sequence[str], hyps: Sequence[str], *, batch_size: int) -> list:
    """RadEval's cleaned completions (``green_analysis``), one per pair, in input order."""
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    scorer.batch_size = batch_size
    _mean, _std, _scores, results = scorer(list(refs), list(hyps))
    texts = list(results["green_analysis"])
    if len(texts) != len(refs):
        raise RuntimeError(f"GREEN returned {len(texts)} texts for {len(refs)} pairs")
    return texts


def token_counts(
    scorer: Any, refs: Sequence[str], hyps: Sequence[str], texts: Sequence[str]
) -> list[tuple[int, int]]:
    """(prompt tokens, judge tokens) per pair, with GREEN's tokenizer.

    The prompt count uses the chat-templated prompt that ``get_response`` feeds (green.py
    L353-367). RadEval keeps no raw decode, so the judge count tokenises the cleaned completion:
    an approximation of the generated length [inferred].
    """
    from radeval.metrics.green_score.utils import make_prompt

    tok = scorer.tokenizer
    out = []
    for ref, hyp, text in zip(refs, hyps, texts, strict=True):
        chat = [{"from": "human", "value": make_prompt(ref, hyp)}, {"from": "gpt", "value": ""}]
        templated = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        prompt_n = len(tok(templated, truncation=True, max_length=scorer.max_length).input_ids)
        judge_n = len(tok(text, add_special_tokens=False).input_ids)
        out.append((prompt_n, judge_n))
    return out


def make_judge(scorer: Any, *, batch_size: int):
    """A ``green_parse.Judge``: pairs → JudgeOutput (text and token counts)."""

    def judge(pairs: Sequence[tuple[str, str]]) -> list[JudgeOutput]:
        refs = [r for r, _ in pairs]
        hyps = [h for _, h in pairs]
        texts = judge_texts(scorer, refs, hyps, batch_size=batch_size)
        counts = token_counts(scorer, refs, hyps, texts)
        return [JudgeOutput(t, p, j) for t, (p, j) in zip(texts, counts, strict=True)]

    return judge


def settings_header(scorer: Any, *, model_dir: Path, revision: str) -> dict[str, Any]:
    """The judge settings for every results header (ARR C4; spec §3.3)."""
    return {
        "model_dir": str(model_dir),
        "revision": revision,
        "batch_size": scorer.batch_size,
        "max_length": scorer.max_length,
        "do_sample": False,
        "dtype": "float16",
        "padding_side": "left",
        "make_prompt_max_words": 300,
        "num_gpus": scorer.num_gpus,
    }
