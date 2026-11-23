"""Shell: RadGraph-XL called directly, keeping per-pair annotations (spec §3.4; B53, R4).

``F1RadGraph(reward_level="all", model_type="radgraph-xl", model_cache_dir=...)`` returns
``(mean, (simple, partial, complete), hyp_annotations, ref_annotations)``; the annotation lists
skip pairs with an empty side, so ``radgraph_f1.realign`` puts them back (T-RG-1).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlsft_score.radgraph_f1 import realign


def load(model_cache_dir: Path) -> Any:
    from radeval.metrics.radgraph import F1RadGraph

    return F1RadGraph(
        reward_level="all", model_type="radgraph-xl", model_cache_dir=str(model_cache_dir)
    )


def score(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    model_cache_dir: Path | None = None,
    scorer: Any = None,
) -> list[dict[str, Any]]:
    scorer = scorer if scorer is not None else load(Path(str(model_cache_dir)))
    _mean, rewards, hyp_anns, ref_anns = scorer(refs=list(refs), hyps=list(hyps))
    return realign(refs, hyps, rewards, hyp_anns, ref_anns)


def annotate(texts: Sequence[str], *, scorer: Any) -> list[dict[str, Any] | None]:
    """RadGraph-XL annotations per text (refcheck); None for an empty text."""
    idx = [i for i, t in enumerate(texts) if len(t)]
    out: list[dict[str, Any] | None] = [None] * len(texts)
    if idx:
        inference = scorer.radgraph([texts[i] for i in idx])
        for k, i in enumerate(idx):
            out[i] = inference[str(k)]
    return out
