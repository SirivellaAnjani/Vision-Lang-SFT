"""Shell: ROUGE-L, BERTScore, BLEU-4 and the nice-to-have metrics through RadEval (spec §3.4).

RadEval is imported inside functions only (spec §2.3).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

# RadEval metric name → its per-sample key at d412dc2 (each metric's adapter.py).
OPTIONAL_KEYS = {
    "ratescore": "ratescore",
    "radeval_bertscore": "radeval_bertscore",
    "srrbert": "srrbert_weighted_f1",
    "radcliq": "radcliq_v1",
    "radgraph_radcliq": "radgraph_radcliq",
}


def load_rouge_bertscore() -> Any:
    from radeval import RadEval

    return RadEval(metrics=["rouge", "bertscore"], per_sample=True, show_progress=False)


def rouge_bertscore(evaluator: Any, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]:
    """B47: ``rougeL`` (F-measure) and ``bertscore`` (DistilBERT layer 5, baseline-rescaled)."""
    res = evaluator(refs=list(refs), hyps=list(hyps))
    n = len(refs)
    if len(res["rougeL"]) != n or len(res["bertscore"]) != n:
        raise RuntimeError("RadEval returned the wrong number of per-sample values")
    return [
        {"rougeL_f1": float(res["rougeL"][i]), "bertscore_f1": float(res["bertscore"][i])}
        for i in range(n)
    ]


def load_rouge() -> Any:
    """ROUGE alone (the P7 monitor job, track ``bt-monitor-score``): no BERTScore, so no
    DistilBERT and no scorer warm-up. Same RadEval commit and ``rougeL`` key as
    ``load_rouge_bertscore``."""
    from radeval import RadEval

    return RadEval(metrics=["rouge"], per_sample=True, show_progress=False)


def rouge_l(evaluator: Any, refs: Sequence[str], hyps: Sequence[str]) -> list[float]:
    """Per-pair ``rougeL`` F-measure (B47's key), from a ``load_rouge`` evaluator."""
    res = evaluator(refs=list(refs), hyps=list(hyps))
    vals = [float(v) for v in res["rougeL"]]
    if len(vals) != len(refs):
        raise RuntimeError(f"RadEval returned {len(vals)} rougeL values for {len(refs)} pairs")
    return vals


def bleu_corpus(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """BLEU-4 on the full lists, unrounded, by RadEval's own scorer (``metrics/bleu/bleu.py``).

    RadEval's aggregate output rounds to 4 decimals, so the scorer class is called directly.
    """
    from radeval.metrics.bleu.bleu import Bleu

    score, _per_sample = Bleu(n=4)(list(refs), list(hyps))
    return float(score)


def optional(name: str, refs: Sequence[str], hyps: Sequence[str]) -> list[float]:
    from radeval import RadEval

    key = OPTIONAL_KEYS[name]
    res = RadEval(metrics=[name], per_sample=True, show_progress=False)(
        refs=list(refs), hyps=list(hyps)
    )
    vals = [float(v) for v in res[key]]
    if len(vals) != len(refs):
        raise RuntimeError(f"{name}: {len(vals)} values for {len(refs)} pairs")
    return vals


def radeval_version() -> dict[str, Any]:
    """``radeval <version> @ <commit>`` from the installed distribution's ``direct_url.json``."""
    from importlib import metadata

    dist = metadata.distribution("radeval")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    return {"version": dist.version, "commit": commit, "url": direct.get("url")}
