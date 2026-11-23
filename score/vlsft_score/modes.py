"""Reports for ``refcheck`` and ``batchcheck`` modes (M5 spec §3.8, §3.9). M5 reports; the user
decides (D-080 item 6, D-146). ``batchcheck`` is a limitations number (as D-072), not a gate."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vlsft_score import radgraph_f1 as rg
from vlsft_score.green_parse import FAILURE, LETTERS, SECTIONS, parse_judge_text
from vlsft_score.text import normalize_ws, scored_text


def refcheck_report(
    references: Sequence[str],
    annotations: Sequence[Mapping[str, Any] | None],
    ratescore_zero: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """D-080 item 6 (zero-entity shares), D-146 (k per reference), C3 counts, R4 (relations).

    ``annotations``: RadGraph-XL per reference (None for an empty text).
    """
    n = len(references)
    if len(annotations) != n or (ratescore_zero is not None and len(ratescore_zero) != n):
        raise ValueError("one annotation (and RaTEScore flag) per reference")
    ks = [rg.partial_units(a) for a in annotations]
    counts = Counter(ks)

    def share(flags: Sequence[bool]) -> float:
        return sum(flags) / n if n else math.nan

    return {
        "n": n,
        "normalize_changed": sum(normalize_ws(r) != r for r in references),
        "strip_changed": sum(scored_text(r, "stripped") != normalize_ws(r) for r in references),
        "empty_after_strip": sum(scored_text(r, "stripped") == "" for r in references),
        "radgraph_zero_entity_share": share([not (a or {}).get("entities") for a in annotations]),
        "ratescore_zero_share": None if ratescore_zero is None else share(list(ratescore_zero)),
        "no_relation_share": share([not rg.has_relations(a) for a in annotations]),
        "partial_units_k": {
            "counts": {str(k): counts[k] for k in sorted(counts)},
            "min": min(ks) if ks else None,
            "median": statistics.median(ks) if ks else None,
            "max": max(ks) if ks else None,
        },
    }


def batchcheck_order(n: int, rng: np.random.Generator) -> list[int]:
    """B8-sh's shuffled order, from the ``batchcheck``/``shuffle`` seed stream (D-158)."""
    return [int(i) for i in rng.permutation(n)]


def _arm_delta(sig: Sequence[float], arms: Sequence[str]) -> float:
    order = list(dict.fromkeys(arms))
    if len(order) != 2:
        return math.nan
    means = []
    for arm in order:
        vals = [s for s, a in zip(sig, arms, strict=True) if a == arm and not math.isnan(s)]
        means.append(sum(vals) / len(vals) if vals else math.nan)
    return means[0] - means[1]


def batchcheck_report(
    passes: Mapping[str, Sequence[str]],
    arms: Sequence[str],
    none_patterns: Mapping[str, str],
    reference: str = "B1a",
) -> dict[str, Any]:
    """Compare each pass's judge texts with ``reference`` (B1a), pair by pair (spec §3.9)."""
    parsed = {
        name: [parse_judge_text(t, none_patterns) for t in texts] for name, texts in passes.items()
    }
    n = len(passes[reference])
    if any(len(t) != n for t in passes.values()) or len(arms) != n:
        raise ValueError("every pass must judge the same pairs, in the same order")
    base_texts, base = passes[reference], parsed[reference]
    report: dict[str, Any] = {}
    sig_by_pass = {}
    for name, ps in parsed.items():
        sig_by_pass[name] = [math.nan if p.sig.value is None else float(p.sig.value) for p in ps]
        entry: dict[str, Any] = {
            "parse_failure_rate": {
                s: sum(p.section(s).status == FAILURE for p in ps) / n for s in SECTIONS
            }
        }
        if name != reference:
            both = [
                i for i in range(n) if base[i].sig.value is not None and ps[i].sig.value is not None
            ]
            diffs = Counter(ps[i].sig.value - base[i].sig.value for i in both)
            flips = sum(c for d, c in diffs.items() if d != 0)
            entry.update(
                identical_text_share=sum(
                    a == b for a, b in zip(base_texts, passes[name], strict=True)
                )
                / n,
                sig_flip_rate=flips / len(both) if both else math.nan,
                sig_flip_distribution={str(d): c for d, c in sorted(diffs.items()) if d != 0},
                per_category_flip_rate={
                    x: (
                        sum(ps[i].sig.sub_counts[k] != base[i].sig.sub_counts[k] for i in both)
                        / len(both)
                        if both
                        else math.nan
                    )
                    for k, x in enumerate(LETTERS)
                },
            )
        report[name] = entry
    report["arm_mean_delta"] = {
        name: _arm_delta(sig_by_pass[name], arms) for name in (reference, "B8-in") if name in passes
    }
    return report
