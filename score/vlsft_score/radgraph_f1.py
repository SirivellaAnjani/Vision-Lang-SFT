"""RadGraph from annotations: entity and relation F1, re-alignment, guards (M5 spec §3.4, R4).

Annotation format (RadEval's vendored RadGraph): ``{"entities": {id: {"tokens": str, "label":
str, "relations": [[relation_type, target_id], ...]}}}``.

- ``simple_f1`` re-computes RadGraph's ``simple`` reward (entity F1 over (tokens, label); 0 when
  either report has no entities; ``_vendor/rewards.py``). It is reported as "entity F1" (R4a).
- ``relation_f1`` uses RadEval's RadCliQ-style tuple ((src tokens, src label), (tgt tokens, tgt
  label), relation), the RadGraph paper's relation definition (R4b; ``radgraph_radcliq.py``
  L44-54), on our RadGraph-XL annotations. 0 when both sides have no relations (R4c).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

Ann = Mapping[str, Any]


class AlignmentError(RuntimeError):
    """Annotations don't line up with the pairs RadGraph scored."""


def _entities(ann: Ann | None) -> Mapping[str, Any]:
    return {} if ann is None else ann.get("entities", {})


def entity_set(ann: Ann | None) -> set[tuple[str, str]]:
    return {(e["tokens"], e["label"]) for e in _entities(ann).values()}


def relation_set(ann: Ann | None) -> set[tuple[tuple[str, str], tuple[str, str], str]]:
    ents = _entities(ann)
    out = set()
    for e in ents.values():
        src = (e["tokens"], e["label"])
        for rel_type, tgt_id in e.get("relations", []):
            tgt = ents.get(str(tgt_id))
            if tgt:
                out.add((src, (tgt["tokens"], tgt["label"]), rel_type))
    return out


def complete_tuples(ann: Ann | None) -> set[tuple[Any, ...]]:
    """``complete``'s candidate set (rewards.py): no target label, lower-cased tokens."""
    ents = _entities(ann)
    out: set[tuple[Any, ...]] = set()
    for e in ents.values():
        if not e["relations"]:
            out.add((e["tokens"], e["label"]))
        for rel_type, tgt_id in e["relations"]:
            out.add((e["tokens"].lower(), e["label"], rel_type, ents[tgt_id]["tokens"].lower()))
    return out


def partial_set(ann: Ann | None) -> set[tuple[Any, ...]]:
    """``partial``'s candidate set: (tokens, label), plus True for entities with a relation."""
    return {
        (e["tokens"], e["label"], True) if e["relations"] else (e["tokens"], e["label"])
        for e in _entities(ann).values()
    }


def set_f1(ref: set, hyp: set) -> float:
    tp = len(ref & hyp)
    precision = tp / len(hyp) if hyp else 0.0
    recall = tp / len(ref) if ref else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def simple_f1(hyp: Ann | None, ref: Ann | None) -> float:
    if not _entities(hyp) or not _entities(ref):
        return 0.0
    return set_f1(entity_set(ref), entity_set(hyp))


def relation_f1(hyp: Ann | None, ref: Ann | None) -> float:
    return set_f1(relation_set(ref), relation_set(hyp))


def has_relations(ann: Ann | None) -> bool:
    return bool(relation_set(ann))


def partial_units(ann: Ann | None) -> int:
    """D-146's k: how many RadGraph partial-level units a report has."""
    return len(partial_set(ann))


def relation_columns(hyp: Ann | None, ref: Ann | None) -> dict[str, Any]:
    ref_rel, hyp_rel = has_relations(ref), has_relations(hyp)
    return {
        "radgraph_relation_f1": relation_f1(hyp, ref),
        "rg_ref_has_relations": ref_rel,
        "rg_neither_has_relations": not ref_rel and not hyp_rel,
        "rg_either_zero_entities": not _entities(hyp) or not _entities(ref),
        # D-242: the reference's own "no RadGraph-XL entity" flag, for the conditional view.
        # None when RadGraph skipped the pair (an empty side), so the reference wasn't
        # annotated here; the same case's other rows, or reference_empty, settle it.
        "rg_ref_zero_entities": None if ref is None else not _entities(ref),
    }


def realign(
    refs: Sequence[str],
    hyps: Sequence[str],
    rewards: Sequence[Sequence[float]],
    hyp_anns: Sequence[Ann],
    ref_anns: Sequence[Ann],
) -> list[dict[str, Any]]:
    """Put ``F1RadGraph(reward_level="all")``'s annotations back next to their pairs.

    RadGraph skips pairs where either side is empty (``core.py`` L215-261): their rewards are 0
    and they have no annotations. Each re-aligned pair's ``simple`` is re-computed from its
    annotations and must equal the returned reward, so a shifted list can't pass silently.
    """
    n = len(refs)
    if len(hyps) != n or len(rewards) != 3 or any(len(r) != n for r in rewards):
        raise AlignmentError("rewards don't cover every pair")
    nonempty = [i for i in range(n) if len(hyps[i]) and len(refs[i])]
    if len(hyp_anns) != len(nonempty) or len(ref_anns) != len(nonempty):
        raise AlignmentError(
            f"{len(hyp_anns)}/{len(ref_anns)} annotations for {len(nonempty)} non-empty pairs"
        )
    out: list[dict[str, Any]] = [
        {
            "radgraph_simple": float(rewards[0][i]),
            "radgraph_partial": float(rewards[1][i]),
            "radgraph_complete": float(rewards[2][i]),
            "hyp_ann": None,
            "ref_ann": None,
        }
        for i in range(n)
    ]
    for k, i in enumerate(nonempty):
        h, r = hyp_anns[k], ref_anns[k]
        if not math.isclose(simple_f1(h, r), rewards[0][i], rel_tol=1e-9, abs_tol=1e-12):
            raise AlignmentError(f"pair {i}: simple {rewards[0][i]} != {simple_f1(h, r)}")
        out[i]["hyp_ann"], out[i]["ref_ann"] = h, r
    return out


def conditional_view(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """R4c: relation F1 on pairs whose reference has at least one relation tuple, with its n."""
    vals = [r["radgraph_relation_f1"] for r in rows if r["rg_ref_has_relations"]]
    return {"n": len(vals), "mean_relation_f1": sum(vals) / len(vals) if vals else math.nan}


def guard_shares(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {
            "ref_no_relations": math.nan,
            "neither_relations": math.nan,
            "either_zero_entities": math.nan,
        }
    return {
        "ref_no_relations": sum(not r["rg_ref_has_relations"] for r in rows) / n,
        "neither_relations": sum(bool(r["rg_neither_has_relations"]) for r in rows) / n,
        "either_zero_entities": sum(bool(r["rg_either_zero_entities"]) for r in rows) / n,
    }
