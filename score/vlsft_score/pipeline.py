"""The scoring core: items → cache → score rows, corpus values and guards (M5 spec §3.2-3.6).

Scorers are injected (``Scorers`` protocol), so the whole path is tested with fakes on the laptop
and run with RadEval on the server (``scorers.RadEvalScorers``). Order of work:
1. every item's two scored strings and cache keys (normalise, then strip; C3, D-104);
2. new keys only: GREEN with the failed-section re-run, ROUGE-L + BERTScore, RadGraph-XL,
   CheXbert labels per distinct text, nice-to-have metrics (a failure removes that metric for
   every row, B76);
3. rows from the cache: judge texts re-parsed under this job's parse rule;
4. corpus values on the full case lists, guards, the same-columns guard.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from vlsft_score import chexbert_f1 as cx
from vlsft_score import radgraph_f1 as rg
from vlsft_score import table
from vlsft_score.cache import PairCache
from vlsft_score.columns import SCORE_SCHEMA_VERSION, as_float
from vlsft_score.corpus import corpus_metrics
from vlsft_score.green_parse import JudgeOutput, judge_near_cap, judge_with_rerun, merge_parses
from vlsft_score.text import is_too_short, scored_text, word_count


class Scorers(Protocol):
    def judge(self, pairs: Sequence[tuple[str, str]]) -> Sequence[JudgeOutput]: ...

    def rouge_bertscore(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]: ...

    def radgraph(self, refs: Sequence[str], hyps: Sequence[str]) -> list[dict]: ...

    def chexbert(self, texts: Sequence[str]) -> list[list[int]]: ...

    def bleu(self, refs: Sequence[str], hyps: Sequence[str]) -> float: ...

    def optional(self, name: str, refs: Sequence[str], hyps: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class Item:
    meta: Mapping[str, Any]
    reference: str  # as published (D-090)
    output: str


@dataclass(frozen=True)
class Settings:
    forms: tuple[str, ...]
    key_rule: str
    none_patterns: Mapping[str, str]
    batch_size: int
    near_cap_margin: int
    too_short_threshold: float
    optional_metrics: tuple[str, ...] = ()


@dataclass
class ScoreResult:
    rows: list[dict[str, Any]]
    corpus: list[dict[str, Any]]
    guards: dict[str, dict[str, Any]]
    job_guards: dict[str, Any]
    removed_metrics: list[str]
    cache_stats: dict[str, int]
    annotations: list[dict[str, Any]] = field(default_factory=list)
    optional_errors: dict[str, str] = field(default_factory=dict)


def _score_new(
    pairs: list[tuple[str, str]], scorers: Scorers, settings: Settings
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]
    green = judge_with_rerun(pairs, scorers.judge, settings.none_patterns)
    rb = scorers.rouge_bertscore(refs, hyps)
    rgr = scorers.radgraph(refs, hyps)
    texts = list(dict.fromkeys(refs + hyps))
    labels = dict(zip(texts, scorers.chexbert(texts), strict=True))
    optional: dict[str, list[float]] = {}
    errors: dict[str, str] = {}
    for name in settings.optional_metrics:
        try:
            vals = list(scorers.optional(name, refs, hyps))
            if len(vals) != len(pairs):
                raise RuntimeError(f"{len(vals)} values for {len(pairs)} pairs")
            optional[name] = vals
        except Exception as exc:  # B76: any failure removes the metric for every arm
            errors[name] = f"{type(exc).__name__}: {exc}"
    values = []
    for i, (ref, hyp) in enumerate(pairs):
        g = green[i]
        values.append(
            {
                "green": {
                    "texts": list(g.texts),
                    "prompt_tokens": [o.prompt_tokens for o in g.outputs],
                    "judge_tokens": [o.judge_tokens for o in g.outputs],
                },
                "rougeL_f1": as_float(rb[i]["rougeL_f1"]),
                "bertscore_f1": as_float(rb[i]["bertscore_f1"]),
                "radgraph": rgr[i],
                "ref_labels": labels[ref],
                "hyp_labels": labels[hyp],
                "optional": {name: as_float(v[i]) for name, v in optional.items()},
            }
        )
    return values, errors


def _row(
    item: Item, form: str, key: str, ref_s: str, out_s: str, value: Mapping, settings: Settings
) -> dict[str, Any]:
    g = value["green"]
    parse = merge_parses(g["texts"], settings.none_patterns)
    near = [
        judge_near_cap(p, j, batch_size=settings.batch_size, margin=settings.near_cap_margin)
        for p, j in zip(g["prompt_tokens"], g["judge_tokens"], strict=True)
    ]
    near_known = [x for x in near if x is not None]
    radg = value["radgraph"]
    acc_all, acc_top5 = cx.per_case_agreement([value["ref_labels"]], [value["hyp_labels"]])
    row: dict[str, Any] = dict(item.meta)
    row.update(
        {
            "form": form,
            "score_schema_version": SCORE_SCHEMA_VERSION,
            "key_hash": key,
            "output_words": word_count(out_s),
            "output_empty": out_s == "",
            "reference_empty": ref_s == "",
            "too_short": is_too_short(out_s, settings.too_short_threshold),
            **{
                k: (as_float(v) if not k.endswith("_status") else v)
                for k, v in parse.columns().items()
            },
            "rerun_sections": list(parse.rerun_sections),
            "green_rerun": len(g["texts"]) > 1,
            "judge_near_cap": any(near_known) if near_known else None,
            "rougeL_f1": as_float(value["rougeL_f1"]),
            "bertscore_f1": as_float(value["bertscore_f1"]),
            "radgraph_simple": as_float(radg["radgraph_simple"]),
            "radgraph_partial": as_float(radg["radgraph_partial"]),
            "radgraph_complete": as_float(radg["radgraph_complete"]),
            **rg.relation_columns(radg["hyp_ann"], radg["ref_ann"]),
            "chexbert_acc_all": acc_all[0],
            "chexbert_acc_top5": acc_top5[0],
            "chexbert_ref_no_finding": bool(value["ref_labels"][cx.NO_FINDING_IDX]),
            "chexbert_hyp_no_finding": bool(value["hyp_labels"][cx.NO_FINDING_IDX]),
        }
    )
    for name in settings.optional_metrics:
        row[name] = as_float(value["optional"].get(name))
    return row


def _sentences(value: Mapping, settings: Settings) -> dict[str, dict[str, list[str]]]:
    """Error phrases per category from the final (merged) parse; empty for a missing section."""
    parse = merge_parses(value["green"]["texts"], settings.none_patterns)
    return {
        name: {x: list(parse.section(name).sentences.get(x, ())) for x in "abcdef"}
        for name in ("sig", "insig")
    }


def score_items(
    items: Sequence[Item], *, scorers: Scorers, cache: PairCache, settings: Settings
) -> ScoreResult:
    if cache.key_rule != settings.key_rule:
        raise ValueError(f"cache key rule {cache.key_rule!r} != settings {settings.key_rule!r}")
    plan = []
    for it in items:
        for form in settings.forms:
            ref_s, out_s = scored_text(it.reference, form), scored_text(it.output, form)
            plan.append((it, form, cache.key(ref_s, out_s, form), ref_s, out_s))

    new_keys: dict[str, tuple[str, str]] = {}
    reused: set[str] = set()
    for _it, _form, key, ref_s, out_s in plan:
        if cache.get(key) is None:
            new_keys.setdefault(key, (ref_s, out_s))
        else:
            reused.add(key)
    errors: dict[str, str] = {}
    if new_keys:
        values, errors = _score_new(list(new_keys.values()), scorers, settings)
        for key, value in zip(new_keys, values, strict=True):
            cache.put(key, value)

    removed = sorted(set(errors))
    for _it, _form, key, *_ in plan:  # a metric absent from any value used is removed too
        opt = cache.get(key)["optional"]
        removed.extend(m for m in settings.optional_metrics if m not in opt and m not in removed)
    kept = tuple(m for m in settings.optional_metrics if m not in removed)
    row_settings = Settings(**{**settings.__dict__, "optional_metrics": kept})

    rows = [
        _row(it, form, key, ref_s, out_s, cache.get(key), row_settings)
        for it, form, key, ref_s, out_s in plan
    ]
    table.check_same_columns(rows)

    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[table.group_key(r)].append(i)
    corpus = []
    for gkey, idx in sorted(groups.items()):
        values = [cache.get(plan[i][2]) for i in idx]
        corpus.append(
            {
                **{f: rows[idx[0]].get(f) for f in table.GROUP_FIELDS},
                "group": gkey,
                **corpus_metrics(
                    [plan[i][3] for i in idx],
                    [plan[i][4] for i in idx],
                    [v["ref_labels"] for v in values],
                    [v["hyp_labels"] for v in values],
                    scorers.bleu,
                ),
            }
        )

    raw_keys: dict[tuple[str, str], str] = {}
    if "stripped" in settings.forms:
        for it, *_ in plan:
            raw = (scored_text(it.reference, "raw"), scored_text(it.output, "raw"))
            raw_keys[raw] = (
                scored_text(it.reference, "stripped") + "\x00" + scored_text(it.output, "stripped")
            )
    by_stripped: dict[str, int] = defaultdict(int)
    for s in raw_keys.values():
        by_stripped[s] += 1
    annotations = [
        {
            "key_hash": k,
            "hyp_ann": cache.get(k)["radgraph"]["hyp_ann"],
            "ref_ann": cache.get(k)["radgraph"]["ref_ann"],
            "ref_labels": cache.get(k)["ref_labels"],
            "hyp_labels": cache.get(k)["hyp_labels"],
            "error_sentences": _sentences(cache.get(k), settings),  # spec §3.3 (S4 F-10)
        }
        for k in dict.fromkeys(p[2] for p in plan)
    ]
    return ScoreResult(
        rows=rows,
        corpus=corpus,
        guards=table.guards(rows),
        job_guards={"output_changed_score_tied": table.output_changed_score_tied(rows)},
        removed_metrics=removed,
        cache_stats={
            "new_keys": len(new_keys),
            "reused_keys": len(reused),
            "identical_only_after_strip": sum(n for n in by_stripped.values() if n > 1),
        },
        annotations=annotations,
        optional_errors=errors,
    )
