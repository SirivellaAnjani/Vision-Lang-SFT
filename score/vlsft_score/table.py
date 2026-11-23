"""Score table, guard statistics and the same-columns guard (M5 spec §3.6; D-080, B51, B76)."""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft_score import radgraph_f1 as rg
from vlsft_score.cache import jsonable
from vlsft_score.columns import NUMERIC_COLUMNS, TIE_METRICS
from vlsft_score.green_parse import FAILURE, SECTIONS

GROUP_FIELDS = ("run_id", "input_condition", "donor_pass", "form")


class ColumnGuardError(RuntimeError):
    """B76: runs in one job don't share the same metric columns."""


def group_key(row: Mapping[str, Any]) -> str:
    return "|".join(str(row.get(f)) for f in GROUP_FIELDS)


def check_same_columns(rows: Iterable[Mapping[str, Any]]) -> None:
    by_run: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_run[str(r.get("run_id"))].update(r)  # every column, metric or not
    sets = {run: frozenset(cols) for run, cols in by_run.items()}
    if len(set(sets.values())) > 1:
        first, *rest = sorted(sets.items())
        diff = {run: sorted(cols ^ first[1]) for run, cols in rest if cols != first[1]}
        raise ColumnGuardError(f"B76: metric columns differ between runs: {diff}")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    n = 0
    with Path(path).open("x", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(jsonable(r), sort_keys=True, ensure_ascii=False, allow_nan=False))
            fh.write("\n")
            n += 1
    return n


def write_scores(path: Path, rows: Sequence[Mapping[str, Any]]) -> int:
    """``scores.jsonl``: missing values are ``null``, never 0 (T-TABLE-4)."""
    return write_jsonl(path, rows)


def read_scores(path: Path, numeric: Iterable[str] = NUMERIC_COLUMNS) -> list[dict[str, Any]]:
    numeric = frozenset(numeric)
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out.append(
                    {k: math.nan if v is None and k in numeric else v for k, v in row.items()}
                )
    return out


def write_json(path: Path, obj: Any) -> None:
    text = json.dumps(jsonable(obj), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with Path(path).open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


def _share(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else math.nan


def _mean(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def _is_zero(v: float) -> bool:
    return not math.isnan(v) and v == 0


def group_guards(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D-080 item 5, B51 and R4 guards for one run x condition x donor pass x form."""
    n = len(rows)
    normal = [r for r in rows if r["chexbert_ref_no_finding"] and r["chexbert_hyp_no_finding"]]
    near = [r["judge_near_cap"] for r in rows if r["judge_near_cap"] is not None]
    gen = [r for r in rows if "hit_cap" in r]
    metric_cols = sorted({k for r in rows for k in r if k in NUMERIC_COLUMNS})
    return {
        "n": n,
        "green_parse_failure_rate": {
            s: _share([r[f"green_{s}_status"] == FAILURE for r in rows]) for s in SECTIONS
        },
        "green_rerun_count": sum(bool(r["green_rerun"]) for r in rows),
        "judge_near_cap_rate": _share(near),
        "empty_output_rate": _share([r["output_empty"] for r in rows]),
        "bertscore_empty_output_share": _share([r["output_empty"] for r in rows]),
        "reference_empty_rate": _share([r["reference_empty"] for r in rows]),
        "too_short_rate": _share([r["too_short"] for r in rows]),
        "mean_output_words": _mean(float(r["output_words"]) for r in rows),
        "mean_matched": _mean(r["green_matched"] for r in rows),
        "zero_matched_zero_sig_share": _share(
            [_is_zero(r["green_matched"]) and _is_zero(r["green_sig_count"]) for r in rows]
        ),
        "green_normal_pair_share": _share([r in normal for r in rows]),
        "green_normal_pair_zero_sig_share": _share(
            [_is_zero(r["green_sig_count"]) for r in normal]
        ),
        "radgraph": rg.guard_shares(rows),
        "radgraph_relation_conditional": rg.conditional_view(rows),
        "nan_counts": {c: sum(math.isnan(r[c]) for r in rows if c in r) for c in metric_cols},
        "hit_cap_rate": _share([bool(r["hit_cap"]) for r in gen]) if gen else None,
        "prefix_rate": (
            _share([bool(r["starts_with_impression_prefix"]) for r in gen]) if gen else None
        ),
    }


def guards(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
    return {k: group_guards(v) for k, v in sorted(groups.items())}


def output_changed_score_tied(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """B51: for each form, pairs of runs on one case whose outputs differ but a metric ties."""
    by_cell: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("run_id") is not None:
            by_cell[(r["form"], r["case_id"], r["input_condition"], r["donor_pass"])].append(r)
    out: dict[str, dict[str, Any]] = {}
    for (form, *_), cell in sorted(by_cell.items(), key=lambda kv: str(kv[0])):
        stats = out.setdefault(form, {"pairs_changed": 0, **dict.fromkeys(TIE_METRICS, 0)})
        for a, b in itertools.combinations(cell, 2):
            if a["run_id"] == b["run_id"] or a["key_hash"] == b["key_hash"]:
                continue
            stats["pairs_changed"] += 1
            for m in TIE_METRICS:
                va, vb = a.get(m, math.nan), b.get(m, math.nan)
                stats[m] += int(not math.isnan(va) and va == vb)
    for stats in out.values():
        k = stats["pairs_changed"]
        for m in TIE_METRICS:
            stats[m] = stats[m] / k if k else math.nan
    return out
