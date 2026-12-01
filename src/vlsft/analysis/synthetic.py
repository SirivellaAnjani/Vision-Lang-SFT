"""Synthetic tables for tests: every analysis module is tested on inputs whose answers can be
worked out by hand (track final-analysis-code)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vlsft.analysis.table import Cases, Cell, Table


def make_cases(
    groups: Sequence[int],
    *,
    label_normal: Sequence[bool] | None = None,
    mesh_stratum: Sequence[str] | None = None,
    dup_stratum: Sequence[str] | None = None,
    big_group: Sequence[bool] | None = None,
) -> Cases:
    n = len(groups)
    rows = [
        {
            "uid": str(i + 1),
            "slice": "T20",
            "group_id": str(g),
            "label_normal": str(bool(label_normal[i]) if label_normal is not None else True),
            "mesh_stratum": mesh_stratum[i] if mesh_stratum is not None else "normal",
            "dup_stratum": dup_stratum[i] if dup_stratum is not None else "singleton",
            "big_group": str(bool(big_group[i]) if big_group is not None else False),
        }
        for i, g in enumerate(groups)
    ]
    return Cases.from_split_rows(rows, ("T20",)) if n else Cases.from_split_rows([], ("T20",))


def make_table(
    cases: Cases,
    seeds: Sequence[int],
    cells: Mapping[Cell, Mapping[str, Any]],
    *,
    outputs: Mapping[Cell, Any] | None = None,
    gen_fields: Mapping[Cell, Mapping[str, Any]] | None = None,
    form: str = "stripped",
    forms: Mapping[str, Mapping[Cell, Mapping[str, Any]]] | None = None,
) -> Table:
    """``cells[cell][field]`` is an (n, S) array (or a scalar broadcast to it); NaN / None in a
    metric array means a missing value, and a cell's row is missing where *every* field is None.
    ``outputs[cell]`` is an (n, S) array of strings for the generation rows."""
    S = len(seeds)
    score_rows: list[dict[str, Any]] = []
    gen_rows: list[dict[str, Any]] = []

    def rows_for(cell: Cell, fields: Mapping[str, Any], frm: str) -> None:
        arm, cond, dp = cell
        arrs = {
            k: np.broadcast_to(np.asarray(v, dtype=object), (cases.n, S)) for k, v in fields.items()
        }
        for i, c in enumerate(cases.ids):
            for j, s in enumerate(seeds):
                vals = {k: _clean(a[i, j]) for k, a in arrs.items()}
                if vals and all(v is None for v in vals.values()):
                    continue
                score_rows.append(
                    {
                        "run_id": f"gen-{arm}-{cond}-{dp}-s{s}",
                        "arm": arm,
                        "seed": s,
                        "case_id": c,
                        "split": "T",
                        "input_condition": cond,
                        "donor_pass": dp,
                        "form": frm,
                        **vals,
                    }
                )

    for cell, fields in cells.items():
        rows_for(cell, fields, form)
    for frm, fc in (forms or {}).items():
        for cell, fields in fc.items():
            rows_for(cell, fields, frm)
    all_gen = set(outputs or {}) | set(gen_fields or {})
    for cell in all_gen:
        arm, cond, dp = cell
        out = np.broadcast_to(np.asarray((outputs or {}).get(cell, ""), dtype=object), (cases.n, S))
        extra = {
            k: np.broadcast_to(np.asarray(v, dtype=object), (cases.n, S))
            for k, v in (gen_fields or {}).get(cell, {}).items()
        }
        for i, c in enumerate(cases.ids):
            for j, s in enumerate(seeds):
                if out[i, j] is None:
                    continue
                gen_rows.append(
                    {
                        "run_id": f"gen-{arm}-{cond}-{dp}-s{s}",
                        "arm": arm,
                        "seed": s,
                        "case_id": c,
                        "input_condition": cond,
                        "donor_pass": dp,
                        "output": out[i, j],
                        "hit_cap": False,
                        **{k: _clean(a[i, j]) for k, a in extra.items()},
                    }
                )
    return Table.build(cases, seeds, score_rows, gen_rows, primary_form=form)


def _clean(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v
