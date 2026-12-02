"""The case x seed table every final-analysis module reads (track final-analysis-code, 2026-11-30).

One ``Table`` holds the test cases of ``split-v1`` (T20 + T10 under D-196, N = 962), their D-037
groups and labels, and, per *cell* = (arm, input_condition, donor_pass), the M5 score rows per
scored form and the generation rows, each laid out as an (n_cases x n_seeds) object array with
``None`` where a run has no row for a case. Missing is never 0 (D-080): ``values`` returns NaN for a
missing row or a missing metric value.

Pure builders (``Table.build``) take parsed rows, so every module is tested on synthetic inputs;
``load`` reads the run folders. Conventions shared by the modules:

- **Orientation (plan "Delta convention", D-077):** Delta = score(image) - score(comparator), so
  positive = "the image helped"; for the GREEN counts Delta = comparator - image
  (``oriented_delta``).
- **Cells:** A1 with its image ``("A1", "real", None)``; A1 image withheld
  ``("A1", "no_image", None)``; Bt ``("Bt", "no_image", None)``; donor passes
  ``("A1", "donor", "opposite_label" | "same_label")``; medoid ``("A1", "medoid", None)``.
- **Seeds:** columns follow ``seeds`` (the main seeds 1000-5000, D-087); type (i) and type (ii)
  pair columns by seed integer.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TEST_SLICES = ("T20", "T10")  # D-196: test = T20 + T10

# Metrics where fewer is better (GREEN error counts): Delta is comparator - image (D-077).
LOWER_IS_BETTER = frozenset(
    {
        "green_sig_count",
        "green_insig_count",
        "green_total_count",
        *(f"green_sig_{x}" for x in "abcdef"),
        *(f"green_insig_{x}" for x in "abcdef"),
    }
)
PRIMARIES = ("rougeL_f1", "radgraph_partial", "green_sig_count")  # D-076-D-078, D-172

IMAGE = ("A1", "real", None)
NO_IMAGE = ("A1", "no_image", None)
BT = ("Bt", "no_image", None)
DONOR_OPP = ("A1", "donor", "opposite_label")
DONOR_SAME = ("A1", "donor", "same_label")
MEDOID = ("A1", "medoid", None)

Cell = tuple[str, str, "str | None"]


class TableError(RuntimeError):
    """The inputs don't form one clean case x seed table (refuse, never guess)."""


@dataclass(frozen=True)
class Cases:
    """The analysed cases, sorted by uid, with their D-037 groups (indexed 0..G-1) and labels."""

    ids: tuple[str, ...]
    slices: tuple[str, ...]
    group: np.ndarray  # int, 0..G-1, in order of first appearance
    group_id: np.ndarray  # the split's D-037 group id
    label_normal: np.ndarray  # bool, D-174 narrow regex label (split.csv)
    mesh_stratum: tuple[str, ...]  # D-102 3-level cut (split.csv)
    dup_stratum: tuple[str, ...]  # D-118: multi / singleton
    big_group: np.ndarray  # bool, D-118

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def n_groups(self) -> int:
        return int(self.group.max()) + 1 if self.n else 0

    def index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.ids)}

    @classmethod
    def from_split_rows(
        cls, rows: Iterable[Mapping[str, Any]], slices: Sequence[str] = TEST_SLICES
    ) -> Cases:
        keep = sorted((r for r in rows if r["slice"] in slices), key=lambda r: int(r["uid"]))
        if not keep:
            raise TableError(f"no split rows in slices {list(slices)}")
        gid = np.array([int(r["group_id"]) for r in keep])
        _, first = np.unique(gid, return_index=True)
        order = {g: k for k, g in enumerate(gid[np.sort(first)])}
        return cls(
            ids=tuple(str(int(r["uid"])) for r in keep),
            slices=tuple(str(r["slice"]) for r in keep),
            group=np.array([order[g] for g in gid], dtype=np.int64),
            group_id=gid,
            label_normal=np.array([_as_bool(r["label_normal"]) for r in keep]),
            mesh_stratum=tuple(str(r.get("mesh_stratum", "")) for r in keep),
            dup_stratum=tuple(str(r.get("dup_stratum", "")) for r in keep),
            big_group=np.array([_as_bool(r.get("big_group", False)) for r in keep]),
        )


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1"):
        return True
    if s in ("false", "0"):
        return False
    raise TableError(f"not a boolean: {v!r}")


@dataclass(frozen=True)
class Table:
    cases: Cases
    seeds: tuple[int, ...]
    primary_form: str
    scores: Mapping[tuple[str, str, str | None, str], np.ndarray]  # (cell + form) -> rows (n, S)
    gens: Mapping[Cell, np.ndarray]  # cell -> generation rows (n, S)
    sources: Mapping[str, Any] = field(default_factory=dict)

    # ----- builders -----

    @classmethod
    def build(
        cls,
        cases: Cases,
        seeds: Sequence[int],
        score_rows: Iterable[Mapping[str, Any]],
        gen_rows: Iterable[Mapping[str, Any]] = (),
        *,
        primary_form: str = "stripped",
    ) -> Table:
        """Lay rows out by cell. A row for a case outside ``cases``, an unknown seed, or a case seen
        twice in one (cell, form, seed) raises: the inputs must be exactly the runs analysed."""
        seeds = tuple(int(s) for s in seeds)
        if len(set(seeds)) != len(seeds):
            raise TableError(f"seeds repeat: {seeds}")
        idx, sidx = cases.index(), {s: j for j, s in enumerate(seeds)}
        scores: dict[tuple[str, str, str | None, str], np.ndarray] = {}
        gens: dict[Cell, np.ndarray] = {}
        runs_of: dict[tuple, set[str]] = {}
        models_of: dict[tuple[tuple, int], set[tuple[str | None, str | None]]] = {}

        def place(store: dict, key: tuple, r: Mapping[str, Any], what: str) -> None:
            c, s = str(r["case_id"]), int(r["seed"])
            if c not in idx:
                raise TableError(f"{what} row for case {c} outside the analysed cases ({key})")
            if s not in sidx:
                raise TableError(f"{what} row with seed {s} not in {seeds} ({key})")
            arr = store.setdefault(key, np.full((cases.n, len(seeds)), None, dtype=object))
            if arr[idx[c], sidx[s]] is not None:
                raise TableError(f"case {c} seed {s} twice in {what} cell {key}")
            arr[idx[c], sidx[s]] = r
            runs_of.setdefault((what, key, cases.slices[idx[c]], s), set()).add(
                str(r.get("run_id"))
            )
            if what == "generation" and ("parent_run" in r or "checkpoint" in r):
                models_of.setdefault((key, s), set()).add(
                    (
                        None if r.get("parent_run") is None else str(r["parent_run"]),
                        None if r.get("checkpoint") is None else str(r["checkpoint"]),
                    )
                )

        for r in score_rows:
            place(
                scores, (r["arm"], r["input_condition"], r.get("donor_pass"), r["form"]), r, "score"
            )
        for r in gen_rows:
            place(gens, (r["arm"], r["input_condition"], r.get("donor_pass")), r, "generation")
        for (what, key, sl, s), rids in runs_of.items():
            if len(rids) != 1:
                raise TableError(f"{what} cell {key} slice {sl} seed {s} mixes runs {sorted(rids)}")
        for (key, s), models in models_of.items():
            if len(models) != 1:
                shown = sorted(
                    models,
                    key=lambda x: ("" if x[0] is None else x[0], "" if x[1] is None else x[1]),
                )
                raise TableError(
                    f"generation cell {key} seed {s} mixes models across slices: {shown}"
                )
        return cls(cases, seeds, primary_form, scores, gens)

    # ----- reading -----

    def has(self, cell: Cell, form: str | None = None) -> bool:
        return (*cell, form or self.primary_form) in self.scores

    def has_gen(self, cell: Cell) -> bool:
        return tuple(cell) in self.gens

    def score_rows(self, cell: Cell, form: str | None = None) -> np.ndarray:
        key = (*cell, form or self.primary_form)
        if key not in self.scores:
            raise TableError(f"no score rows for cell {key}; have {sorted(self.scores, key=str)}")
        return self.scores[key]

    def gen_rows(self, cell: Cell) -> np.ndarray:
        if tuple(cell) not in self.gens:
            raise TableError(
                f"no generation rows for cell {cell}; have {sorted(self.gens, key=str)}"
            )
        return self.gens[tuple(cell)]

    def values(self, metric: str, cell: Cell, form: str | None = None) -> np.ndarray:
        """(n, S) float array of a metric; NaN where the row or the value is missing (D-080)."""
        rows = self.score_rows(cell, form)
        out = np.full(rows.shape, math.nan)
        for (i, j), r in np.ndenumerate(rows):
            if r is not None and r.get(metric) is not None:
                v = r[metric]
                if isinstance(v, bool):
                    raise TableError(f"{metric} is a bool in cell {cell}")
                out[i, j] = float(v)
        return out

    def score_field(self, name: str, cell: Cell, form: str | None = None) -> np.ndarray:
        rows = self.score_rows(cell, form)
        return _field(rows, name)

    def gen_field(self, name: str, cell: Cell) -> np.ndarray:
        return _field(self.gen_rows(cell), name)

    def outputs(self, cell: Cell) -> np.ndarray:
        """(n, S) object array of raw output strings; None where the run has no row."""
        return self.gen_field("output", cell)


def _field(rows: np.ndarray, name: str) -> np.ndarray:
    out = np.full(rows.shape, None, dtype=object)
    for ij, r in np.ndenumerate(rows):
        if r is not None:
            out[ij] = r.get(name)
    return out


def oriented_delta(
    table: Table, metric: str, image: Cell, comparator: Cell, form: str | None = None
) -> np.ndarray:
    """(n, S) Delta with positive = the image side is better (plan Delta convention; D-077)."""
    a = table.values(metric, image, form)
    b = table.values(metric, comparator, form)
    return b - a if metric in LOWER_IS_BETTER else a - b


def complete_cases(*arrays: np.ndarray) -> np.ndarray:
    """Cases finite in every run of every array (D-130: complete-case across the contrast)."""
    ok = np.ones(arrays[0].shape[0], dtype=bool)
    for a in arrays:
        ok &= np.all(np.isfinite(a.astype(float)), axis=tuple(range(1, a.ndim)))
    return ok


# ----- reading run folders (server) -----


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def read_split_rows(split_folder: Path) -> list[dict[str, str]]:
    with (split_folder / "split.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_references(split_folder: Path) -> dict[str, str]:
    return {
        str(r["case_id"]): r["impression"] for r in _read_jsonl(split_folder / "references.jsonl")
    }


def load(
    runs_dir: Path,
    split_folder: Path,
    score_ids: Sequence[str],
    seeds: Sequence[int],
    *,
    primary_form: str,
    slices: Sequence[str] = TEST_SLICES,
    require_done: bool = True,
) -> Table:
    """Read the named M5 score runs and the generation runs their rows name (``run_id``)."""
    from vlsft import runs

    score_rows: list[dict[str, Any]] = []
    for sid in score_ids:
        folder = runs_dir / sid
        if require_done and runs.read_status(folder) != runs.DONE:
            raise TableError(f"score run {sid}: STATUS is not done")
        score_rows += [r for r in _read_jsonl(folder / "scores.jsonl") if r.get("run_id")]
    gen_ids = sorted({str(r["run_id"]) for r in score_rows})
    gen_rows: list[dict[str, Any]] = []
    for gid in gen_ids:
        folder = runs_dir / gid
        if require_done and runs.read_status(folder) != runs.DONE:
            raise TableError(f"generation run {gid}: STATUS is not done")
        gen_rows += _read_jsonl(folder / "generations.jsonl")
    cases = Cases.from_split_rows(read_split_rows(split_folder), slices)
    keep = set(cases.ids)
    t = Table.build(
        cases,
        seeds,
        score_rows,
        [r for r in gen_rows if str(r["case_id"]) in keep],
        primary_form=primary_form,
    )
    return Table(
        t.cases,
        t.seeds,
        t.primary_form,
        t.scores,
        t.gens,
        {"score_runs": list(score_ids), "generation_runs": gen_ids},
    )
