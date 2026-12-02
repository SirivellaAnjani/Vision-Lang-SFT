"""The shared case x seed table (vlsft.analysis.table)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from vlsft.analysis import table as T
from vlsft.analysis.synthetic import make_cases, make_table


def test_cases_sorted_by_uid_and_groups_reindexed() -> None:
    rows = [
        {"uid": "30", "slice": "T10", "group_id": "7", "label_normal": "False"},
        {"uid": "4", "slice": "T20", "group_id": "9", "label_normal": "True"},
        {"uid": "12", "slice": "V", "group_id": "7", "label_normal": "True"},
        {"uid": "5", "slice": "T20", "group_id": "7", "label_normal": "True"},
    ]
    c = T.Cases.from_split_rows(rows)
    assert c.ids == ("4", "5", "30")  # V left out, uid order (numeric, not string)
    assert c.group.tolist() == [0, 1, 1]
    assert c.n_groups == 2
    assert c.label_normal.tolist() == [True, True, False]


def test_values_missing_is_nan_never_zero_and_orientation() -> None:
    cases = make_cases([0, 1])
    rouge_img = np.array([[0.5, 0.6], [0.2, np.nan]])
    rouge_no = np.array([[0.4, 0.6], [0.3, 0.1]])
    green_img = np.array([[1, 2], [0, 0]], dtype=float)
    green_no = np.array([[3, 2], [0, 1]], dtype=float)
    t = make_table(
        cases,
        [1000, 2000],
        {
            T.IMAGE: {"rougeL_f1": rouge_img, "green_sig_count": green_img},
            T.NO_IMAGE: {"rougeL_f1": rouge_no, "green_sig_count": green_no},
        },
    )
    d = T.oriented_delta(t, "rougeL_f1", T.IMAGE, T.NO_IMAGE)
    assert d[0].tolist() == pytest.approx([0.1, 0.0])
    assert math.isnan(d[1, 1])
    g = T.oriented_delta(t, "green_sig_count", T.IMAGE, T.NO_IMAGE)
    assert g.tolist() == [[2.0, 0.0], [0.0, 1.0]]  # comparator - image: fewer errors = helped
    assert T.complete_cases(d).tolist() == [True, False]


def test_refuses_duplicates_unknown_seed_foreign_case_and_mixed_runs() -> None:
    cases = make_cases([0])
    base = {
        "run_id": "g1",
        "arm": "A1",
        "seed": 1000,
        "case_id": "1",
        "input_condition": "real",
        "donor_pass": None,
        "form": "stripped",
        "rougeL_f1": 0.1,
    }
    with pytest.raises(T.TableError, match="twice"):
        T.Table.build(cases, [1000], [base, dict(base)])
    with pytest.raises(T.TableError, match="seed 2000"):
        T.Table.build(cases, [1000], [dict(base, seed=2000)])
    with pytest.raises(T.TableError, match="outside"):
        T.Table.build(cases, [1000], [dict(base, case_id="99")])
    two = make_cases([0, 1])
    with pytest.raises(T.TableError, match="mixes runs"):
        T.Table.build(two, [1000], [base, dict(base, case_id="2", run_id="g2")])

    # Sonnet m-4: separate T20 and T10 runs of the same cell/seed merge cleanly, while mixing
    # two runs within the same slice still raises TableError.
    split_cases = T.Cases.from_split_rows(
        [
            {"uid": "1", "slice": "T20", "group_id": "1", "label_normal": "True"},
            {"uid": "2", "slice": "T20", "group_id": "2", "label_normal": "True"},
            {"uid": "3", "slice": "T10", "group_id": "3", "label_normal": "False"},
        ]
    )
    tbl = T.Table.build(
        split_cases,
        [1000],
        [
            dict(base, case_id="1", run_id="gen-t20"),
            dict(base, case_id="2", run_id="gen-t20"),
            dict(base, case_id="3", run_id="gen-t10"),
        ],
    )
    assert tbl.values("rougeL_f1", T.IMAGE).shape == (3, 1)
    with pytest.raises(T.TableError, match=r"slice T20.*mixes runs"):
        T.Table.build(
            split_cases,
            [1000],
            [
                dict(base, case_id="1", run_id="gen-t20-a"),
                dict(base, case_id="2", run_id="gen-t20-b"),
                dict(base, case_id="3", run_id="gen-t10"),
            ],
        )


def test_load_reads_score_and_generation_runs(tmp_path) -> None:
    runs_dir, split = tmp_path / "runs", tmp_path / "split"
    split.mkdir()
    (split / "split.csv").write_text(
        "uid,slice,group_id,label_normal,mesh_stratum,dup_stratum,big_group\n"
        "1,T20,5,True,normal,singleton,False\n2,V,6,True,normal,singleton,False\n",
        encoding="utf-8",
    )
    for rid, rows in {
        "score1": [
            {
                "run_id": "gen1",
                "arm": "A1",
                "seed": 1000,
                "case_id": "1",
                "input_condition": "real",
                "donor_pass": None,
                "form": "stripped",
                "rougeL_f1": 0.25,
            }
        ],
        "gen1": [
            {
                "run_id": "gen1",
                "arm": "A1",
                "seed": 1000,
                "case_id": "1",
                "input_condition": "real",
                "donor_pass": None,
                "output": "No acute disease.",
            },
            {
                "run_id": "gen1",
                "arm": "A1",
                "seed": 1000,
                "case_id": "2",
                "input_condition": "real",
                "donor_pass": None,
                "output": "V case, ignored",
            },
        ],
    }.items():
        (runs_dir / rid).mkdir(parents=True)
        name = "scores.jsonl" if rid.startswith("score") else "generations.jsonl"
        (runs_dir / rid / name).write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
        (runs_dir / rid / "STATUS").write_text("done\n", "utf-8")
    t = T.load(runs_dir, split, ["score1"], [1000], primary_form="stripped")
    assert t.values("rougeL_f1", T.IMAGE).tolist() == [[0.25]]
    assert t.outputs(T.IMAGE).tolist() == [["No acute disease."]]
    assert t.sources["generation_runs"] == ["gen1"]
    (runs_dir / "gen1" / "STATUS").write_text("running\n", "utf-8")
    with pytest.raises(T.TableError, match="not done"):
        T.load(runs_dir, split, ["score1"], [1000], primary_form="stripped")


def test_table_build_rejects_mixed_models_across_slices() -> None:
    """Opus R-m1 / Sonnet N-m3: T20 + T10 runs may merge per (cell, seed) only when they share
    the same (parent_run, checkpoint)."""
    cases = T.Cases.from_split_rows(
        [
            {"uid": "1", "slice": "T20", "group_id": "1", "label_normal": "True"},
            {"uid": "2", "slice": "T10", "group_id": "2", "label_normal": "False"},
        ]
    )
    base_score = [
        {
            "run_id": "gen-t20",
            "arm": "A1",
            "seed": 1000,
            "case_id": "1",
            "input_condition": "real",
            "donor_pass": None,
            "form": "stripped",
            "rougeL_f1": 0.4,
        },
        {
            "run_id": "gen-t10",
            "arm": "A1",
            "seed": 1000,
            "case_id": "2",
            "input_condition": "real",
            "donor_pass": None,
            "form": "stripped",
            "rougeL_f1": 0.5,
        },
    ]
    same_model_gens = [
        {
            "run_id": "gen-t20",
            "parent_run": "main-train-A1-s1000-HEADLINE",
            "checkpoint": "checkpoint-5",
            "arm": "A1",
            "seed": 1000,
            "case_id": "1",
            "input_condition": "real",
            "donor_pass": None,
            "output": "a",
        },
        {
            "run_id": "gen-t10",
            "parent_run": "main-train-A1-s1000-HEADLINE",
            "checkpoint": "checkpoint-5",
            "arm": "A1",
            "seed": 1000,
            "case_id": "2",
            "input_condition": "real",
            "donor_pass": None,
            "output": "b",
        },
    ]
    t_ok = T.Table.build(cases, [1000], base_score, same_model_gens)
    assert t_ok.values("rougeL_f1", T.IMAGE).tolist() == [[0.4], [0.5]]

    # Mixed training run (headline T20 + D-055 T10) -> refused
    mixed_parent = [
        same_model_gens[0],
        {
            **same_model_gens[1],
            "parent_run": "main-train-A1-s1000-D055",
            "checkpoint": "checkpoint-10",
        },
    ]
    with pytest.raises(T.TableError, match="mixes models across slices"):
        T.Table.build(cases, [1000], base_score, mixed_parent)

    # Mixed checkpoint (pick T20 + e5 T10) -> refused
    mixed_ckpt = [
        same_model_gens[0],
        {**same_model_gens[1], "checkpoint": "checkpoint-10"},
    ]
    with pytest.raises(T.TableError, match="mixes models across slices"):
        T.Table.build(cases, [1000], base_score, mixed_ckpt)
