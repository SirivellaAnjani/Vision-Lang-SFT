"""D-147 perturbation job (vlsft.perturb; track m6). Light, synthetic generation folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_positive_control import GOLDEN
from vlsft import perturb, runs, schema
from vlsft.train import load_cfg

UIDS = [str(5000 + i) for i in range(160)]
OUT = {u: GOLDEN[i % len(GOLDEN)][2] for i, u in enumerate(UIDS)}
REFS = {u: (GOLDEN[i % len(GOLDEN)][3] or GOLDEN[i % len(GOLDEN)][2]) for i, u in enumerate(UIDS)}


def gen_run(
    root: Path,
    name: str,
    uids: list[str],
    *,
    seed: int = 1000,
    cond: str = "no_image",
    donor: str | None = None,
) -> str:
    folder = root / "runs" / name
    folder.mkdir(parents=True)
    rows = [
        {
            "schema_version": schema.SCHEMA_VERSION,
            "run_id": name,
            "parent_run": "main-train-A1-x",
            "checkpoint": "checkpoint-600",
            "arm": "A1",
            "seed": seed,
            "case_id": u,
            "split": "T",
            "input_condition": cond,
            "donor_pass": donor,
            "donor_case_id": UIDS[(UIDS.index(u) + 1) % len(UIDS)] if donor else None,
            "frontal_image_id": None,
            "flipped": False,
            "medoid_id": None,
            "output": OUT[u],
            "n_new_tokens": 9,
            "hit_cap": False,
            "starts_with_impression_prefix": False,
            "decoding": {"do_sample": False},
            "seconds": 0.1,
        }
        for u in uids
    ]
    schema.write_generations(folder / "generations.jsonl", rows)
    runs.set_status(folder, runs.DONE)
    return name


def job(root: Path, gens: list[str], **kw):
    return perturb.perturb_job(
        load_cfg("A1"), root, gen_ids=gens, refs=REFS, expected_uids=UIDS, inputs={"x": "y"}, **kw
    )


def test_two_test_runs_make_one_assignment_with_a_read_sheet(tmp_path: Path) -> None:
    gens = [
        gen_run(tmp_path, "main-gen-A1-s1000-noimg-a", UIDS[:100]),
        gen_run(tmp_path, "main-gen-A1-s1000-noimg-b", UIDS[100:]),
    ]
    folder, res = job(tmp_path, gens)
    assert res["n"] == 160 and res["n_inj"] == 16 and res["edits"] == 16
    assert res["read_sheet"] and (folder / "read_sheet.md").is_file()
    rows = [json.loads(x) for x in (folder / "assignment.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 16 and all(r["edited"] != r["original"] for r in rows)
    pairs = [json.loads(x) for x in (folder / "pairs.jsonl").read_text("utf-8").splitlines()]
    assert {p["case_id"] for p in pairs} == {r["uid"] for r in rows}
    assert all(p["reference"] == REFS[p["case_id"]] for p in pairs)
    assert runs.read_status(folder) == runs.DONE


def test_pairs_file_passes_the_scorers_loader(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score"))  # as tests/score do
    from vlsft_score import load

    folder, _ = job(tmp_path, [gen_run(tmp_path, "main-gen-A1-s1000-noimg-a", UIDS)])
    rows, info = load.load_pairs(folder / "pairs.jsonl")
    assert info.rows == len(rows) == 16


def test_no_read_sheet_for_other_seeds_and_same_edits(tmp_path: Path) -> None:
    _, r1 = job(tmp_path, [gen_run(tmp_path, "main-gen-A1-s1000-noimg-a", UIDS)])
    f2, r2 = job(tmp_path, [gen_run(tmp_path, "main-gen-A1-s2000-noimg-a", UIDS, seed=2000)])
    assert not r2["read_sheet"] and not (f2 / "read_sheet.md").exists()
    # D-147: the same stream for every seed, so identical outputs get identical edits
    assert r1["assignment_sha256"] == r2["assignment_sha256"]


def test_refuses_a_partial_test_set_or_a_non_test_split(tmp_path: Path) -> None:
    with pytest.raises(perturb.PerturbError, match="expected test cases"):
        job(tmp_path, [gen_run(tmp_path, "main-gen-A1-s1000-noimg-a", UIDS[:100])])


def test_opposite_label_donor_outputs_are_a_comparator_same_label_is_not(tmp_path: Path) -> None:
    """D-245 / C-3: the mismatched TOST family's gate perturbs the opposite-label donor outputs."""
    g = gen_run(tmp_path, "main-gen-A1-s1000-mism-a", UIDS, cond="donor", donor="opposite_label")
    folder, res = job(tmp_path, [g])
    assert res["donor_pass"] == "opposite_label" and res["edits"] == 16
    assert "-d147-mismopp-" in folder.name
    g2 = gen_run(tmp_path, "main-gen-A1-s1000-mism-b", UIDS, cond="donor", donor="same_label")
    with pytest.raises(perturb.PerturbError, match="same_label"):
        job(tmp_path, [g2])
