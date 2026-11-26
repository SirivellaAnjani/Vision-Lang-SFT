"""D-113 P9 gates (vlsft.p9gates; track m6): empty, cap-hit and S4 on 64 + V. Light."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlsft import p9gates, runs, schema
from vlsft.train import load_cfg

V = [str(i) for i in range(100, 200)]  # 100 V cases
MON = V[:20]
NORMAL = "No acute cardiopulmonary abnormality."
REFS = {c: (NORMAL if int(c) % 4 == 0 else f"Finding number {c} in the left lung.") for c in V}


def gen_run(
    root: Path,
    name: str,
    outputs: dict[str, str],
    *,
    arm: str = "A1",
    seed: int = 9000,
    cond: str = "real",
    caps: set[str] = frozenset(),
) -> str:
    folder = root / "runs" / name
    folder.mkdir(parents=True)
    rows = [
        {
            "schema_version": schema.SCHEMA_VERSION,
            "run_id": name,
            "parent_run": "pilot-train-A1-x",
            "checkpoint": "checkpoint-600",
            "arm": arm,
            "seed": seed,
            "case_id": c,
            "split": "V",
            "input_condition": cond,
            "donor_pass": None,
            "donor_case_id": None,
            "frontal_image_id": None,
            "flipped": False,
            "medoid_id": None,
            "output": o,
            "n_new_tokens": 128 if c in caps else 9,
            "hit_cap": c in caps,
            "starts_with_impression_prefix": False,
            "decoding": {"do_sample": False},
            "seconds": 0.1,
        }
        for c, o in outputs.items()
    ]
    schema.write_generations(folder / "generations.jsonl", rows)
    runs.set_status(folder, runs.DONE)
    return name


def job(root: Path, gens: list[str]) -> dict:
    (root / "analysis").mkdir(exist_ok=True)
    _, res = p9gates.gates_job(
        load_cfg("A1"), root, gen_ids=gens, refs=REFS, v_ids=V, monitor=MON, inputs={"x": "y"}
    )
    return res


def test_healthy_outputs_pass_every_gate(tmp_path: Path) -> None:
    res = job(tmp_path, [gen_run(tmp_path, "g1", dict(REFS))])
    assert res["empty_pass"] and not res["s4_fires"] and not res["cap_inspect"]
    v = res["runs"][0]["V"]
    assert v["s4_points"] == pytest.approx(0.0)
    assert v["top1_reference_share"] == pytest.approx(0.25)


def test_collapse_fires_s4_and_one_empty_fails_the_hard_gate(tmp_path: Path) -> None:
    outs = dict.fromkeys(V, NORMAL)
    outs[V[-1]] = "   "
    res = job(tmp_path, [gen_run(tmp_path, "g1", outs, caps={V[0], V[1]})])
    assert res["s4_fires"]  # ~99% vs 25% top-1 share
    assert not res["empty_pass"]
    v = res["runs"][0]["V"]
    assert v["empty"] == 1 and v["cap_hits"] == 2 and res["cap_inspect"]
    assert res["runs"][0]["monitor64"]["empty"] == 0  # the empty case is outside the monitor set


def test_matcher_ignores_case_and_punctuation_but_keeps_xxxx(tmp_path: Path) -> None:
    outs = dict(REFS)
    for c in V[:10]:
        outs[c] = "no ACUTE cardiopulmonary abnormality"
    res = job(tmp_path, [gen_run(tmp_path, "g1", outs)])
    assert res["runs"][0]["V"]["top1_generated_key"] == "no acute cardiopulmonary abnormality"


def test_only_seed_9000_in_the_trained_condition_is_gated(tmp_path: Path) -> None:
    bad = dict.fromkeys(V, NORMAL)
    gens = [
        gen_run(tmp_path, "g1", dict(REFS)),
        gen_run(tmp_path, "g2", bad, seed=8000),
        gen_run(tmp_path, "g3", bad, cond="no_image"),
    ]
    res = job(tmp_path, gens)
    assert not res["s4_fires"]
    assert [r["gated"] for r in res["runs"]] == [True, False, False]
    assert json.loads(
        (tmp_path / "analysis" / res["analysis_id"] / "gates.json").read_text("utf-8")
    )


def test_refuses_without_a_gated_run_or_on_mixed_rows(tmp_path: Path) -> None:
    with pytest.raises(p9gates.GatesError, match="no gated run"):
        job(tmp_path, [gen_run(tmp_path, "g1", dict(REFS), seed=8000)])
    with pytest.raises(p9gates.GatesError, match="no output"):
        job(tmp_path, [gen_run(tmp_path, "g2", {c: REFS[c] for c in V[:50]})])
