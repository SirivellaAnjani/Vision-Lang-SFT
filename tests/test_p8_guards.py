"""Guards owed before P8 and the main run's generation (track p8-guards, 2026-11-30).

- D-209: the always-on generation input check (``vlsft.generate.check_input_ids``).
- D-185: the medoid pass (id + grid assert) and the pilot triad's one case set with the medoid's
  D-037 group dropped from all three conditions (``vlsft.p8extras.triad_case_set``).
- D-086: the 1.05 comparison pass (override, run-ID suffix, P8 wiring, readout).
- D-087: the step-0 LoRA hash (``vlsft.model.lora_init_sha256``).
The pure parts run on the laptop; the ``train_env`` ones need torch + the pinned test assets (CI).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

PAD = 151655  # any id works for the pure check; the real one comes from the tokenizer


def gen() -> Any:
    pytest.importorskip("PIL")
    from vlsft import generate as G

    return G


def ids_with(n_pads: int) -> list[int]:
    return [1, 2, *([PAD] * n_pads), 3, 4]


# ----- D-209 -----


def test_d209_image_input_passes_and_counts_its_image_tokens() -> None:
    G = gen()
    grid = [[1, 4, 6]]  # 24 patches / 2**2 = 6 tokens
    n = G.check_input_ids(
        ids_with(6),
        n_images=1,
        has_pixels=True,
        grid=grid,
        image_pad_id=PAD,
        merge_size=2,
        noimg_ids=[1, 2, 3, 4],
        case_id=7,
    )
    assert n == 6


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"has_pixels": False}, "without pixel values"),
        ({"grid": None}, "without pixel values or grid"),
        ({"grid": [[1, 4, 6], [1, 4, 6]]}, "2 grid rows for 1 image"),
        ({"ids": ids_with(5)}, "5 image tokens"),
        ({"ids": ids_with(0)}, "0 image tokens"),
        ({"noimg_ids": None}, "no image-withheld input"),
        ({"noimg_ids": ids_with(6)}, "image-withheld input has image tokens"),
    ],
)
def test_d209_image_input_failures_are_bugs(kw: dict[str, Any], match: str) -> None:
    G = gen()
    args = {
        "ids": ids_with(6),
        "n_images": 1,
        "has_pixels": True,
        "grid": [[1, 4, 6]],
        "image_pad_id": PAD,
        "merge_size": 2,
        "noimg_ids": [1, 2, 3, 4],
        "case_id": 7,
    } | kw
    ids = args.pop("ids")
    with pytest.raises(G.InputCheckError, match=match):
        G.check_input_ids(ids, **args)


def test_d209_an_image_withheld_input_that_still_has_image_tokens_fails() -> None:
    G = gen()
    same = ids_with(6)
    with pytest.raises(G.InputCheckError, match="image-withheld input has image tokens"):
        G.check_input_ids(
            same,
            n_images=1,
            has_pixels=True,
            grid=[[1, 4, 6]],
            image_pad_id=PAD,
            merge_size=2,
            noimg_ids=list(same),
            case_id=1,
        )


@pytest.mark.parametrize(
    ("ids", "pixels", "grid"),
    [(ids_with(1), False, None), ([1, 2], True, None), ([1, 2], False, [[1, 2, 2]])],
)
def test_d209_no_image_input_with_image_content_fails(ids, pixels, grid) -> None:
    G = gen()
    with pytest.raises(G.InputCheckError, match="no-image input carries image content"):
        G.check_input_ids(
            ids,
            n_images=0,
            has_pixels=pixels,
            grid=grid,
            image_pad_id=PAD,
            merge_size=2,
            noimg_ids=None,
            case_id=1,
        )
    assert (
        G.check_input_ids(
            [1, 2],
            n_images=0,
            has_pixels=False,
            grid=None,
            image_pad_id=PAD,
            merge_size=2,
            noimg_ids=None,
            case_id=1,
        )
        == 0
    )


# ----- D-185: the medoid input -----

MEDOID = {"medoid_uid": 3347, "grid": [1, 46, 58], "readout_excluded_group_ids": [3347]}


def test_medoid_input_needs_the_medoid_id_and_medoid_json_grid() -> None:
    G = gen()
    row = {"case_id": 5, "input_condition": "medoid", "medoid_id": 3347}
    G.check_medoid_input(row, [[1, 46, 58]], MEDOID)
    with pytest.raises(G.MedoidMismatch, match="image_grid_thw"):
        G.check_medoid_input(row, [[1, 46, 60]], MEDOID)
    with pytest.raises(G.MedoidMismatch, match="image_grid_thw"):
        G.check_medoid_input(row, None, MEDOID)
    with pytest.raises(G.MedoidMismatch, match="medoid_id"):
        G.check_medoid_input({**row, "medoid_id": 12}, [[1, 46, 58]], MEDOID)
    with pytest.raises(G.MedoidMismatch, match="condition"):
        G.check_medoid_input({**row, "input_condition": "real"}, [[1, 46, 58]], MEDOID)


def test_medoid_generation_rows_carry_the_medoid() -> None:
    G = gen()
    cases = [SimpleNamespace(uid=u, frontal_bytes_sha256=f"own{u}") for u in (1, 2)]
    med = SimpleNamespace(uid=3347, frontal_bytes_sha256="m" * 64)
    outs = [{"ids": [5], "output": "x", "hit_cap": False, "seconds": 0.1}] * 2
    kw = {
        "run_id": "r",
        "parent_run": "t",
        "checkpoint": "checkpoint-1",
        "arm": "A1",
        "seed": 9000,
        "split": "V",
        "cases": cases,
        "outs": outs,
        "dec": {"repetition_penalty": 1.0},
    }
    rows = G.generation_rows(condition="medoid", medoid=med, **kw)
    assert [r["medoid_id"] for r in rows] == ["3347", "3347"]
    assert {r["frontal_image_id"] for r in rows} == {"m" * 64}
    real = G.generation_rows(condition="real", **kw)
    assert [r["frontal_image_id"] for r in real] == ["own1", "own2"]
    assert all(r["medoid_id"] is None for r in real)
    from vlsft import schema

    for r in rows + real:
        schema.validate_generation_row(r)
    with pytest.raises(G.MedoidMismatch):
        G.generation_rows(condition="medoid", **kw)
    with pytest.raises(G.MedoidMismatch):
        G.generation_rows(condition="real", medoid=med, **kw)


# ----- D-086: the 1.05 override -----


class Cfg:
    def __init__(self, **kv: Any) -> None:
        self.kv = {
            "generation.batch_size": 1,
            "generation.max_new_tokens": 128,
            "generation.repetition_penalty": 1.0,
        } | kv

    def get(self, k: str) -> Any:
        return self.kv[k]


def test_repetition_penalty_override_is_only_d086s_105() -> None:
    G = gen()
    assert G.decoding(Cfg())["repetition_penalty"] == 1.0
    assert G.decoding(Cfg(), 1.05)["repetition_penalty"] == 1.05
    with pytest.raises(SystemExit, match=r"only 1.05"):
        G.decoding(Cfg(), 1.1)
    assert G.rp_variant(None) == ""
    assert G.rp_variant(1.05) == "-rp105"


def test_repeat_suffix_and_refusals() -> None:
    G = gen()
    assert G.repeat_variant(None) == ""
    assert G.repeat_variant(2) == "-r2"
    for bad in (0, 1):
        with pytest.raises(SystemExit, match="2 or more"):
            G.repeat_variant(bad)
    with pytest.raises(SystemExit, match="2 or more"):
        G.main(["--train-run", "x", "--checkpoint", "checkpoint-1", "--repeat", "1"])


def test_a_105_run_id_fits_the_64_character_limit() -> None:
    G = gen()
    from vlsft import runs

    rid = runs.build_run_id(
        phase="pilot",
        stage="gen",
        arm="A1",
        seed=9000,
        variant="noimg-c1200" + G.rp_variant(1.05) + G.repeat_variant(2),
        cfg6="abcdef",
    )
    assert len(rid) <= 64 and "noimg-c1200-rp105-r2" in rid


# ----- P8 wiring -----


def test_p8_adds_medoid_and_105_passes_after_the_primary_ones() -> None:
    from vlsft import p8

    models = [
        {
            "arm": "A1",
            "conditions": ("real", "no_image"),
            "seed": 9000,
            "train_run": "a9",
            "checkpoint": "checkpoint-120",
        },
        {
            "arm": "Bt",
            "conditions": ("no_image",),
            "seed": 9000,
            "train_run": "b9",
            "checkpoint": "checkpoint-240",
        },
    ]
    cmds = p8.gen_cmds(models, Path("/srv"), medoid=True, rp_compare=p8.RP_COMPARE)
    assert [w for _, _, w in cmds] == [
        "gen A1 s9000 real",
        "gen A1 s9000 no_image",
        "gen A1 s9000 medoid",
        "gen A1 s9000 real rp1.05",
        "gen A1 s9000 no_image rp1.05",
        "gen Bt s9000 no_image",
        "gen Bt s9000 no_image rp1.05",
    ]
    assert cmds[3][1][-2:] == ["--repetition-penalty", "1.05"]
    primary = {"gen A1 s9000 real", "gen A1 s9000 no_image", "gen Bt s9000 no_image"}
    assert p8.gen_cmds(models, Path("/srv")) == [c for c in cmds if c[2] in primary]


def test_only_real_and_no_image_at_10_are_primary() -> None:
    from vlsft import p8

    head = {"condition": "real", "repetition_penalty": 1.0}
    assert p8.is_primary(head, 1.0)
    assert not p8.is_primary({**head, "repetition_penalty": 1.05}, 1.0)
    assert not p8.is_primary({**head, "condition": "medoid"}, 1.0)
    assert p8.is_primary({**head, "condition": "no_image"}, 1.0)


def test_gen_head_reads_the_pass_identity(tmp_path: Path) -> None:
    from vlsft import p8

    d = tmp_path / "runs" / "g1"
    d.mkdir(parents=True)
    row = {
        "arm": "A1",
        "seed": 9000,
        "parent_run": "t",
        "input_condition": "real",
        "decoding": {"repetition_penalty": 1.05},
    }
    (d / "generations.jsonl").write_text(json.dumps(row) + "\n", "utf-8")
    h = p8.gen_head(tmp_path, "g1")
    assert h == {
        "gen": "g1",
        "arm": "A1",
        "seed": 9000,
        "parent_run": "t",
        "checkpoint": None,
        "split": None,
        "n": 1,
        "condition": "real",
        "repetition_penalty": 1.05,
    }


# ----- D-185 item 6: the triad's case set -----


def test_triad_drops_the_medoid_group_from_all_three_conditions() -> None:
    from vlsft import p8extras as X

    group_of = {"1": 10, "2": 10, "3": 3347, "4": 3347, "5": 50}
    sets = {c: ["1", "2", "3", "4", "5"] for c in X.TRIAD}
    assert X.triad_case_set(sets, [3347], group_of) == ["1", "2", "5"]


def test_triad_needs_one_case_set_and_a_real_drop() -> None:
    from vlsft import p8extras as X

    group_of = {"1": 10, "2": 3347, "3": 30}
    full = ["1", "2", "3"]
    with pytest.raises(X.P8ExtrasError, match="case sets differ"):
        X.triad_case_set({"real": full, "no_image": full, "medoid": ["1", "2"]}, [3347], group_of)
    with pytest.raises(X.P8ExtrasError, match="no triad case is in"):
        X.triad_case_set(dict.fromkeys(X.TRIAD, full), [999], group_of)
    with pytest.raises(X.P8ExtrasError, match="no readout_excluded"):
        X.triad_case_set(dict.fromkeys(X.TRIAD, full), [], group_of)
    with pytest.raises(X.P8ExtrasError, match="triad conditions"):
        X.triad_case_set({"real": full, "no_image": full}, [3347], group_of)
    with pytest.raises(X.P8ExtrasError, match="without a D-037 group"):
        X.triad_case_set({c: [*full, "9"] for c in X.TRIAD}, [3347], group_of)


def _cells(n: int, shift: dict[tuple, float]) -> dict[tuple, dict[str, dict[str, Any]]]:
    """Synthetic score cells: case i scores i/n (+ a per-cell shift) on every primary."""
    out = {}
    for key, s in shift.items():
        out[key] = {
            str(i): dict.fromkeys(("rougeL_f1", "radgraph_partial", "green_sig_count"), i / n + s)
            for i in range(1, n + 1)
        }
    return out


def test_triad_readout_uses_the_cut_set_and_known_differences() -> None:
    pytest.importorskip("scipy")
    from vlsft import p8extras as X
    from vlsft import seeds

    n = 40
    cells = _cells(
        n,
        {
            ("A1", 9000, "real", 1.0): 0.3,
            ("A1", 9000, "no_image", 1.0): 0.1,
            ("A1", 9000, "medoid", 1.0): 0.2,
        },
    )
    group_of = {str(i): i // 2 for i in range(1, n + 1)}  # pairs share a D-037 group
    med = {"medoid_uid": 3, "readout_excluded_group_ids": [1]}  # cases 2, 3
    rng = np.random.default_rng(seeds.seed_sequence(7003, "bootstrap", "p8_extras"))
    res = X.triad_readout(cells, med, group_of, rng, 1.0)
    r = res["seeds"]["9000"]
    assert r["n_cases"] == n - 2 and r["n_dropped"] == 2
    d = r["differences"]["real - medoid"]["rougeL_f1"]
    assert d["point"] == pytest.approx(0.1) and d["low"] == pytest.approx(0.1)
    assert r["differences"]["real - no_image"]["green_sig_count"]["point"] == pytest.approx(0.2)


def test_rp_readout_counts_changes_and_the_delta_change() -> None:
    pytest.importorskip("scipy")
    from vlsft import p8extras as X

    n = 30
    keys = [
        ("A1", 9000, "real", 1.0),
        ("A1", 9000, "no_image", 1.0),
        ("A1", 9000, "real", 1.05),
        ("A1", 9000, "no_image", 1.05),
    ]
    cells = _cells(n, dict(zip(keys, (0.3, 0.1, 0.35, 0.1), strict=True)))
    outputs = {k: {str(i): "same" for i in range(1, n + 1)} for k in keys}
    outputs[keys[2]] = {**outputs[keys[2]], "1": "changed", "2": "changed"}
    group_of = {str(i): i for i in range(1, n + 1)}
    res = X.rp_readout(cells, outputs, group_of, np.random.default_rng(0), 1.0, 1.05, copy_of=None)
    assert res["passes"]["A1 s9000 real"]["changed"] == 2
    assert res["passes"]["A1 s9000 no_image"]["changed"] == 0
    iv = res["delta_change"]["type (i) A1 s9000: real - no_image"]["rougeL_f1"]
    assert iv["point"] == pytest.approx(0.05)
    assert "Δ moves" in res["reading"] and "1.0 stays primary" in res["reading"]
    with pytest.raises(X.P8ExtrasError, match=r"no 1.0 pass"):
        X.rp_readout(
            cells,
            {k: v for k, v in outputs.items() if k != keys[0]},
            group_of,
            np.random.default_rng(0),
            1.0,
            1.05,
            copy_of=None,
        )


def test_p8_extras_has_its_own_seed_stream() -> None:
    from vlsft import seeds

    assert seeds.USE_INDEX["bootstrap"]["p8_extras"] == 8
    assert len(set(seeds.USE_INDEX["bootstrap"].values())) == len(seeds.USE_INDEX["bootstrap"])


# ----- CI (torch + pinned test assets) -----


@pytest.mark.train_env
def test_medoid_rows_carry_the_medoid_image_and_id(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from fixtures import synth
    from vlsft import model as M
    from vlsft.data import cohort, source

    rows = [synth.row(u, f"Finding {u}.", f"Impression {u}.") for u in (1, 2, 3)]
    sums = synth.write_shards(rows, tmp_path / "shards")
    cases = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases
    med = cases[-1]
    got = M.make_rows(cases[:2], "A1", "medoid", medoid=med)
    assert [r["medoid_id"] for r in got] == [med.uid, med.uid]
    assert all(len(r["images"]) == 1 for r in got)
    with pytest.raises(M.ModelCheckError):
        M.make_rows(cases[:2], "A1", "medoid")
    with pytest.raises(M.ModelCheckError):
        M.make_rows(cases[:2], "A1", "real", medoid=med)
    assert M.make_rows(cases[:2], "A1") == M.make_rows(cases[:2], "A1", "real")


@pytest.mark.train_env
def test_d209_runs_inside_generate_and_stops_a_bad_input(tmp_path: Path, hf_assets) -> None:
    """The check is always on: an image input whose pixels are dropped never reaches the model."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    import conftest
    from fixtures import synth
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft.data import cohort, source
    from vlsft.train import load_cfg

    rows = [synth.row(u, f"Finding {u}.", f"Impression {u}.") for u in (1, 2)]
    sums = synth.write_shards(rows, tmp_path / "shards")
    cases = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases
    cfg = load_cfg("A1")
    model_dir = hf_assets(conftest.TINY)
    proc = M.load_processor(model_dir, cfg)
    model = M.load_model(model_dir, torch.float32, "cpu").eval()
    dec = {**G.decoding(cfg), "max_new_tokens": 2}
    out = G.generate(model, proc, M.make_rows(cases, "A1"), "cpu", dec)
    assert all(o["image_tokens"] > 0 for o in out)
    out = G.generate(model, proc, M.make_rows(cases, "A1", "no_image"), "cpu", dec)
    assert all(o["image_tokens"] == 0 for o in out)

    real_encode = G.encode

    def no_pixels(p: Any, row: Any) -> Any:
        enc = real_encode(p, row)
        enc.pop("pixel_values", None)
        return enc

    G.encode = no_pixels
    try:
        with pytest.raises(G.InputCheckError, match="without pixel values"):
            G.generate(model, proc, M.make_rows(cases, "A1"), "cpu", dec)
    finally:
        G.encode = real_encode


@pytest.mark.train_env
def test_a_medoid_pass_checks_the_grid_and_records_the_pin(
    tmp_path: Path, hf_assets, monkeypatch
) -> None:
    """gen_job end to end on the tiny model: medoid rows + manifest pin; a grid that differs
    from medoid.json's stops the job inside its try (STATUS failed: MedoidMismatch)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    import conftest
    from fixtures import synth
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft import runs, schema
    from vlsft.config import override
    from vlsft.data import cohort, source
    from vlsft.train import load_cfg

    rows = [synth.row(u, f"Finding {u}.", f"Impression {u}.") for u in (1, 2, 3)]
    sums = synth.write_shards(rows, tmp_path / "shards")
    cases = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases
    cfg = load_cfg("A1")
    override(cfg, "generation.max_new_tokens", 2, "tiny CPU test")
    model_dir = hf_assets(conftest.TINY)
    proc = M.load_processor(model_dir, cfg)
    model = M.load_model(model_dir, torch.float32, "cpu").eval()
    med = cases[-1]
    grid = G.encode(proc, M.make_rows([med], "A1")[0])["image_grid_thw"][0].tolist()
    rec = {"medoid_uid": med.uid, "grid": grid, "frontal_bytes_sha256": med.frontal_bytes_sha256}
    (tmp_path / "runs").mkdir()
    stamps = iter(f"20261130-1200{i:02d}" for i in range(10))
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: next(stamps))
    kw = {
        "arm": "A1",
        "seed": 9000,
        "phase": "pilot",
        "model": model,
        "proc": proc,
        "cases": cases[:2],
        "slice_": "V",
        "condition": "medoid",
        "variant": "medoid-c0",
        "inputs": {"synthetic": "0" * 64},
        "parent_run": None,
        "checkpoint": None,
        "device": "cpu",
    }
    folder, _out = G.gen_job(cfg, tmp_path, medoid=(med, rec), **kw)
    assert (folder / "STATUS").read_text("utf-8").strip() == runs.DONE
    got = list(schema.read_generations(folder / "generations.jsonl"))
    assert {g["medoid_id"] for g in got} == {str(med.uid)}
    assert {g["input_condition"] for g in got} == {"medoid"}
    assert "medoid/SHA256SUMS" in (folder / "inputs.sha256").read_text("utf-8")
    summ = json.loads((folder / "gen_summary.json").read_text("utf-8"))
    assert summ["input_check_d209"] == "passed on 2 inputs" and summ["repetition_penalty"] == 1.0
    eff = json.loads((folder / "effective_generation_config.json").read_text("utf-8"))
    assert eff["repetition_penalty"] == 1.0 and eff["do_sample"] is False

    bad = {**rec, "grid": [grid[0], grid[1], grid[2] + 2]}
    with pytest.raises(G.MedoidMismatch, match="image_grid_thw"):
        G.gen_job(cfg, tmp_path, medoid=(med, bad), **kw)
    (failed,) = [f for f in (tmp_path / "runs").iterdir() if f != folder]
    assert (failed / "STATUS").read_text("utf-8").startswith("failed: MedoidMismatch")

    rp_folder, _ = G.gen_job(
        cfg, tmp_path, **{**kw, "condition": "real", "variant": "img-c0-rp105"},
        repetition_penalty=1.05,
    )  # fmt: skip
    got = list(schema.read_generations(rp_folder / "generations.jsonl"))
    assert {g["decoding"]["repetition_penalty"] for g in got} == {1.05}
    eff = json.loads((rp_folder / "effective_generation_config.json").read_text("utf-8"))
    assert eff["repetition_penalty"] == 1.05


# ----- D-087: the step-0 LoRA hash -----


def test_distinct_lora_inits_are_required() -> None:
    pytest.importorskip("PIL")
    from vlsft import model as M

    M.check_distinct_lora_inits({8000: "a", 9000: "b"})
    with pytest.raises(M.ModelCheckError, match="seeds 8000 and 9000"):
        M.check_distinct_lora_inits({8000: "a", 9000: "a"})


@pytest.mark.train_env
def test_the_training_seed_sets_the_step0_lora_init(tmp_path: Path, hf_assets, monkeypatch):
    """D-087 through ``train_job`` itself: the LoRA tensors are hashed at the moment train_job
    runs its startup asserts (after the trainer wraps the model, before any step). Seeds 8000
    and 9000 differ; 8000 twice gives the same init."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    import conftest
    from fixtures import synth
    from vlsft import model as M
    from vlsft.config import override
    from vlsft.data import cohort, source
    from vlsft.train import load_cfg, train_job

    rows = [synth.row(u, f"Finding {u}.", f"Impression {u}.") for u in range(1, 7)]
    sums = synth.write_shards(rows, tmp_path / "shards")
    cases = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases
    seen: list[str] = []
    real = M.startup_asserts

    def spy(peft_model: Any, cfg: Any, expected: int) -> Any:
        seen.append(M.lora_init_sha256(peft_model)["sha256"])
        return real(peft_model, cfg, expected)

    monkeypatch.setattr(M, "startup_asserts", spy)
    (tmp_path / "runs").mkdir()
    for i, seed in enumerate((8000, 9000, 8000)):
        cfg = load_cfg("Bt")
        for k, v in (("train.per_device_batch", 2), ("train.num_workers", 0)):
            override(cfg, k, v, "tiny CPU test")
        override(cfg, "optim.name", "adamw_torch", "tiny CPU test")
        train_job(
            cfg,
            tmp_path,
            "Bt",
            seed,
            phase="pilot",
            stage="train",
            variant=f"init{i}",
            model_dir=hf_assets(conftest.TINY),
            train_cases=cases[:4],
            eval_cases=cases[4:6],
            inputs={"synthetic": "0" * 64},
            plan={"steps_per_epoch": 2, "save_steps": 2, "max_steps": 2},
            report_to=[],
            device="cpu",
            dtype=torch.float32,
        )
    assert len(seen) == 3
    assert seen[0] != seen[1]  # 8000 vs 9000
    assert seen[0] == seen[2]  # 8000 twice
    M.check_distinct_lora_inits({8000: seen[0], 9000: seen[1]})


# ----- review fixes (2026-12-01): extras as their own job, Bt's 1.0 pass scored, watchdog -----

REC = {
    "models": [
        {
            "arm": "A1",
            "conditions": ["real", "no_image"],
            "seed": s,
            "train_run": f"a{s}",
            "checkpoint": "checkpoint-120",
        }
        for s in (9000, 8000)
    ],
    "bt_models": [
        {
            "arm": "Bt",
            "conditions": ["no_image"],
            "seed": 9000,
            "train_run": "b9",
            "checkpoint": "checkpoint-240",
        }
    ],
    "gens": ["g1", "g2", "g3", "g4"],
    "bt_gens": ["gb"],
}


def test_the_extras_job_generates_only_the_extra_passes() -> None:
    from vlsft import p8extras as X

    whats = [w for _, _, w in X.extra_cmds(REC, Path("/srv"), medoid=True)]
    assert whats == [
        "gen A1 s9000 medoid",
        "gen A1 s9000 real rp1.05",
        "gen A1 s9000 no_image rp1.05",
        "gen A1 s8000 medoid",
        "gen A1 s8000 real rp1.05",
        "gen A1 s8000 no_image rp1.05",
        "gen Bt s9000 no_image rp1.05",
    ]
    no_medoid = [w for _, _, w in X.extra_cmds(REC, Path("/srv"), medoid=False)]
    assert not any("medoid" in w for w in no_medoid) and len(no_medoid) == 5


def test_bt_10_is_scored_apart_from_the_extras() -> None:
    from vlsft import p8extras as X

    heads = [
        {"gen": "m9", "arm": "A1", "seed": 9000, "condition": "medoid"},
        {"gen": "r9", "arm": "A1", "seed": 9000, "condition": "real"},
        {"gen": "b9", "arm": "Bt", "seed": 9000, "condition": "no_image"},
    ]
    assert X.score_groups(heads, ["gb"]) == [
        ("score extras", ["m9", "r9", "b9"]),
        ("score Bt 1.0", ["gb"]),
    ]
    assert X.score_groups(heads, []) == [("score extras", ["m9", "r9", "b9"])]
    with pytest.raises(X.P8ExtrasError, match="repeats"):
        X.score_groups([*heads, {**heads[0], "gen": "m9b"}], [])


def test_a_missing_contrast_is_reported_not_skipped() -> None:
    pytest.importorskip("scipy")
    from vlsft import p8extras as X

    n = 12
    keys = [
        ("A1", 9000, "real", 1.0),
        ("A1", 9000, "no_image", 1.0),
        ("A1", 9000, "real", 1.05),
        ("A1", 9000, "no_image", 1.05),
        ("Bt", 9000, "no_image", 1.05),
    ]
    cells = _cells(n, dict.fromkeys(keys, 0.2))
    outputs = {k: {str(i): "x" for i in range(1, n + 1)} for k in keys}
    outputs[("Bt", 9000, "no_image", 1.0)] = {str(i): "x" for i in range(1, n + 1)}
    res = X.rp_readout(
        cells,
        outputs,
        {str(i): i for i in range(1, n + 1)},
        np.random.default_rng(0),
        1.0,
        1.05,
        copy_of=None,
    )
    assert "type (ii) s9000: A1 real - Bt" in res["not_computed"]
    assert "NOT COMPUTED" in X.report({"triad": {"medoid_uid": 1, "seeds": {}}, "rp": res})


def test_p8_report_points_to_the_extras_job() -> None:
    from vlsft import p8

    gates = {"empty_pass": True, "s4_fires": False, "cap_inspect": False, "gated_arms": ["A1"]}
    assert "vlsft.p8extras" in p8.report({"p7": "x", "gates_result": gates})


def test_stage_jobs_run_watched_and_return_their_exit_code() -> None:
    import sys

    from vlsft import p8

    rc = p8.run_cmd([sys.executable, "-c", "print('hello')"], "D-113 gates", env=None)
    assert rc == 0


# ----- re-check fixes (2026-12-01): jobs in the driver's group, resume, P8 refuses extras -----


def test_run_gens_records_each_finished_pass(monkeypatch) -> None:
    from vlsft import p8

    seen: list[str] = []
    monkeypatch.setattr(p8, "run_step", lambda _c, w, **_kw: Path(f"/runs/{w.replace(' ', '_')}"))
    cmds = [(9000, ["x"], "gen a"), (9000, ["y"], "gen b")]
    assert p8.run_gens(cmds, ["0"], done=seen) == ["gen_a", "gen_b"]
    assert seen == ["gen_a", "gen_b"]


def test_a_failed_job_is_reported_and_a_heartbeat_stops() -> None:
    import sys

    from vlsft import p8

    assert p8.run_cmd([sys.executable, "-c", "raise SystemExit(3)"], "x", env=None) == 3
    with p8.heartbeat("reads") as hb:
        assert hb.thread.is_alive()
    assert not hb.thread.is_alive()


def test_p8_refuses_a_non_primary_pass(tmp_path: Path, monkeypatch) -> None:
    """P8 never hands a medoid or 1.05 pass to the gates or the D-023 scoring job (review M1)."""
    import argparse

    from vlsft import manifest, p8, runs

    (tmp_path / "analysis").mkdir()
    rows = {
        "g1": ("real", 1.0),
        "g2": ("no_image", 1.0),
        "g3": ("medoid", 1.0),
    }
    for g, (cond, rp) in rows.items():
        d = tmp_path / "runs" / g
        d.mkdir(parents=True)
        row = {
            "arm": "A1",
            "seed": 9000,
            "parent_run": "a9",
            "input_condition": cond,
            "decoding": {"repetition_penalty": rp},
        }
        (d / "generations.jsonl").write_text(json.dumps(row) + "\n", "utf-8")
    monkeypatch.setattr(runs, "pin_code", lambda *_a: "x")
    monkeypatch.setattr(manifest, "write_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(manifest, "finalize_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(
        p8,
        "pick_models",
        lambda *_a, **_k: [
            {
                "arm": "A1",
                "conditions": ["real", "no_image"],
                "seed": 9000,
                "train_run": "a9",
                "checkpoint": "checkpoint-1",
                "best_epoch": 1.0,
            }
        ],
    )
    monkeypatch.setattr(p8, "run_gens", lambda _cmds, _gpus, **_k: ["g1", "g3"])
    cfg = Cfg()
    ns = argparse.Namespace(p7="p7x", bt_p7=None, exclude=[], gpus=["0"], no_push=True)
    assert p8.p8_job(cfg, tmp_path, ns) == 1
    (folder,) = (tmp_path / "analysis").iterdir()
    assert "non-primary" in (folder / "p8_report.md").read_text("utf-8")
    assert (folder / "STATUS").read_text("utf-8").startswith("failed")


# ----- second re-check fixes (2026-12-01): stops leave no running folder; partial resume -----


def test_a_stopped_p8_is_marked_failed_with_its_reason(tmp_path: Path, monkeypatch) -> None:
    """R1: Ctrl-C / SIGHUP / SIGTERM (KeyboardInterrupt) never leave P8's folder at running."""
    import argparse

    from vlsft import manifest, p8, runs

    (tmp_path / "analysis").mkdir()
    monkeypatch.setattr(runs, "pin_code", lambda *_a: "x")
    monkeypatch.setattr(manifest, "write_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(manifest, "finalize_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(p8, "pick_models", lambda *_a, **_k: [])

    def interrupted(*_a: Any, **_k: Any) -> list[str]:
        raise KeyboardInterrupt("signal 1")

    monkeypatch.setattr(p8, "run_gens", interrupted)
    ns = argparse.Namespace(p7="p7x", bt_p7=None, exclude=[], gpus=["0"], no_push=True)
    with pytest.raises(KeyboardInterrupt):
        p8.p8_job(Cfg(), tmp_path, ns)
    (folder,) = (tmp_path / "analysis").iterdir()
    status = (folder / "STATUS").read_text("utf-8")
    assert status.startswith("failed: stopped: KeyboardInterrupt")
    assert "stopped: KeyboardInterrupt" in (folder / "p8_report.md").read_text("utf-8")
    assert p8.failed_status(None) == "failed: interrupted"
    assert p8.failed_status("a\nb") == "failed: a b"


def test_stop_all_stops_a_live_job_and_no_new_one_starts() -> None:
    """R2a: a stop only the driver got still reaches every lane's job."""
    import sys
    import threading

    from vlsft import p8

    rc: list[int] = []
    t = threading.Thread(
        target=lambda: rc.append(
            p8.run_cmd([sys.executable, "-c", "import time; time.sleep(120)"], "long", env=None)
        )
    )
    t.start()
    try:
        for _ in range(100):
            if p8._LIVE:
                break
            threading.Event().wait(0.05)
        p8.stop_all(wait_s=20, grace_s=0.1)
        t.join(timeout=30)
        assert not t.is_alive() and rc and rc[0] != 0
        with pytest.raises(p8.P8Error, match="not started"):
            p8.run_cmd([sys.executable, "-c", "pass"], "next", env=None)
    finally:
        p8.STOP.clear()


def test_a_stopped_scoring_job_folder_is_marked_failed(tmp_path: Path) -> None:
    """R2b: the scorer announces its folder; the driver marks it failed if it stays running."""
    from vlsft import p8, runs

    folder = tmp_path / "score-x"
    folder.mkdir()
    runs.set_status(folder, runs.RUNNING)
    ann = tmp_path / "announce.txt"
    ann.write_text(str(folder) + "\n", "utf-8")
    assert p8.mark_announced(ann, "score stopped") == "score-x"
    assert runs.read_status(folder).startswith("failed: score stopped")
    assert p8.mark_announced(ann, "again") is None  # already failed: left alone
    assert p8.mark_announced(tmp_path / "none.txt", "x") is None


def _head(gen: str, arm: str, seed: int, cond: str, rp: float, parent: str) -> dict[str, Any]:
    return {
        "gen": gen,
        "arm": arm,
        "seed": seed,
        "condition": cond,
        "repetition_penalty": rp,
        "parent_run": parent,
    }


def test_resume_runs_only_the_missing_passes_and_scoring_groups() -> None:
    """R3: partial --gens / --scores reuse what finished; foreign passes are refused (m-b)."""
    from vlsft import p8extras as X

    cmds = X.extra_cmds(REC, Path("/srv"), medoid=True)
    reused = [
        _head("m9", "A1", 9000, "medoid", 1.0, "a9000"),
        _head("r9", "A1", 9000, "real", 1.05, "a9000"),
    ]
    runs_ = ["a9000", "a8000", "b9"]
    todo = X.plan_gens(cmds, reused, runs_, 1.0)
    assert [w for _, _, w in todo] == [
        "gen A1 s9000 no_image rp1.05",
        "gen A1 s8000 medoid",
        "gen A1 s8000 real rp1.05",
        "gen A1 s8000 no_image rp1.05",
        "gen Bt s9000 no_image rp1.05",
    ]
    with pytest.raises(X.P8ExtrasError, match="not this P8"):
        X.plan_gens(cmds, [_head("m9", "A1", 9000, "medoid", 1.0, "other")], runs_, 1.0)
    with pytest.raises(X.P8ExtrasError, match="not one of"):
        X.plan_gens(cmds, [_head("p", "A1", 9000, "real", 1.0, "a9000")], runs_, 1.0)
    with pytest.raises(X.P8ExtrasError, match="two passes"):
        X.plan_gens(cmds, [reused[0], {**reused[0], "gen": "m9b"}], runs_, 1.0)

    groups = [("score extras", ["m9", "r9"]), ("score Bt 1.0", ["gb"])]
    done, todo_s = X.plan_scores(groups, {"s1": {"m9", "r9"}})
    assert done == ["s1"] and todo_s == [("score Bt 1.0", ["gb"])]
    assert X.plan_scores(groups, {}) == ([], groups)
    with pytest.raises(X.P8ExtrasError, match="match no scoring group"):
        X.plan_scores(groups, {"s9": {"m9"}})


def test_no_bt_pass_is_said_not_skipped() -> None:
    """m-c: P8 without --bt-p7 -> the type (ii) change is listed NOT COMPUTED."""
    pytest.importorskip("scipy")
    from vlsft import p8extras as X

    n = 10
    keys = [
        ("A1", 9000, "real", 1.0),
        ("A1", 9000, "no_image", 1.0),
        ("A1", 9000, "real", 1.05),
        ("A1", 9000, "no_image", 1.05),
    ]
    cells = _cells(n, dict.fromkeys(keys, 0.2))
    outputs = {k: {str(i): "x" for i in range(1, n + 1)} for k in keys}
    res = X.rp_readout(
        cells,
        outputs,
        {str(i): i for i in range(1, n + 1)},
        np.random.default_rng(0),
        1.0,
        1.05,
        copy_of=None,
    )
    assert "no Bt pass" in res["not_computed"]["type (ii): A1 real - Bt"]


# ----- third re-check fixes (2026-11-30, gem/p8-guards): M1 + m-1..m-5 -----


def test_stop_all_waits_grace_before_terminate_so_child_writes_status(tmp_path: Path) -> None:
    """M1: a child that is already unwinding and writing STATUS finishes during grace_s
    without receiving a second SIGTERM that could truncate STATUS."""
    import sys
    import threading

    from vlsft import p8

    status_file = tmp_path / "STATUS"
    status_file.write_text("running\n", encoding="utf-8")
    script = (
        "import pathlib, signal, sys, time; "
        "p = pathlib.Path(sys.argv[1]); "
        "got = []; "
        "signal.signal(signal.SIGTERM, lambda s, f: got.append(s)); "
        "time.sleep(0.35); "
        "p.write_text('failed: stopped cleanly' if not got else 'failed: hit by sigterm', "
        "encoding='utf-8')"
    )
    rc: list[int] = []
    t = threading.Thread(
        target=lambda: rc.append(
            p8.run_cmd([sys.executable, "-c", script, str(status_file)], "grace", env=None)
        )
    )
    t.start()
    try:
        for _ in range(100):
            if p8._LIVE:
                break
            threading.Event().wait(0.02)
        p8.stop_all(wait_s=5.0, grace_s=5.0)
        t.join(timeout=10)
        assert not t.is_alive() and rc == [0]
        assert status_file.read_text("utf-8") == "failed: stopped cleanly"
    finally:
        p8.STOP.clear()


def test_run_gens_two_lanes_error_does_not_kill_sibling_and_interrupt_calls_stop_all(
    monkeypatch,
) -> None:
    """m-1 & M1: normal lane P8Error lets sibling lane finish cleanly in either order;
    KeyboardInterrupt calls stop_all."""
    import threading

    from vlsft import p8

    # Part 1: normal exception in lane 1 (or lane 2) never calls stop_all; sibling finishes.
    for fail_seed in (9000, 8000):
        stopped: list[bool] = []
        done: list[str] = []
        started = threading.Barrier(2)

        def fake_step(
            cmd: list[str],
            what: str,
            *,
            env: Any,
            log_dir: Any,
            _started: threading.Barrier = started,
            _fail_seed: int = fail_seed,
        ) -> Path:
            del cmd, env, log_dir
            _started.wait(timeout=5)
            if f"s{_fail_seed}" in what:
                raise p8.P8Error(f"boom {what}")
            threading.Event().wait(0.15)
            return Path(f"ok-{what}")

        monkeypatch.setattr(p8, "run_step", fake_step)
        monkeypatch.setattr(p8, "stop_all", lambda *_a, _s=stopped, **_k: _s.append(True))
        cmds = [(9000, ["x"], "gen A1 s9000 real"), (8000, ["x"], "gen A1 s8000 real")]
        with pytest.raises(p8.P8Error, match="boom"):
            p8.run_gens(cmds, ["0", "1"], done=done)
        assert stopped == []
        other = 8000 if fail_seed == 9000 else 9000
        assert done == [f"ok-gen A1 s{other} real"]

    # Part 2: KeyboardInterrupt triggers stop_all.
    stopped2: list[bool] = []

    def fake_interrupt(cmd: list[str], what: str, *, env: Any, log_dir: Any) -> Path:
        del cmd, env, log_dir
        if "s9000" in what:
            raise KeyboardInterrupt("ctrl-c")
        threading.Event().wait(0.05)
        return Path("ok")

    monkeypatch.setattr(p8, "run_step", fake_interrupt)
    monkeypatch.setattr(p8, "stop_all", lambda *_a, **_k: stopped2.append(True))
    cmds2 = [(9000, ["x"], "gen A1 s9000 real"), (8000, ["x"], "gen A1 s8000 real")]
    with pytest.raises(KeyboardInterrupt):
        p8.run_gens(cmds2, ["0", "1"])
    assert stopped2 == [True]


def test_plan_gens_refuses_wrong_checkpoint_split_n_or_repeat() -> None:
    """m-4: reused passes must match checkpoint, split V, full row count, and not be -rN."""
    from vlsft import p8extras as X

    cmds = X.extra_cmds(REC, Path("/srv"), medoid=True)
    runs_ = ["a9000", "a8000", "b9"]
    ckpts = {"a9000": "checkpoint-240", "a8000": "checkpoint-240", "b9": "checkpoint-240"}
    base_id = "pilot-gen-A1-s9000-med-c240-20261130-120000-abcdef"
    base = {
        **_head(base_id, "A1", 9000, "medoid", 1.0, "a9000"),
        "checkpoint": "checkpoint-240",
        "split": "V",
        "n": 320,
    }
    assert len(X.plan_gens(cmds, [base], runs_, 1.0, checkpoints=ckpts, expected_n=320)) == 6
    with pytest.raises(X.P8ExtrasError, match="checkpoint"):
        X.plan_gens(cmds, [{**base, "checkpoint": "checkpoint-600"}], runs_, 1.0, checkpoints=ckpts)
    with pytest.raises(X.P8ExtrasError, match="split"):
        X.plan_gens(cmds, [{**base, "split": "T"}], runs_, 1.0, checkpoints=ckpts)
    with pytest.raises(X.P8ExtrasError, match="n=50"):
        X.plan_gens(cmds, [{**base, "n": 50}], runs_, 1.0, checkpoints=ckpts, expected_n=320)
    with pytest.raises(X.P8ExtrasError, match="repeat"):
        X.plan_gens(
            cmds,
            [{**base, "gen": "pilot-gen-A1-s9000-med-c240-r2-20261130-120000-abcdef"}],
            runs_,
            1.0,
            checkpoints=ckpts,
        )


def test_p8extras_refuses_mismatched_scores_before_running_gens(
    tmp_path: Path, monkeypatch
) -> None:
    """m-3: --scores without matching --gens fails before any GPU generation runs."""
    pytest.importorskip("PIL")
    from vlsft import frozen, manifest, p7, p7monitor, p8, p8extras, runs
    from vlsft import model as M

    (tmp_path / "analysis").mkdir()
    (tmp_path / "runs").mkdir()
    p8_dir = tmp_path / "analysis" / "p8-test"
    p8_dir.mkdir()
    runs.set_status(p8_dir, runs.DONE)
    rec = {**REC, "gens": ["g1"], "bt_gens": ["gb"], "score": "sc0"}
    (p8_dir / "p8_record.json").write_text(json.dumps(rec), encoding="utf-8")
    g1 = tmp_path / "runs" / "g1"
    g1.mkdir()
    runs.set_status(g1, runs.DONE)
    (g1 / "generations.jsonl").write_text(
        json.dumps(
            {
                "case_id": "1",
                "arm": "A1",
                "seed": 9000,
                "parent_run": "a9000",
                "checkpoint": "checkpoint-240",
                "split": "V",
                "input_condition": "real",
                "decoding": {"repetition_penalty": 1.0},
                "output": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sc = tmp_path / "runs" / "sc_old"
    sc.mkdir()
    runs.set_status(sc, runs.DONE)
    (sc / "scores.jsonl").write_text(
        json.dumps({"run_id": "unpassed_gen"}) + "\n", encoding="utf-8"
    )
    med = tmp_path / "med"
    med.mkdir()
    (med / "medoid.json").write_text(json.dumps({"uid": 3347}), encoding="utf-8")

    class _Cfg:
        def get(self, key: str) -> Any:
            return {
                "generation.repetition_penalty": 1.0,
                "scoring.forms": {"primary": "raw"},
                "frozen.medoid": {"name": "medoid", "version": 1, "sha256": "abc"},
                "passes.medoid": True,
            }[key]

    ran_gens: list[bool] = []
    monkeypatch.setattr(p8, "run_gens", lambda *_a, **_k: ran_gens.append(True))
    monkeypatch.setattr(runs, "pin_code", lambda *_a: "x")
    monkeypatch.setattr(manifest, "write_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(manifest, "finalize_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(M, "frozen_split", lambda *_a, **_k: tmp_path / "split.csv")
    monkeypatch.setattr(p7, "groups_of", lambda *_a, **_k: {1: ("V", 1)})
    monkeypatch.setattr(frozen, "load_frozen", lambda *_a, **_k: med)
    monkeypatch.setattr(p7monitor, "read_findings", lambda *_a, **_k: {"1": "normal"})

    with pytest.raises(p8extras.P8ExtrasError, match="not in --gens"):
        p8extras.extras_job(
            _Cfg(),
            tmp_path,
            "p8-test",
            gpus=["0"],
            push=False,
            tokenizer_factory=lambda: lambda s: s.split(),
            reuse_gens=[],
            reuse_scores=["sc_old"],
        )
    assert ran_gens == []


def test_gen_job_masks_signals_during_failed_status_write(tmp_path: Path, monkeypatch) -> None:
    """M1 part b: gen_job ignores SIGINT/SIGTERM while writing failed STATUS."""
    pytest.importorskip("PIL")
    import signal

    from vlsft import generate as G
    from vlsft import manifest, runs

    class _Cfg:
        def cfg6(self) -> str:
            return "abcdef"

        def get(self, key: str) -> Any:
            return {
                "generation.batch_size": 1,
                "generation.repetition_penalty": 1.0,
                "generation.max_new_tokens": 128,
                "generation.autocast_bf16": True,
                "model.max_pixels": 500000,
                "model.min_pixels": 3136,
            }[key]

    seen_sigterm: list[Any] = []
    orig_set = runs.set_status

    def spy_set(folder: Path, status: str) -> None:
        if status.startswith("failed"):
            seen_sigterm.append(signal.getsignal(signal.SIGTERM))
        orig_set(folder, status)

    monkeypatch.setattr(runs, "set_status", spy_set)
    monkeypatch.setattr(runs, "pin_code", lambda *_a: "x")
    monkeypatch.setattr(manifest, "write_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(manifest, "finalize_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(
        G, "decoding", lambda *_a, **_k: {"repetition_penalty": 1.0, "do_sample": False}
    )
    monkeypatch.setattr(
        G, "effective_generation_config", lambda *_a, **_k: {"repetition_penalty": 1.0}
    )

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise KeyboardInterrupt("sig")

    monkeypatch.setattr(G, "generate", _boom)

    (tmp_path / "runs").mkdir()
    with pytest.raises(KeyboardInterrupt):
        G.gen_job(
            _Cfg(),
            tmp_path,
            arm="A1",
            seed=9000,
            phase="pilot",
            model=object(),
            proc=object(),
            cases=[],
            slice_="V",
            condition="real",
            variant="img-c60",
            inputs={},
            parent_run="t1",
            checkpoint="checkpoint-60",
        )
    assert seen_sigterm == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGTERM) is not signal.SIG_IGN
