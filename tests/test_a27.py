"""Offline unit tests for Ablation A27 (frontal + lateral two-view arm; D-252).

Runs cleanly in the light environment (no torch / no GPU). Real TRL 0.25.0 mixed-batch collation
is additionally covered in ``tests/test_rows_trl.py`` (train_env) and on H100 by
``vlsft.a27_smoke`` (``slurm/a27_01_gpu_smoke.sbatch``).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from conftest import REPO, leaf, minimal_arm, minimal_base
from vlsft import (
    a27_eval,
    a27_queue,
    a27_smoke,
    config,
    generate,
    model,
    nll,
    prompts,
    runs,
    schema,
)
from vlsft import seeds as S
from vlsft import train as T
from vlsft.analysis import a27 as A27_STATS
from vlsft.analysis import table as TAB
from vlsft.data import cohort


def _png_bytes(w: int = 32, h: int = 24, val: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (w, h), val).save(buf, format="PNG")
    return buf.getvalue()


def _make_case(
    uid: int,
    *,
    with_lateral: bool,
    decode_failed_lateral: bool = False,
) -> cohort.Case:
    front = _png_bytes(40, 30, (uid * 17) % 250)
    lat = _png_bytes(36, 28, (uid * 31) % 250) if with_lateral else None
    lat_id = f"lat_{uid}" if (with_lateral or decode_failed_lateral) else None
    return cohort.Case(
        uid=uid,
        findings=f"Heart normal. Lungs clear for case {uid}.",
        impression=f"No acute disease {uid}.",
        impression_published=f"No acute disease {uid}.",
        mesh="normal",
        label_normal=True,
        mesh_stratum="normal",
        frontal=front,
        frontal_bytes_sha256=f"front_{uid}",
        frontal_pixel_sha256=f"front_px_{uid}",
        frontal_width=40,
        frontal_height=30,
        lateral_bytes_sha256=lat_id,
        lateral_pixel_sha256=f"lat_px_{uid}" if with_lateral else None,
        lateral=lat,
        lateral_width=36 if with_lateral else None,
        lateral_height=28 if with_lateral else None,
    )


# ----- 1. Cohort lateral payload & verification -----


def test_cohort_builds_and_verifies_optional_lateral() -> None:
    rows = [
        {
            "uid": 1,
            "findings": "Normal heart.",
            "impression": "Clear lungs.",
            "MeSH": "normal",
            "img_frontal": _png_bytes(32, 24, 90),
            "img_lateral": _png_bytes(28, 22, 140),
        },
        {
            "uid": 2,
            "findings": "Normal heart.",
            "impression": "No acute process.",
            "MeSH": "normal",
            "img_frontal": _png_bytes(32, 24, 110),
            "img_lateral": None,
        },
    ]
    res = cohort.build_cohort(rows)
    assert len(res.cases) == 2
    assert res.funnel["with_lateral"] == 1
    assert res.lateral_failures == []

    c1, c2 = res.cases
    assert c1.has_lateral is True
    assert c1.lateral is not None and c1.lateral_bytes_sha256 is not None
    assert c1.lateral_pixel_sha256 is not None
    assert (c1.lateral_width, c1.lateral_height) == (28, 22)
    img_lat = cohort.verify_lateral(c1.lateral, c1.lateral_bytes_sha256, c1.lateral_pixel_sha256)
    assert img_lat.size == (28, 22)

    assert c2.has_lateral is False
    assert c2.lateral is None and c2.lateral_bytes_sha256 is None
    assert c2.lateral_width is None and c2.lateral_height is None

    with pytest.raises(cohort.CohortError, match="lateral"):
        cohort.verify_lateral(
            b"not-a-valid-image", c1.lateral_bytes_sha256, c1.lateral_pixel_sha256
        )


# ----- 2. Config, runs, seeds, and train.load_cfg("A27") -----


def test_data_views_is_ablation_only(write_cfg) -> None:
    base = minimal_base()
    base["data"] = {"views": leaf(cohort.VIEWS_TWO_VIEW)}
    base["run"] = {"stage": leaf("main")}
    b, a = write_cfg(base, minimal_arm("A1"))
    with pytest.raises(config.ConfigError, match=r"data\.views"):
        config.load_config(b, a, stage="main", pilot=False)

    cfg = config.load_config(b, a, stage="ablation", pilot=False)
    assert cfg.get("data.views") == cohort.VIEWS_TWO_VIEW


def test_a27_phase_and_seed_streams() -> None:
    runs.check_phase_matches_stage("a27", "ablation")
    with pytest.raises(runs.RunIdError, match="stage"):
        runs.check_phase_matches_stage("a27", "main")
    fid = runs.build_run_id(
        phase="a27", stage="train", arm="A27", seed=1000, variant="lr2e-4", cfg6="abcdef"
    )
    assert fid.startswith("a27-train-A27-s1000-lr2e-4-")

    cfg = T.load_cfg("A27", stage="ablation", pilot=False)
    s_boot = S.stream(cfg, "bootstrap", "a27_ablation")
    s_perm = S.stream(cfg, "permutation", "a27_ablation")
    assert s_boot.integers(0, 10**9) != S.stream(cfg, "bootstrap", "type_ii").integers(0, 10**9)
    assert s_perm.integers(0, 10**9) != S.stream(
        cfg, "permutation", "sign_flip_confirmatory"
    ).integers(0, 10**9)


def test_load_cfg_a27_uses_two_view_and_refuses_non_ablation(tmp_path: Path) -> None:
    cfg = T.load_cfg("A27", stage="ablation", pilot=False)
    assert cfg.get("arm.label") == "A27"
    assert cfg.get("data.views") == cohort.VIEWS_TWO_VIEW
    assert cfg.get("passes.medoid") is False
    assert float(cfg.get("optim.lr")) == pytest.approx(2e-4)
    assert float(cfg.get("merger.lr")) == pytest.approx(1e-5)
    assert cfg.get("seeds.main") == [1000, 2000, 3000, 4000, 5000]
    T.require_train_keys(cfg, "a27 test")

    for bad_stage in ("main", "pilot"):
        with pytest.raises(SystemExit, match="ablation"):
            T.load_cfg("A27", stage=bad_stage, pilot=(bad_stage == "pilot"))

    # job_config rejects data.views drift on an A27 training folder
    run_dir = tmp_path / "runs" / "a27-train-A27-s1000-test"
    run_dir.mkdir(parents=True)
    (run_dir / "STATUS").write_text("done\n", encoding="utf-8")
    (run_dir / "train_meta.json").write_text(
        json.dumps({"arm": "A27", "seed": 1000, "stage": "ablation", "pilot": False}),
        encoding="utf-8",
    )
    import yaml

    saved = cfg.to_nested()
    saved["data"]["views"]["value"] = cohort.VIEWS
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"data\.views"):
        T.job_config(run_dir)


# ----- 3. Prompts & Model two-view row building -----


def test_prompts_two_view_and_check_rows_mixed_mode() -> None:
    img1 = Image.new("L", (16, 16), 10)
    img2 = Image.new("L", (16, 16), 200)
    r2 = prompts.build_row(
        case_id=1,
        findings="Clear.",
        impression="Normal.",
        condition="real",
        arm_has_image=True,
        images=[img1, img2],
    )
    r1 = prompts.build_row(
        case_id=2,
        findings="Clear.",
        impression="Normal.",
        condition="real",
        arm_has_image=True,
        images=[img1],
    )
    r0 = prompts.build_row(
        case_id=3,
        findings="Clear.",
        impression="Normal.",
        condition="no_image",
        arm_has_image=True,
    )
    assert len(r2["images"]) == 2 and r2["images"][0] is img1 and r2["images"][1] is img2
    assert len(r1["images"]) == 1 and r1["images"][0] is img1
    assert r0["images"] == []

    # frontal_only still strictly refuses 2-image rows
    with pytest.raises(prompts.PromptError, match="frontal_only"):
        prompts.check_rows([r2, r1], views=cohort.VIEWS)

    # frontal_plus_lateral_optional accepts mixed 2-view + 1-view
    prompts.check_rows([r2, r1], views=cohort.VIEWS_TWO_VIEW)
    # ...and accepts all 0-image (no_image pass)
    prompts.check_rows([r0], views=cohort.VIEWS_TWO_VIEW)
    # ...but still refuses mixing 0-image with 1/2-image in one pass
    with pytest.raises(prompts.PromptError, match="mix image and no-image"):
        prompts.check_rows([r2, r0], views=cohort.VIEWS_TWO_VIEW)

    # build_row refuses both image and images, None entries, or 2 images on non-real
    with pytest.raises(prompts.PromptError, match="both"):
        prompts.build_row(
            case_id=1,
            findings="F.",
            impression="I.",
            condition="real",
            arm_has_image=True,
            image=img1,
            images=[img1],
        )
    with pytest.raises(prompts.PromptError, match="None"):
        prompts.build_row(
            case_id=1,
            findings="F.",
            impression="I.",
            condition="real",
            arm_has_image=True,
            images=[img1, None],
        )
    with pytest.raises(prompts.PromptError, match="1 image"):
        prompts.build_row(
            case_id=1,
            findings="F.",
            impression="I.",
            condition="medoid",
            arm_has_image=True,
            images=[img1, img2],
        )


def test_model_make_rows_and_case_dataset_two_view() -> None:
    assert model.EXPECTED_3B["A27"] == 66_642_176
    assert model.arm_has_image("A27") is True
    assert model.views_for("A27", None) == cohort.VIEWS_TWO_VIEW

    c2 = _make_case(1, with_lateral=True)
    c1 = _make_case(2, with_lateral=False)
    rows = model.make_rows([c2, c1], "A27", "real", views=cohort.VIEWS_TWO_VIEW)
    assert len(rows[0]["images"]) == 2
    assert len(rows[1]["images"]) == 1
    assert rows[0]["images"][0].size == (40, 30)  # frontal first
    assert rows[0]["images"][1].size == (36, 28)  # lateral second

    ds = model.CaseDataset([c2, c1], "A27", views=cohort.VIEWS_TWO_VIEW)
    assert len(ds) == 2
    assert len(ds[0]["images"]) == 2 and len(ds[1]["images"]) == 1

    # no_image strips all images
    noimg = model.make_rows([c2, c1], "A27", "no_image", views=cohort.VIEWS_TWO_VIEW)
    assert [r["images"] for r in noimg] == [[], []]

    # medoid is refused on two-view (D-252)
    with pytest.raises(model.ModelCheckError, match="medoid"):
        model.make_rows([c2], "A27", "medoid", medoid=c1, views=cohort.VIEWS_TWO_VIEW)

    # decode-failed lateral fails closed instead of silently dropping to 1 view
    broken = _make_case(3, with_lateral=False, decode_failed_lateral=True)
    with pytest.raises(cohort.CohortError, match="lateral"):
        model.make_rows([broken], "A27", "real", views=cohort.VIEWS_TWO_VIEW)


# ----- 4. NLL grid recording & generation schema v2 -----


def test_nll_grid_record_two_view_and_image_content_check() -> None:
    class _Arr:
        def __init__(self, arr: np.ndarray) -> None:
            self._a = arr

        def reshape(self, *s: int) -> np.ndarray:
            return self._a.reshape(*s)

        def tolist(self) -> Any:
            return self._a.tolist()

        def __eq__(self, other: object) -> Any:
            return _Arr(self._a == other)

        def sum(self) -> Any:
            return int(self._a.sum())

        def any(self) -> bool:
            return bool(self._a.any())

    ids2 = _Arr(np.array([[10, 151655, 151655, 151655, 20]]))
    b2 = {"input_ids": ids2, "image_grid_thw": _Arr(np.array([[1, 40, 48], [1, 36, 44]]))}
    rec2 = nll.grid_record({"case_id": 1}, b2, 151655, two_view=True)
    assert rec2 == [1, 2, 1, 40, 48, 1, 36, 44, 3]

    b1 = {"input_ids": ids2, "image_grid_thw": _Arr(np.array([[1, 40, 48]]))}
    rec1 = nll.grid_record({"case_id": 2}, b1, 151655, two_view=True)
    assert rec1 == [2, 1, 1, 40, 48, "", "", "", 3]

    b0 = {"input_ids": _Arr(np.array([[10, 20]]))}
    rec0 = nll.grid_record({"case_id": 1}, b0, 151655, two_view=True)
    assert rec0 == [1, 0, "", "", "", "", "", "", 0]

    ids_ok = _Arr(np.array([[10, 151655, 151655, 20]]))
    bad_batch = {
        "input_ids": ids_ok,
        "pixel_values": _Arr(np.ones((4, 3))),
        "image_grid_thw": _Arr(np.array([[1, 2, 4]])),
    }
    with pytest.raises(nll.InputCheckError, match="image_grid_thw"):
        nll.check_image_content(bad_batch, 2, 151655)


def test_generate_rows_schema_v2_and_d252_condition_guard() -> None:
    c2 = _make_case(1, with_lateral=True)
    c1 = _make_case(2, with_lateral=False)
    dec = {"do_sample": False, "max_new_tokens": 128}
    outs = [
        {"output": "Imp 1.", "ids": [1, 2, 3], "hit_cap": False, "seconds": 0.5},
        {"output": "Imp 2.", "ids": [4, 5, 6], "hit_cap": False, "seconds": 0.4},
    ]
    real_rows = generate.generation_rows(
        run_id="a27-gen-A27-s1000-test",
        parent_run="a27-train-A27-s1000-test",
        checkpoint="checkpoint-300",
        arm="A27",
        seed=1000,
        split="T",
        condition="real",
        cases=[c2, c1],
        outs=outs,
        dec=dec,
        two_view=True,
    )
    assert len(real_rows) == 2
    assert real_rows[0]["schema_version"] == 2
    assert real_rows[0]["n_views"] == 2 and real_rows[0]["lateral_image_id"] == "lat_1"
    assert real_rows[1]["n_views"] == 1 and real_rows[1]["lateral_image_id"] is None
    for row in real_rows:
        schema.validate_generation_row(row)

    noimg_rows = generate.generation_rows(
        run_id="a27-gen-A27-s1000-noimg",
        parent_run="a27-train-A27-s1000-test",
        checkpoint="checkpoint-300",
        arm="A27",
        seed=1000,
        split="T",
        condition="no_image",
        cases=[c2, c1],
        outs=outs,
        dec=dec,
        two_view=True,
    )
    assert [r["n_views"] for r in noimg_rows] == [0, 0]
    assert [r["frontal_image_id"] for r in noimg_rows] == [None, None]
    assert [r["lateral_image_id"] for r in noimg_rows] == [None, None]
    for row in noimg_rows:
        schema.validate_generation_row(row)

    with pytest.raises(ValueError, match="D-252"):
        generate.generation_rows(
            run_id="a27-gen-A27-s1000-med",
            parent_run="a27-train-A27-s1000-test",
            checkpoint="checkpoint-300",
            arm="A27",
            seed=1000,
            split="T",
            condition="medoid",
            cases=[c2],
            outs=outs[:1],
            dec=dec,
            medoid=c1,
            two_view=True,
        )


# ----- 5. A27 smoke gate: selection + simulated mixed 2-view / 1-view collator -----


class _FakeTensor:
    """Minimal numpy-backed tensor supporting the subset of ops used by verify_collated_batch."""

    def __init__(self, arr: np.ndarray) -> None:
        self._a = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._a.shape

    def reshape(self, *s: int) -> _FakeTensor:
        return _FakeTensor(self._a.reshape(*s))

    def prod(self, dim: int = -1) -> _FakeTensor:
        return _FakeTensor(self._a.prod(axis=dim))

    def sum(self, dim: int | None = None) -> Any:
        if dim is None:
            return int(self._a.sum())
        return _FakeTensor(self._a.sum(axis=dim))

    def tolist(self) -> Any:
        return self._a.tolist()

    def __eq__(self, other: object) -> _FakeTensor:
        return _FakeTensor(self._a == other)

    def __ne__(self, other: object) -> _FakeTensor:
        return _FakeTensor(self._a != other)

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return _FakeTensor(self._a[idx])

    def __and__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self._a & other._a)


class _FakeProc:
    def __init__(self) -> None:
        self.image_processor = type("IP", (), {"merge_size": 2})()
        conv = staticmethod(lambda tok: 151655 if tok == model.IMAGE_PAD else -1)
        self.tokenizer = type("Tok", (), {"convert_tokens_to_ids": conv})()


def _fake_collator(*, drop_grid_row: bool = False, supervise_pad: bool = False):
    """Faithful mock of TRL DataCollatorForVisionLanguageModeling for mixed 1/2-image batches."""

    def _collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
        grids: list[list[int]] = []
        seqs: list[list[int]] = []
        labs: list[list[int]] = []
        for idx, ex in enumerate(examples):
            n_img = len(ex["images"])
            ex_grids = [[1, 4, 4] for _ in range(n_img)]
            grids.extend(ex_grids)
            n_pads = sum((g[0] * g[1] * g[2]) // 4 for g in ex_grids)
            prompt_toks = [100] + [151655] * n_pads + [101, 102]
            comp_toks = [201, 202, 151645, 198]
            seq = prompt_toks + comp_toks
            lab = [-100] * len(prompt_toks) + comp_toks
            if supervise_pad and idx == 0 and n_pads > 0:
                lab[1] = 151655
            seqs.append(seq)
            labs.append(lab)
        max_len = max(len(s) for s in seqs)
        pad_seqs = [s + [0] * (max_len - len(s)) for s in seqs]
        pad_labs = [la + [-100] * (max_len - len(la)) for la in labs]
        if drop_grid_row:
            grids = grids[:-1]
        return {
            "input_ids": _FakeTensor(np.array(pad_seqs, dtype=np.int64)),
            "labels": _FakeTensor(np.array(pad_labs, dtype=np.int64)),
            "pixel_values": _FakeTensor(np.ones((len(grids) * 16, 1176), dtype=np.float32)),
            "image_grid_thw": _FakeTensor(np.array(grids, dtype=np.int64)),
        }

    return _collate


def test_smoke_case_selection_and_mixed_collator(monkeypatch: pytest.MonkeyPatch) -> None:
    r_cases = [_make_case(i, with_lateral=True) for i in range(1, 35)] + [
        _make_case(100 + i, with_lateral=False) for i in range(1, 5)
    ]
    v_cases = [_make_case(200 + i, with_lateral=True) for i in range(1, 5)] + [
        _make_case(300 + i, with_lateral=False) for i in range(1, 5)
    ]
    all2, mixed_train, gen_cases = a27_smoke.select_smoke_cases(
        r_cases, v_cases, batch_size=16, n_one_view_in_train=2, n_gen_each=2
    )
    assert len(all2) == 16 and all(c.has_lateral for c in all2)
    assert len(mixed_train) == 32
    assert sum(c.has_lateral for c in mixed_train) == 30
    assert sum(not c.has_lateral for c in mixed_train) == 2
    assert len(gen_cases) == 4 and [c.has_lateral for c in gen_cases] == [True, True, False, False]

    proc = _FakeProc()
    monkeypatch.setattr(model, "collator", lambda _p: _fake_collator())

    # 1. All-16 two-view batch -> 32 grid rows
    info_all2 = a27_smoke.verify_collated_batch(proc, all2, label="all2")
    assert info_all2["n_two_view"] == 16 and info_all2["n_one_view"] == 0
    assert info_all2["n_images"] == 32 and info_all2["grid_rows"] == 32
    assert info_all2["total_image_tokens"] == 32 * 4

    # 2. Mixed 14 two-view + 2 frontal-only batch -> 30 grid rows
    mixed16 = [*mixed_train[:14], *mixed_train[-2:]]
    info_mix = a27_smoke.verify_collated_batch(proc, mixed16, label="mixed")
    assert info_mix["n_two_view"] == 14 and info_mix["n_one_view"] == 2
    assert info_mix["n_images"] == 30 and info_mix["grid_rows"] == 30
    assert info_mix["total_image_tokens"] == 30 * 4

    # 3. Fail closed on missing grid row
    monkeypatch.setattr(model, "collator", lambda _p: _fake_collator(drop_grid_row=True))
    with pytest.raises(a27_smoke.SmokeError, match="image_grid_thw"):
        a27_smoke.verify_collated_batch(proc, mixed16, label="bad_grid")

    # 4. Fail closed on supervised <|image_pad|>
    monkeypatch.setattr(model, "collator", lambda _p: _fake_collator(supervise_pad=True))
    with pytest.raises(a27_smoke.SmokeError, match="supervised"):
        a27_smoke.verify_collated_batch(proc, mixed16, label="bad_sup")


# ----- 6. A27 queue & eval planner -----


def test_a27_queue_check_and_run_seeds() -> None:
    a27_queue.check_config()
    cmd = a27_queue.train_cmd(1000, server_root=Path("/scratch/dlproject"))
    assert "--arm" in cmd and cmd[cmd.index("--arm") + 1] == "A27"
    assert "--phase" in cmd and cmd[cmd.index("--phase") + 1] == "a27"
    assert "--server-root" in cmd

    calls: list[list[str]] = []

    def fake_job(c: list[str], _what: str) -> Path | None:
        calls.append(c)
        if "vlsft.train" in c:
            return Path("/tmp/a27-train-A27-s1000-test")
        return Path("/tmp/a27-nll-A27-s1000-test")

    res = a27_queue.run_seeds([1000], job=fake_job)
    assert len(res) == 1 and res[0]["result"] == "ok"
    assert res[0]["train_run"] == "a27-train-A27-s1000-test"
    assert res[0]["nll_run"] == "a27-nll-A27-s1000-test"
    assert len(calls) == 2

    with pytest.raises(SystemExit):
        a27_queue.main(["9999"])  # not in seeds.main


def test_a27_eval_plan_passes_exact_20_real_and_no_image_only() -> None:
    picked = [
        {
            "arm": "A27",
            "seed": s,
            "train_run": f"a27-train-A27-s{s}-x",
            "nll_run": f"a27-nll-A27-s{s}-x",
            "checkpoint": "checkpoint-300",
            "final_checkpoint": "checkpoint-600",
        }
        for s in (1000, 2000, 3000, 4000, 5000)
    ]
    passes = a27_eval.plan_passes(picked, include_e5=False)
    assert len(passes) == 20  # 5 seeds x 2 slices (T20, T10) x 2 conditions (real, no_image)
    assert {p.arm for p in passes} == {"A27"}
    assert {p.slice for p in passes} == {"T20", "T10"}
    assert {p.condition for p in passes} == {"real", "no_image"}
    assert all(p.view == "pick" for p in passes)


def test_a27_eval_collect_seed_caches_and_select_score_runs(tmp_path: Path) -> None:
    pairs = (
        ("main-mgent-1", "main-score-A1-s1000-1"),
        ("main-mgenv-1", "main-score-Bt-s1000-2"),
    )
    for aid, sc in pairs:
        ad = tmp_path / "analysis" / aid
        ad.mkdir(parents=True)
        (ad / "STATUS").write_text("done\n", encoding="utf-8")
        (ad / "main_gen_result.json").write_text(
            json.dumps({"scores": [{"result": "done", "score_run": sc}]}), encoding="utf-8"
        )
        sd = tmp_path / "runs" / sc
        sd.mkdir(parents=True)
        (sd / "STATUS").write_text("done\n", encoding="utf-8")
        (sd / "pair_cache.jsonl").write_text('{"k":"v"}\n', encoding="utf-8")

    caches = a27_eval._collect_seed_caches(tmp_path, ["main-mgent-1", "main-mgenv-1"])
    assert len(caches) == 2

    gens_list = []
    scores_list = []
    for s in (1000, 2000, 3000, 4000, 5000):
        for sl in ("T20", "T10"):
            for cond in ("real", "no_image"):
                gid = f"a27-gen-A27-s{s}-{sl}-{cond}"
                sid = f"a27-score-A27-s{s}-{sl}-{cond}"
                gens_list.append(
                    {
                        "arm": "A27",
                        "seed": s,
                        "slice": sl,
                        "condition": cond,
                        "view": "pick",
                        "gen_run": gid,
                        "result": "done",
                    }
                )
                scores_list.append({"gen_run": gid, "score_run": sid, "result": "done"})
    rec = {"gens": gens_list, "scores": scores_list}
    got = a27_eval.select_a27_score_runs(rec, view="pick", require_complete=True)
    assert len(got) == 20


# ----- 7. A27 CPU statistical analysis + 3-cut stratum readout + push allow-list -----


def _synthetic_table(*, n_two: int = 18, n_one: int = 4) -> TAB.Table:
    n = n_two + n_one
    split_rows = [
        {
            "uid": i + 1,
            "slice": "T20" if i < n - 2 else "T10",
            "group_id": i // 2,
            "label_normal": (i % 2 == 0),
            "mesh_stratum": "normal" if (i % 2 == 0) else "other",
            "dup_stratum": "multi",
            "big_group": False,
        }
        for i in range(n)
    ]
    cases = TAB.Cases.from_split_rows(split_rows)
    seeds = (1000, 2000, 3000, 4000, 5000)
    rng = np.random.default_rng(12345)

    metrics_list = list(TAB.PRIMARIES) + list(A27_STATS.DEFAULT_SECONDARIES)
    score_rows: list[dict[str, Any]] = []
    gen_rows: list[dict[str, Any]] = []

    cells_and_shifts = (
        (A27_STATS.MAIN_BT, 0.30),
        (A27_STATS.MAIN_A1_REAL, 0.45),
        (A27_STATS.A27_REAL, 0.52),
        (A27_STATS.A27_NOIMG, 0.31),
    )
    for cell, shift in cells_and_shifts:
        arm, cond, donor = cell
        for s_idx, seed in enumerate(seeds):
            for i, cid in enumerate(cases.ids):
                sl = cases.slices[i]
                has_lat = i < n_two
                n_v = (2 if has_lat else 1) if (arm == "A27" and cond == "real") else 0
                gen_rows.append(
                    {
                        "schema_version": 2 if arm == "A27" else 1,
                        "run_id": f"gen-{arm}-{cond}-{sl}-s{seed}",
                        "arm": arm,
                        "seed": seed,
                        "case_id": cid,
                        "input_condition": cond,
                        "donor_pass": donor,
                        "output": f"No acute disease {cid}.",
                        "n_views": n_v,
                        "lateral_image_id": (
                            f"lat_{cid}" if (arm == "A27" and cond == "real" and has_lat) else None
                        ),
                    }
                )
                for form in A27_STATS.FORMS:
                    row: dict[str, Any] = {
                        "run_id": f"score-{arm}-{cond}-{sl}-s{seed}",
                        "arm": arm,
                        "seed": seed,
                        "case_id": cid,
                        "input_condition": cond,
                        "donor_pass": donor,
                        "form": form,
                    }
                    for m in metrics_list:
                        v = float(shift + 0.01 * s_idx + rng.normal(0.0, 0.02))
                        if m == "green_sig_count":
                            v = float((1.0 - shift) + 0.01 * s_idx + rng.normal(0.0, 0.02))
                        row[m] = v
                    score_rows.append(row)

    return TAB.Table.build(cases, seeds, score_rows, gen_rows, primary_form="stripped")


def test_a27_analysis_three_cuts_and_markdown_report() -> None:
    cfg = T.load_cfg("A27", stage="ablation", pilot=False)
    tab = _synthetic_table(n_two=18, n_one=4)
    has_lat = A27_STATS.extract_has_lateral(tab)
    assert int(has_lat.sum()) == 18 and int((~has_lat).sum()) == 4

    res = A27_STATS.analyze_table(
        tab,
        margins=cfg.get("analysis.margins.primary"),
        strict_margins=cfg.get("analysis.margins.strict_tier"),
        n_boot=1000,
        n_perm=1000,
        rng_boot=S.stream(cfg, "bootstrap", "a27_ablation"),
        rng_perm=S.stream(cfg, "permutation", "a27_ablation"),
    )
    assert res["cut_counts"]["all"]["n_cases"] == 22
    assert res["cut_counts"]["two_view"]["n_cases"] == 18
    assert res["cut_counts"]["one_view"]["n_cases"] == 4

    for form in ("stripped", "raw"):
        for cname in ("A27_real_vs_Bt", "A27_real_vs_A1_real", "A27_type_i"):
            for cut in ("all", "two_view", "one_view"):
                c = res["forms"][form]["cuts"][cut]["contrasts"][cname]
                assert "primaries" in c
                for m in TAB.PRIMARIES:
                    p = c["primaries"][m]
                    assert p["p_exact_252_holm"] is not None
                    assert "paired_t_ci95" in p and "cluster_contrast" in p

    report = A27_STATS.render_report(res, analysis_id="a27-analysis-test")
    assert "A27_real_vs_Bt" in report
    assert "D-252" in report and "D-088" in report and "D-240" in report
    assert "two_view" in report and "one_view" in report

    # Seed disagreement on n_views fails closed
    tab.gen_rows(A27_STATS.A27_REAL)[0, 1]["n_views"] = 1
    with pytest.raises(A27_STATS.A27AnalysisError, match="disagrees"):
        A27_STATS.extract_has_lateral(tab)


def test_a27_analysis_small_one_view_cluster_guard() -> None:
    """BUG-FIR-19 guard: G < 2 clusters in one_view returns insufficient_groups cleanly."""
    cfg = T.load_cfg("A27", stage="ablation", pilot=False)
    tab = _synthetic_table(n_two=18, n_one=1)  # 1 frontal-only case -> G = 1 group
    res = A27_STATS.analyze_table(
        tab,
        margins=cfg.get("analysis.margins.primary"),
        strict_margins=cfg.get("analysis.margins.strict_tier"),
        n_boot=1000,
        n_perm=1000,
        rng_boot=S.stream(cfg, "bootstrap", "a27_ablation"),
        rng_perm=S.stream(cfg, "permutation", "a27_ablation"),
    )
    one_view_p = res["forms"]["stripped"]["cuts"]["one_view"]["contrasts"]["A27_real_vs_Bt"][
        "primaries"
    ]["rougeL_f1"]
    assert one_view_p["insufficient_groups"] is True
    assert one_view_p["cluster_contrast"] is None
    assert one_view_p["n_groups"] == 1


def test_push_results_allowlist_includes_all_a27_outputs() -> None:
    txt = (REPO / "scripts" / "push_results.sh").read_text(encoding="utf-8")
    for fname in (
        "a27_smoke_summary.json",
        "a27_eval_result.json",
        "a27_analysis_result.json",
        "a27_analysis_report.md",
    ):
        assert fname in txt, f"{fname} missing from push_results.sh allow-list"
    assert '[[ -d "$RESULTS/.git" || -f "$RESULTS/.git" ]]' in txt


def test_a27_eval_run_step_watchdog_contract(tmp_path: Path) -> None:
    """Rule-15 C-1 regression: watchdog.run_watched returns (rc, secs) and raises StallError."""
    from vlsft import watchdog

    announced = tmp_path / "runs" / "a27-gen-A27-s1000-test"
    announced.mkdir(parents=True)
    (announced / "STATUS").write_text("running\n", encoding="utf-8")

    # 1. Success: rc == 0, positive float secs -> MUST return (Path, secs), NOT None!
    def ok_watched(cmd, *, env, **_kw):
        _ = env
        out_p = Path(cmd[cmd.index("--out-file") + 1])
        out_p.write_text(str(announced) + "\n", encoding="utf-8")
        return 0, 12.5

    folder, secs = a27_eval.run_step(
        ["python", "-m", "vlsft.generate"],
        env={},
        log_file=tmp_path / "ok.log",
        label="ok",
        watched=ok_watched,
    )
    assert folder == announced and secs == pytest.approx(12.5)

    # 2. Failure: rc == 1 -> marks announced running folder failed and returns None
    def fail_watched(_cmd, *, env, **_kw):
        Path(env[runs.ANNOUNCE_ENV]).write_text(str(announced) + "\n", encoding="utf-8")
        return 1, 3.0

    folder, secs = a27_eval.run_step(
        ["python", "-m", "vlsft.generate"],
        env={},
        log_file=tmp_path / "fail.log",
        label="fail",
        watched=fail_watched,
    )
    assert folder is None and secs == pytest.approx(3.0)
    assert runs.read_status(announced).startswith("failed:")

    # 3. Stall: StallError -> marks announced running folder failed and re-raises
    (announced / "STATUS").write_text("running\n", encoding="utf-8")

    def stall_watched(_cmd, *, env, **_kw):
        Path(env[runs.ANNOUNCE_ENV]).write_text(str(announced) + "\n", encoding="utf-8")
        raise watchdog.StallError("stalled")

    with pytest.raises(watchdog.StallError):
        a27_eval.run_step(
            ["python", "-m", "vlsft.generate"],
            env={},
            log_file=tmp_path / "stall.log",
            label="stall",
            watched=stall_watched,
        )
    assert "stalled" in runs.read_status(announced)


def test_a27_eval_collect_seed_caches_includes_same_fingerprint_extra_runs(tmp_path: Path) -> None:
    """Rule-15 C-3 regression: extra same-fingerprint *-score-* runs (e.g. D-147) are included."""
    hdr_same = json.dumps(
        {"header": {"cache_format": 1, "fingerprint": "fpA", "key_rule": "scored_strings"}}
    )
    hdr_diff = json.dumps(
        {"header": {"cache_format": 1, "fingerprint": "fpB", "key_rule": "scored_strings"}}
    )

    ad = tmp_path / "analysis" / "main-mgent-1"
    ad.mkdir(parents=True)
    (ad / "STATUS").write_text("done\n", encoding="utf-8")
    (ad / "main_gen_result.json").write_text(
        json.dumps({"scores": [{"result": "done", "score_run": "main-score-A1-s1000-1"}]}),
        encoding="utf-8",
    )
    for sid, hdr in (
        ("main-score-A1-s1000-1", hdr_same),
        ("main-score-pairs-s0-pairs-d147-1", hdr_same),
        ("old-score-other-fp-1", hdr_diff),
    ):
        sd = tmp_path / "runs" / sid
        sd.mkdir(parents=True)
        (sd / "STATUS").write_text("done\n", encoding="utf-8")
        (sd / "pair_cache.jsonl").write_text(hdr + "\n", encoding="utf-8")

    got = a27_eval._collect_seed_caches(tmp_path, ["main-mgent-1"])
    assert "main-score-A1-s1000-1" in got
    assert "main-score-pairs-s0-pairs-d147-1" in got
    assert "old-score-other-fp-1" not in got


def test_a27_eval_select_score_runs_refuses_incomplete_plan() -> None:
    """Rule-15 M-2 regression: incomplete planned passes fail closed even if error is None."""
    models = [
        {
            "seed": s,
            "train_run": f"tr-{s}",
            "checkpoint": "checkpoint-300",
            "final_checkpoint": "checkpoint-600",
        }
        for s in (1000, 2000)
    ]
    rec = {
        "models": models,
        "include_e5": False,
        "missing_gens": [],
        "gens": [
            {
                "arm": "A27",
                "seed": 1000,
                "slice": "T20",
                "condition": "real",
                "view": "pick",
                "gen_run": "g1",
                "result": "done",
            }
        ],
        "scores": [{"gen_run": "g1", "score_run": "s1", "result": "done"}],
    }
    with pytest.raises(a27_eval.A27EvalError, match="missing"):
        a27_eval.select_a27_score_runs(rec, view="pick", require_complete=True)


def test_a27_analysis_raw_independent_of_secondaries_and_primary_required() -> None:
    """Rule-15 M-3 & M-5 regression: raw form RNG independent of secondaries; stripped required."""
    cfg = T.load_cfg("A27", stage="ablation", pilot=False)
    tab = _synthetic_table(n_two=18, n_one=4)
    kw = {
        "margins": cfg.get("analysis.margins.primary"),
        "strict_margins": cfg.get("analysis.margins.strict_tier"),
        "n_boot": 1000,
        "n_perm": 1000,
    }
    r_with = A27_STATS.analyze_table(
        tab,
        **kw,
        rng_boot=S.stream(cfg, "bootstrap", "a27_ablation"),
        rng_perm=S.stream(cfg, "permutation", "a27_ablation"),
        include_secondaries=True,
    )
    r_no = A27_STATS.analyze_table(
        tab,
        **kw,
        rng_boot=S.stream(cfg, "bootstrap", "a27_ablation"),
        rng_perm=S.stream(cfg, "permutation", "a27_ablation"),
        include_secondaries=False,
    )
    assert (
        r_with["forms"]["raw"]["cuts"]["all"]["contrasts"]["A27_real_vs_Bt"]["primaries"][
            "rougeL_f1"
        ]["cluster_contrast"]
        == r_no["forms"]["raw"]["cuts"]["all"]["contrasts"]["A27_real_vs_Bt"]["primaries"][
            "rougeL_f1"
        ]["cluster_contrast"]
    )
    # m-1: secondary bullets must appear AFTER the contrast table, never between table rows
    report = A27_STATS.render_report(r_with, analysis_id="a27-test")
    lines = report.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("- *") and i + 1 < len(lines):
            assert not lines[i + 1].startswith("| `A27_"), "table broken by interleaved bullet"

    # M-5: missing primary 'stripped' form fails closed
    bad_tab = TAB.Table(
        cases=tab.cases,
        seeds=tab.seeds,
        primary_form="stripped",
        scores={k: v for k, v in tab.scores.items() if k[3] != "stripped"},
        gens=tab.gens,
    )
    with pytest.raises(A27_STATS.A27AnalysisError, match="stripped"):
        A27_STATS.analyze_table(
            bad_tab,
            **kw,
            rng_boot=S.stream(cfg, "bootstrap", "a27_ablation"),
            rng_perm=S.stream(cfg, "permutation", "a27_ablation"),
        )


def test_schema_v2_rejects_non_d252_conditions() -> None:
    """Rule-15 m-3 regression: schema v2 refuses medoid/flipped/donor."""
    c1 = _make_case(1, with_lateral=False)
    row = generate.generation_rows(
        run_id="a27-gen-A27-s1000-test",
        parent_run="a27-train-A27-s1000-test",
        checkpoint="checkpoint-300",
        arm="A27",
        seed=1000,
        split="T",
        condition="real",
        cases=[c1],
        outs=[{"output": "Imp.", "ids": [1], "hit_cap": False, "seconds": 0.1}],
        dec={"do_sample": False, "max_new_tokens": 128},
        two_view=True,
    )[0]
    bad = {**row, "input_condition": "medoid", "medoid_id": "2"}
    with pytest.raises(schema.SchemaError, match="D-252"):
        schema.validate_generation_row(bad)
