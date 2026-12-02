"""Tests for PR 3: D-039/D-245/D-255 donor generation + grid.csv and D-255 §7.11 linear probe."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from vlsft import donor_rows, donors, nll, runs, schema, seeds
from vlsft import probe as P
from vlsft.config import override
from vlsft.data.cohort import Case
from vlsft.train import load_cfg

_F6 = "d" * 40


def _fake_case(
    uid: int,
    *,
    label_normal: bool = True,
    mesh: str = "normal",
    color: int = 128,
) -> Any:
    pytest.importorskip("PIL")
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (28, 28), color).save(buf, format="PNG")
    return Case(
        uid=uid,
        findings=f"Findings {uid}: heart normal.",
        impression="No acute cardiopulmonary process." if label_normal else "Cardiomegaly.",
        impression_published="No acute cardiopulmonary process."
        if label_normal
        else "Cardiomegaly.",
        mesh=mesh,
        label_normal=label_normal,
        mesh_stratum="clean_normal" if label_normal else "abnormal_ref",
        frontal=buf.getvalue(),
        frontal_bytes_sha256=f"f{uid:063d}",
        frontal_pixel_sha256=f"p{uid:063d}",
        frontal_width=28,
        frontal_height=28,
        lateral_bytes_sha256=None,
        lateral_pixel_sha256=None,
    )


def _fake_train_run(
    root: Path,
    *,
    arm: str = "A1",
    seed: int = 1000,
    phase: str = "main",
    stamp: str = "000001",
    ckpt: str = "checkpoint-240",
    merger_lr: Any = 1e-5,
    run_kind: str | None = None,
) -> Path:
    cfg = load_cfg(arm, phase, False)
    if (
        isinstance(merger_lr, int | float)
        and not isinstance(merger_lr, bool)
        and cfg.peek("merger.lr") != merger_lr
    ):
        override(cfg, "merger.lr", float(merger_lr), "sensitivity")
    var = "lr2e-4-mlr1e-4" if run_kind else "lr2e-4"
    rid = f"{phase}-train-{arm}-s{seed}-{var}-20261201-{stamp}-abcdef"
    folder = root / "runs" / rid
    folder.mkdir(parents=True)
    ckpt_dir = folder / "checkpoints" / ckpt
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"")
    (folder / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg.to_nested(), sort_keys=True, allow_unicode=True), encoding="utf-8"
    )
    meta: dict[str, Any] = {
        "run_id": rid,
        "arm": arm,
        "seed": seed,
        "phase": phase,
        "variant": var,
        "stage": phase,
        "pilot": False,
        "lr": 2e-4,
        "merger_lr": merger_lr,
        "sched": "cosine",
    }
    if run_kind is not None:
        meta["run_kind"] = run_kind
    (folder / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    runs.set_status(folder, runs.DONE)
    return folder


# ----- 1. Donor generation + grid.csv (light) -----


def test_generation_rows_for_donor_conditions_preserve_schema_v1() -> None:
    rec = _fake_case(101, label_normal=True)
    don = _fake_case(202, label_normal=False)
    kw = {
        "run_id": "main-gen-A1-s1000-mism-opp-c240-20261201-000000-abcdef",
        "parent_run": "main-train-A1-s1000-lr2e-4-20261201-000000-abcdef",
        "checkpoint": "checkpoint-240",
        "arm": "A1",
        "seed": 1000,
        "split": "T",
        "cases": [rec],
        "outs": [
            {
                "ids": [1, 2],
                "output": "No acute disease.",
                "hit_cap": False,
                "seconds": 0.25,
            }
        ],
        "dec": {"do_sample": False, "max_new_tokens": 128},
    }
    for cond in nll.DONOR_CONDITIONS:
        rows = __import__("vlsft.generate", fromlist=["generation_rows"]).generation_rows(
            condition=cond,
            donor_of={"101": "202"},
            donor_pool={"202": don},
            **kw,
        )
        assert len(rows) == 1
        r = rows[0]
        schema.validate_generation_row(r)
        assert r["input_condition"] == "donor"
        assert r["donor_pass"] == cond
        assert r["donor_case_id"] == "202"
        assert r["frontal_image_id"] == don.frontal_bytes_sha256
        assert r["medoid_id"] is None and r["flipped"] is False

    from vlsft import generate as G

    with pytest.raises(donor_rows.DonorRowError, match="donor_of"):
        G.generation_rows(condition="opposite_label", **kw)
    with pytest.raises(donor_rows.DonorRowError, match="for a donor condition"):
        G.generation_rows(condition="real", donor_of={"101": "202"}, donor_pool={"202": don}, **kw)


def test_generate_main_donor_cross_slice_grid_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vlsft.generate --condition opposite_label|same_label --donor-map reads cross-slice donors
    across T20 + T10, records manifest + run ID mism-opp/mism-same, and writes grid.csv."""
    from vlsft import generate as G
    from vlsft import model as M

    (tmp_path / "runs").mkdir()
    a1_dir = _fake_train_run(tmp_path, arm="A1")
    bt_dir = _fake_train_run(tmp_path, arm="Bt", merger_lr=None, stamp="000002")

    # Cross-slice pool: T20 recipient (uid 101) gets T10 opposite-label donor (uid 202), and
    # T10 same-label donor (uid 203) maps to uid 202.
    t20_rec = _fake_case(101, label_normal=True, color=20)
    t20_don_same = _fake_case(102, label_normal=True, color=40)
    t10_don_opp = _fake_case(202, label_normal=False, color=200)
    t10_don_same = _fake_case(203, label_normal=False, color=220)

    dm_dir = tmp_path / "runs" / "main-prep-A1-s7001-donormap-20261201-000000-abcdef"
    dm_dir.mkdir()
    opp_map = donors.DonorMap(
        pairs=[
            donors.Pairing(101, 202, "opposite_label", "normal<-abnormal", True),
            donors.Pairing(102, 203, "opposite_label", "normal<-abnormal", True),
            donors.Pairing(202, 101, "opposite_label", "abnormal<-normal", True),
            donors.Pairing(203, 102, "opposite_label", "abnormal<-normal", True),
        ],
        caps={"normal<-abnormal": 1, "abnormal<-normal": 1},
        tries={"normal<-abnormal": 1, "abnormal<-normal": 1},
        repaired={"normal<-abnormal": False, "abnormal<-normal": False},
        pass_name="opposite_label",
    )
    same_map = donors.DonorMap(
        pairs=[
            donors.Pairing(101, 102, "same_label", "normal<-normal", True),
            donors.Pairing(102, 101, "same_label", "normal<-normal", True),
            donors.Pairing(202, 203, "same_label", "abnormal<-abnormal", True),
            donors.Pairing(203, 202, "same_label", "abnormal<-abnormal", True),
        ],
        caps={"normal<-normal": 1, "abnormal<-abnormal": 1},
        tries={"normal<-normal": 1, "abnormal<-abnormal": 1},
        repaired={"normal<-normal": False, "abnormal<-abnormal": False},
        pass_name="same_label",
    )
    (dm_dir / "donor_map_opposite_label.csv").write_text(
        donors.donor_map_csv(opp_map, 7001, "opposite_label"), encoding="utf-8"
    )
    (dm_dir / "donor_map_same_label.csv").write_text(
        donors.donor_map_csv(same_map, 7001, "same_label"), encoding="utf-8"
    )

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            bfloat16="bf16",
            __version__="0.0",
            version=SimpleNamespace(cuda="none"),
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    from vlsft import train as T

    monkeypatch.setattr(T, "require_one_gpu", lambda: None)
    loaded_slices_seen: list[list[str]] = []

    def fake_load_cases(_cfg, _root, slices):
        loaded_slices_seen.append(list(slices))
        bank = {"T20": [t20_rec, t20_don_same], "T10": [t10_don_opp, t10_don_same], "V": []}
        return {s: bank[s] for s in slices}, {"split/SHA256SUMS": "0" * 64}

    monkeypatch.setattr(M, "load_cases", fake_load_cases)
    monkeypatch.setattr(M, "load_trained", lambda *_a: (object(), {"merger_fix": "fix1"}))
    monkeypatch.setattr(M, "load_processor", lambda *_a: object())
    monkeypatch.setattr(G, "effective_generation_config", lambda _m, dec: dict(dec))

    def fake_generate(_m, _p, rows, *_a, **_k):
        row_list = list(rows)
        return [
            {
                "ids": [10, 11],
                "output": "Unchanged.",
                "hit_cap": False,
                "seconds": 0.1,
                "image_tokens": 14,
                "grid": [r["case_id"], 1, 2, 28, 14],
            }
            for r in row_list
        ]

    monkeypatch.setattr(G, "generate", fake_generate)

    # CLI guard refusals (including m-5 unfinished donor_map before loading data)
    with pytest.raises(SystemExit, match="not a finished"):
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "opposite_label",
                "--donor-map",
                str(dm_dir),
            ]
        )
    runs.set_status(dm_dir, runs.RUNNING)
    with pytest.raises(SystemExit, match="not a finished"):
        nll.main(
            [
                "--train-run",
                str(a1_dir),
                "--slice",
                "T",
                "--condition",
                "opposite_label",
                "--donor-map",
                str(dm_dir),
            ]
        )
    assert loaded_slices_seen == []
    runs.set_status(dm_dir, runs.DONE)
    with pytest.raises(SystemExit, match="D-054"):
        G.main(
            [
                "--train-run",
                str(bt_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "opposite_label",
                "--donor-map",
                str(dm_dir),
            ]
        )
    with pytest.raises(SystemExit, match="test split"):
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "V",
                "--condition",
                "opposite_label",
                "--donor-map",
                str(dm_dir),
            ]
        )
    with pytest.raises(SystemExit, match="--donor-map"):
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "same_label",
            ]
        )
    with pytest.raises(SystemExit, match="only for opposite_label"):
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "real",
                "--donor-map",
                str(dm_dir),
            ]
        )

    out_opp = tmp_path / "opp.txt"
    assert (
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "opposite_label",
                "--donor-map",
                str(dm_dir),
                "--out-file",
                str(out_opp),
            ]
        )
        == 0
    )
    assert set(loaded_slices_seen[-1]) == {"T20", "T10"}  # T10 loaded for T20 cross-slice donor!
    opp_dir = Path(out_opp.read_text("utf-8").strip())
    assert "-mism-opp-c240-" in opp_dir.name and len(opp_dir.name) <= runs.MAX_ID_LENGTH
    gen_opp = list(schema.read_generations(opp_dir / "generations.jsonl"))
    assert [(r["case_id"], r["donor_case_id"], r["donor_pass"]) for r in gen_opp] == [
        ("101", "202", "opposite_label"),
        ("102", "203", "opposite_label"),
    ]
    assert [r["frontal_image_id"] for r in gen_opp] == [
        t10_don_opp.frontal_bytes_sha256,
        t10_don_same.frontal_bytes_sha256,
    ]
    with (opp_dir / "grid.csv").open(encoding="utf-8") as fh:
        grid_rows = list(csv.reader(fh))
    assert grid_rows == [
        ["case_id", "t", "h", "w", "n_image_tokens"],
        ["101", "1", "2", "28", "14"],
        ["102", "1", "2", "28", "14"],
    ]
    assert "donor_map_opposite_label.csv" in (opp_dir / "inputs.sha256").read_text("utf-8")
    summ_opp = json.loads((opp_dir / "gen_summary.json").read_text("utf-8"))
    assert summ_opp["donor_pass"] == "opposite_label" and summ_opp["grid_file"] == "grid.csv"

    out_same = tmp_path / "same.txt"
    assert (
        G.main(
            [
                "--train-run",
                str(a1_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T",
                "--condition",
                "same_label",
                "--donor-map",
                str(dm_dir),
                "--n",
                "2",
                "--out-file",
                str(out_same),
            ]
        )
        == 0
    )
    same_dir = Path(out_same.read_text("utf-8").strip())
    assert "-mism-same-c240-" in same_dir.name
    gen_same = list(schema.read_generations(same_dir / "generations.jsonl"))
    assert [(r["case_id"], r["donor_case_id"], r["split"]) for r in gen_same] == [
        ("101", "102", "T"),
        ("102", "101", "T"),
    ]


# ----- 2. D-255 §7.11 Linear Probe (light) -----


def test_weighted_auroc_draws_matches_sklearn_with_ties_and_degenerate_draws() -> None:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(123)
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int8)
    # Include deliberate exact score ties!
    scores = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.7, 0.3, 0.9, 0.5, 0.5, 0.8, 0.15])
    group_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    idx = rng.integers(0, 6, size=(20, 6))
    # Force one replicate with all-negative or zero positives (only group 0 has y==0)
    idx[0] = np.zeros(6, dtype=np.int64)
    draws = P.weighted_auroc_draws(y, scores, group_idx, idx, chunk_size=7)
    assert np.isnan(draws[0])
    for b in range(1, 20):
        w_grp = np.bincount(idx[b], minlength=6)
        w = w_grp[group_idx].astype(np.float64)
        want = roc_auc_score(y, scores, sample_weight=w)
        assert draws[b] == pytest.approx(want, abs=1e-12)


def test_probe_dataset_mesh_heads_and_effusion_threshold() -> None:
    cases = [
        _fake_case(1, label_normal=True, mesh="normal"),
        _fake_case(2, label_normal=False, mesh="Cardiomegaly/mild; Pleural Effusion/left"),
        _fake_case(3, label_normal=False, mesh="Pulmonary Atelectasis/base; Opacity"),
    ]
    split_rows = [
        {"uid": "1", "slice": "R", "group_id": "10"},
        {"uid": "2", "slice": "T20", "group_id": "20"},
        {"uid": "3", "slice": "T10", "group_id": "30"},
    ]
    ds = P.build_probe_dataset(cases, split_rows)
    assert ds.splits == ("R", "T", "T")
    assert list(ds.y_by_label["abnormal"]) == [0, 1, 1]
    assert list(ds.y_by_label["cardiomegaly"]) == [0, 1, 0]
    assert list(ds.y_by_label["pulmonary atelectasis"]) == [0, 0, 1]
    assert list(ds.y_by_label["opacity"]) == [0, 0, 1]
    assert list(ds.y_by_label["pleural effusion"]) == [0, 1, 0]
    assert ds.effusion_included is False
    assert ds.evaluated_labels == ("abnormal", "cardiomegaly", "pulmonary atelectasis", "opacity")

    # 30 effusion positives on test meets MIN_EFFUSION_TEST_POSITIVES
    many_cases = [_fake_case(i + 1, label_normal=False, mesh="Pleural Effusion") for i in range(30)]
    many_split = [{"uid": str(i + 1), "slice": "T20", "group_id": str(i + 1)} for i in range(30)]
    ds_eff = P.build_probe_dataset(many_cases, many_split)
    assert ds_eff.effusion_included is True and "pleural effusion" in ds_eff.evaluated_labels


def test_evaluate_probes_end_to_end_synthetic_signal_and_d129_spread() -> None:
    """Full §7.11 evaluation: R primary + V sensitivity fits, grouped CV, shared bootstrap
    across 5 seeds, D-129 base-vs-A1 check, effusion excluded < 30, reproducible by seed."""
    cfg = load_cfg("A1", "main", False)
    rng = np.random.default_rng(42)
    n_r, n_v, n_t = 90, 40, 60
    splits = (["R"] * n_r) + (["V"] * n_v) + (["T20"] * (n_t // 2)) + (["T10"] * (n_t // 2))
    n = len(splits)

    cases = []
    split_rows = []
    y_abn = np.zeros(n, dtype=bool)
    for i, sl in enumerate(splits):
        abn = (i % 2) == 1
        y_abn[i] = abn
        mesh = (
            "Cardiomegaly; Pulmonary Atelectasis; Opacity; Pleural Effusion"
            if (abn and i % 3 == 0)
            else ("Cardiomegaly; Opacity; Pulmonary Atelectasis" if abn else "normal")
        )
        cases.append(_fake_case(i + 1, label_normal=not abn, mesh=mesh))
        split_rows.append({"uid": str(i + 1), "slice": sl, "group_id": str((i // 2) + 1)})

    ds = P.build_probe_dataset(cases, split_rows)
    assert not ds.effusion_included and ds.test_positives["abnormal"] == 30

    # Plant strong signal in A1 mergers, weaker noisy signal in base_merger, weak signal in ViT
    signal = np.where(y_abn, 1.5, -1.5).astype(np.float32)
    feats: dict[str, np.ndarray] = {
        "raw_vit": np.column_stack([0.6 * signal, np.zeros((n, 7))])
        + rng.normal(0, 1.0, (n, 8)).astype(np.float32),
        "base_merger": np.column_stack([0.25 * signal, np.zeros((n, 7))])
        + rng.normal(0, 1.0, (n, 8)).astype(np.float32),
    }
    for s in (1000, 2000, 3000, 4000, 5000):
        seed_rng = np.random.default_rng(s)
        feats[f"a1_s{s}"] = np.column_stack([2.2 * signal, np.zeros((n, 7))]) + seed_rng.normal(
            0, 0.35, (n, 8)
        ).astype(np.float32)

    cv_seed = seeds.sklearn_seed(cfg, "ir_analysis", "probe_cv")
    res1 = P.evaluate_probes(
        feats,
        ds,
        seeds_list=[1000, 2000, 3000, 4000, 5000],
        cv_seed=cv_seed,
        boot_rng=seeds.stream(cfg, "ir_analysis", "boot_main"),
        n_boot=1000,
    )
    res2 = P.evaluate_probes(
        feats,
        ds,
        seeds_list=[1000, 2000, 3000, 4000, 5000],
        cv_seed=cv_seed,
        boot_rng=seeds.stream(cfg, "ir_analysis", "boot_main"),
        n_boot=1000,
    )
    assert res1 == res2  # exact reproducibility under seeds.ir_analysis
    assert set(res1["fits"]) == {"R", "V"}

    abn_r = res1["fits"]["R"]["abnormal"]
    assert abn_r["a1_mean"]["auroc_mean"] > 0.90
    assert abn_r["a1_mean"]["above_chance"] is True
    assert abn_r["a1_mean"]["d129"]["shift"] == "raised"
    assert "carries abnormal signal above chance" in abn_r["a1_mean"]["wording"]
    assert "raised" in abn_r["a1_mean"]["wording"]
    assert (
        "within the seed spread" in P.d129_seed_spread([0.7, 0.72, 0.71, 0.69, 0.73], 0.71)["shift"]
    )
    assert P.d129_seed_spread([0.7, 0.7, 0.7, 0.7, 0.7], 0.7)["zero_seed_sd"] is True
    assert "D-255 §7.11 Linear Probe Summary" in P.format_report(res1)


def test_validate_checkpoints_refuses_d055_or_incomplete(tmp_path: Path) -> None:
    cfg = load_cfg("A1", "main", False)
    (tmp_path / "runs").mkdir()
    models = []
    for i, s in enumerate((1000, 2000, 3000, 4000, 5000)):
        tr = _fake_train_run(tmp_path, arm="A1", seed=s, stamp=f"0000{i}")
        models.append(
            {"arm": "A1", "seed": s, "train_run": tr.name, "checkpoint": "checkpoint-240"}
        )
    ckpts, _ = P.validate_checkpoints(cfg, tmp_path, models)
    assert set(ckpts) == {1000, 2000, 3000, 4000, 5000}

    with pytest.raises(P.ProbeError, match="D-055"):
        P.validate_checkpoints(cfg, tmp_path, [{**models[0], "is_d055": True}, *models[1:]])

    d055_tr = _fake_train_run(
        tmp_path, arm="A1", seed=1000, stamp="000999", merger_lr=1e-4, run_kind="D-055"
    )
    with pytest.raises(P.ProbeError, match="sensitivity"):
        P.validate_checkpoints(
            cfg, tmp_path, [{**models[0], "train_run": d055_tr.name}, *models[1:]]
        )

    # m-3: wrong arm/seed/phase/sched/lr or missing safetensors must refuse
    tr0 = tmp_path / "runs" / models[0]["train_run"]
    orig_meta = json.loads((tr0 / "train_meta.json").read_text("utf-8"))
    for bad_patch in (
        {"arm": "Bt"},
        {"seed": True},
        {"phase": "pilot"},
        {"sched": "linear"},
        {"lr": 1e-4},
    ):
        (tr0 / "train_meta.json").write_text(
            json.dumps({**orig_meta, **bad_patch}) + "\n", encoding="utf-8"
        )
        with pytest.raises(P.ProbeError, match="metadata does not match"):
            P.validate_checkpoints(cfg, tmp_path, models)
    (tr0 / "train_meta.json").write_text(json.dumps(orig_meta) + "\n", encoding="utf-8")

    st_file = tr0 / "checkpoints" / "checkpoint-240" / "adapter_model.safetensors"
    st_file.unlink()
    with pytest.raises(P.ProbeError, match=r"adapter_model\.safetensors"):
        P.validate_checkpoints(cfg, tmp_path, models)
    st_file.write_bytes(b"")


def test_probe_evaluate_skips_sparse_v_without_aborting_r_and_effusion_config() -> None:
    """PR 3/4 m-2 & Opus m-4/n-4: sparse validation labels skip V without discarding R,
    _effusion_min_positives enforces D-262 finality on analysis.final.ir_candidates, and
    _probe_wording uses grammatical 'within the seed spread' phrasing."""
    from vlsft.config import Leaf, NotFinalError

    cfg = load_cfg("A1", "main", False)
    assert P._effusion_min_positives(cfg) == 30
    assert "analysis.final.ir_candidates" in cfg.keys_read
    leaf = cfg.leaf("analysis.final.ir_candidates")
    assert leaf is not None and leaf.is_final and leaf.decision == "D-285"
    cfg.entries[leaf.key] = Leaf(
        **{**leaf.as_dict(), "key": leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(NotFinalError, match=r"analysis\.final\.ir_candidates"):
        P._effusion_min_positives(cfg)
    cfg.entries[leaf.key] = Leaf(
        **{
            **leaf.as_dict(),
            "key": leaf.key,
            "value": {**leaf.value, "effusion_min_positives": 15},
            "status": "decided",
            "decision": "D-999",
        }
    )
    assert P._effusion_min_positives(cfg) == 15
    assert (
        "the change in linear signal vs the base merger is within the seed spread"
        in P._probe_wording("abnormal", [0.6, 0.8], "within the seed spread")
    )

    rng = np.random.default_rng(7)
    splits = (["R"] * 60) + (["V"] * 30) + (["T20"] * 20) + (["T10"] * 20)
    n = len(splits)
    cases = []
    split_rows = []
    y_abn = np.zeros(n, dtype=bool)
    for i, sl in enumerate(splits):
        abn = (i % 2) == 1
        y_abn[i] = abn
        # V has no "opacity" positives at all, whereas R and T have both classes!
        mesh = (
            "Cardiomegaly; Pulmonary Atelectasis"
            if (sl == "V" and abn)
            else ("Cardiomegaly; Pulmonary Atelectasis; Opacity" if abn else "normal")
        )
        cases.append(_fake_case(i + 1, label_normal=not abn, mesh=mesh))
        split_rows.append({"uid": str(i + 1), "slice": sl, "group_id": str((i // 2) + 1)})

    ds = P.build_probe_dataset(cases, split_rows, min_effusion=P._effusion_min_positives(cfg))
    sig = np.where(y_abn, 1.5, -1.5).astype(np.float32)
    feats: dict[str, np.ndarray] = {
        "raw_vit": rng.normal(0, 1.0, (n, 4)).astype(np.float32),
        "base_merger": rng.normal(0, 1.0, (n, 4)).astype(np.float32),
    }
    for s in (1000, 2000, 3000, 4000, 5000):
        feats[f"a1_s{s}"] = np.column_stack([sig, np.zeros((n, 3))]) + rng.normal(
            0, 0.5, (n, 4)
        ).astype(np.float32)
    res = P.evaluate_probes(
        feats,
        ds,
        seeds_list=[1000, 2000, 3000, 4000, 5000],
        cv_seed=7,
        boot_rng=np.random.default_rng(11),
        n_boot=1000,
    )
    assert res["min_effusion_test_positives"] == 15
    assert "a1_mean" in res["fits"]["R"]["opacity"]
    assert "skipped" in res["fits"]["V"]["opacity"]
    summary_txt = P.format_report(res)
    assert "| opacity | — | — | — | — | skipped |" in summary_txt
    with pytest.raises(P.ProbeError, match="only one class"):
        P.evaluate_probes(
            feats,
            ds,
            seeds_list=[1000, 2000, 3000, 4000, 5000],
            cv_seed=7,
            boot_rng=np.random.default_rng(11),
            n_boot=1000,
            fit_splits=("V",),
        )


def test_probe_main_installs_stop_signal_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR 3 review m-1: probe CLI installs SIGTERM/SIGHUP handlers turning stop into interrupt."""
    import signal

    from vlsft import train as T

    installed: dict[int, Any] = {}

    def fake_signal(sig: int, handler: Any) -> Any:
        installed[sig] = handler
        return handler

    monkeypatch.setattr(signal, "signal", fake_signal)
    monkeypatch.setattr(T, "require_one_gpu", lambda: None)
    monkeypatch.setattr(T, "load_cfg", lambda *_a: SimpleNamespace(get=lambda _k: str(tmp_path)))
    monkeypatch.setattr(P, "probe_job", lambda *_a, **_k: tmp_path / "analysis" / "main-probe-x")

    assert P.main(["--v-from", "v1", "--f6-tag", _F6]) == 0
    assert signal.SIGTERM in installed
    with pytest.raises(KeyboardInterrupt, match="signal"):
        installed[signal.SIGTERM](signal.SIGTERM, None)


def test_nll_main_propagates_d055_merger_lr_and_atomic_grid_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet m-3 & n-1: nll.main propagates D-055 merger.lr (distinct cfg6 + run_kind/merger_lr
    in metadata) and write_grid_csv writes atomically via temp file without overwriting."""
    from vlsft import model as M
    from vlsft import train as T

    (tmp_path / "runs").mkdir()
    d055_dir = _fake_train_run(
        tmp_path,
        arm="A1",
        seed=1000,
        stamp="000777",
        merger_lr=1e-4,
        run_kind="pre-registered sensitivity (D-055)",
    )
    head_dir = _fake_train_run(tmp_path, arm="A1", seed=1000, stamp="000778", merger_lr=1e-5)

    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(T, "require_one_gpu", lambda: None)
    monkeypatch.setattr(
        M,
        "load_cases",
        lambda _cfg, _root, slices: ({s: [_fake_case(101)] for s in slices}, {"s": "0" * 64}),
    )

    def fake_nll_job(cfg, _root, **kw):
        captured.append(
            {
                "merger_lr_cfg": cfg.get("merger.lr"),
                "cfg6": cfg.cfg6(),
                "run_kind": kw.get("run_kind"),
                "merger_lr": kw.get("merger_lr"),
            }
        )
        out = tmp_path / "runs" / f"main-nll-fake-{len(captured)}"
        out.mkdir()
        return out

    monkeypatch.setattr(nll, "nll_job", fake_nll_job)
    assert nll.main(["--train-run", str(d055_dir), "--slice", "V", "--condition", "no_image"]) == 0
    assert nll.main(["--train-run", str(head_dir), "--slice", "V", "--condition", "no_image"]) == 0
    assert captured[0]["merger_lr_cfg"] == pytest.approx(1e-4)
    assert captured[0]["run_kind"] == "pre-registered sensitivity (D-055)"
    assert captured[0]["merger_lr"] == pytest.approx(1e-4)
    assert captured[0]["cfg6"] != captured[1]["cfg6"]

    gpath = tmp_path / "grid.csv"
    nll.write_grid_csv(gpath, [["101", 1, 2, 28, 14]])
    assert gpath.is_file() and not (tmp_path / "grid.csv.tmp").exists()
    with pytest.raises(FileExistsError):
        nll.write_grid_csv(gpath, [["101", 1, 2, 28, 14]])


def test_push_results_allows_grid_csv_and_probe_outputs() -> None:
    text = (Path(__file__).resolve().parents[1] / "scripts" / "push_results.sh").read_text("utf-8")
    m = re.search(r"^ALLOW_EXACT=\((.*?)^\)$", text, re.DOTALL | re.MULTILINE)
    assert m is not None
    exact = {
        tok.strip("'\"")
        for line in m.group(1).splitlines()
        for tok in line.split("#", 1)[0].split()
    }
    assert "grid.csv" in exact
    assert "probe_result.json" in exact
    assert "probe_features.npz" not in exact  # large feature caches stay in features/


# ----- 3. train_env CPU end-to-end tests (CI & server) -----


@pytest.mark.train_env
def test_donor_generation_and_grid_csv_end_to_end_tiny_hf(tmp_path: Path, hf_assets) -> None:
    pytest.importorskip("pyarrow")
    torch = pytest.importorskip("torch")
    import conftest
    from fixtures import synth
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft.data import cohort, source
    from vlsft.train import job_config, train_job

    (tmp_path / "runs").mkdir(exist_ok=True)
    rows = [
        synth.row(
            uid,
            f"Finding {uid}: clear.",
            "No acute process." if uid % 2 == 0 else "Cardiomegaly present.",
            MeSH="normal" if uid % 2 == 0 else "Cardiomegaly",
        )
        for uid in range(1, 11)
    ]
    sums = synth.write_shards(rows, tmp_path / "shards")
    cases = cohort.build_cohort(source.load_rows(tmp_path / "shards", sums)).cases

    cfg = load_cfg("A1", "main", False)
    override(cfg, "train.per_device_batch", 2, "tiny CPU test")
    override(cfg, "train.num_workers", 0, "tiny CPU test")
    model_dir = hf_assets(conftest.TINY)
    folder, _, _ = train_job(
        cfg,
        tmp_path,
        "A1",
        1000,
        phase="main",
        stage="train",
        variant="tiny",
        model_dir=model_dir,
        train_cases=cases[:4],
        eval_cases=cases[4:6],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": 2, "save_steps": 2, "max_steps": 2},
        report_to=[],
        device="cpu",
        dtype=torch.float32,
    )
    jcfg, root, arm, seed, meta = job_config(folder)
    override(jcfg, "generation.max_new_tokens", 6, "tiny CPU test")
    model, info = M.load_trained(
        model_dir, folder / "checkpoints" / "checkpoint-2", jcfg, torch.float32, "cpu"
    )
    proc = M.load_processor(model_dir, jcfg)
    t_cases = cases[6:10]  # 2 normal (uids 8, 10), 2 abnormal (uids 7, 9)
    pool = {str(c.uid): c for c in t_cases}
    donor_of = {"7": "8", "8": "7", "9": "10", "10": "9"}
    gen_folder, gen_rows = G.gen_job(
        jcfg,
        root,
        arm=arm,
        seed=seed,
        phase=meta["phase"],
        model=model,
        proc=proc,
        cases=t_cases,
        slice_="T",
        condition="opposite_label",
        variant="mism-opp-c2",
        inputs={"synthetic": "0" * 64},
        parent_run=folder.name,
        checkpoint="checkpoint-2",
        device="cpu",
        extra=info,
        donor_of=donor_of,
        donor_pool=pool,
        donor_map_sha="a" * 64,
    )
    assert runs.read_status(gen_folder) == runs.DONE
    assert (gen_folder / "grid.csv").is_file()
    with (gen_folder / "grid.csv").open(encoding="utf-8") as fh:
        grid_lines = list(csv.reader(fh))
    assert len(grid_lines) == 5 and grid_lines[0] == list(nll.GRID_HEADER)
    assert all(int(r[4]) > 0 for r in grid_lines[1:])
    back = list(schema.read_generations(gen_folder / "generations.jsonl"))
    assert len(back) == len(gen_rows) == 4
    assert all(
        r["input_condition"] == "donor" and r["donor_pass"] == "opposite_label" for r in back
    )


@pytest.mark.train_env
def test_probe_job_end_to_end_tiny_hf_and_final_keys(tmp_path: Path, hf_assets) -> None:
    pytest.importorskip("pyarrow")
    torch = pytest.importorskip("torch")
    import conftest
    from fixtures import synth
    from vlsft import config as C
    from vlsft.data import source
    from vlsft.train import train_job

    for d in ("runs", "analysis", "data/processed/split-v1"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    # Create 40 synthetic cases across R (20), V (10), T20 (6), T10 (4) with paired D-037 groups
    raw_rows = []
    split_csv_rows = []
    for i in range(40):
        uid = i + 1
        abn = i % 2 == 1
        sl = "R" if i < 20 else ("V" if i < 30 else ("T20" if i < 36 else "T10"))
        imp = "Cardiomegaly and atelectasis." if abn else "No acute process."
        mesh = "Cardiomegaly; Pulmonary Atelectasis; Opacity" if abn else "normal"
        raw_rows.append(synth.row(uid, f"Finding {uid}.", imp, MeSH=mesh))
        split_csv_rows.append([uid, sl, 100 + (i // 2)])

    split_dir = tmp_path / "data" / "processed" / "split-v1"
    with (split_dir / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["uid", "slice", "group_id"])
        w.writerows(split_csv_rows)
    # Match M.load_cases SHA check by hashing SHA256SUMS? Use frozen mock or write SHA256SUMS!
    # Easiest: write shards and point cfg at them + compute frozen SHA256SUMS via frozen helper.
    sums = synth.write_shards(raw_rows, tmp_path / "data" / "open-i-test")
    from vlsft.frozen import sha256_file

    sum_text = f"{sha256_file(split_dir / 'split.csv')}  split.csv\n"
    (split_dir / "SHA256SUMS").write_text(sum_text, encoding="utf-8")
    import hashlib

    split_sha = hashlib.sha256(sum_text.encode("utf-8")).hexdigest()

    cfg = load_cfg("A1", "main", False)
    C.override(cfg, "data.source.local_dir", "data/open-i-test", "tiny probe test")
    C.override(cfg, "data.source.shard_sha256", sums, "tiny probe test")
    C.override(
        cfg, "frozen.split", {"name": "split", "version": 1, "sha256": split_sha}, "tiny test"
    )
    C.override(cfg, "train.per_device_batch", 2, "tiny probe test")
    C.override(cfg, "train.num_workers", 0, "tiny probe test")

    model_dir = hf_assets(conftest.TINY)
    all_cases = sorted(
        __import__("vlsft.data.cohort", fromlist=["build_cohort"])
        .build_cohort(source.load_rows(tmp_path / "data" / "open-i-test", sums))
        .cases,
        key=lambda c: c.uid,
    )
    tr_folder, _, _ = train_job(
        cfg,
        tmp_path,
        "A1",
        1000,
        phase="main",
        stage="train",
        variant="tiny",
        model_dir=model_dir,
        train_cases=all_cases[:4],
        eval_cases=all_cases[4:6],
        inputs={"synthetic": "0" * 64},
        plan={"steps_per_epoch": 2, "save_steps": 2, "max_steps": 2},
        report_to=[],
        device="cpu",
        dtype=torch.float32,
    )

    # Expose 5 seed model entries (clone tiny checkpoint-2 into distinct seed folders on CPU)
    import shutil

    base_meta = json.loads((tr_folder / "train_meta.json").read_text("utf-8"))
    seed_models = []
    for s in (1000, 2000, 3000, 4000, 5000):
        if s == 1000:
            s_dir = tr_folder
        else:
            s_rid = tr_folder.name.replace("-s1000-", f"-s{s}-")
            s_dir = tmp_path / "runs" / s_rid
            (s_dir / "checkpoints").mkdir(parents=True)
            shutil.copytree(
                tr_folder / "checkpoints" / "checkpoint-2", s_dir / "checkpoints" / "checkpoint-2"
            )
            (s_dir / "train_meta.json").write_text(
                json.dumps({**base_meta, "run_id": s_rid, "seed": s}, indent=2) + "\n",
                encoding="utf-8",
            )
            runs.set_status(s_dir, runs.DONE)
        seed_models.append(
            {"arm": "A1", "seed": s, "train_run": s_dir.name, "checkpoint": "checkpoint-2"}
        )
    v_dir = tmp_path / "analysis" / "main-mgenv-done"
    v_dir.mkdir()
    (v_dir / "main_gen_result.json").write_text(
        json.dumps({"stage": "V", "models": seed_models}),
        encoding="utf-8",
    )
    runs.set_status(v_dir, runs.DONE)

    probe_cfg = load_cfg("A1", "main", False)
    C.override(probe_cfg, "data.source.local_dir", "data/open-i-test", "tiny probe test")
    C.override(probe_cfg, "data.source.shard_sha256", sums, "tiny probe test")
    C.override(
        probe_cfg, "frozen.split", {"name": "split", "version": 1, "sha256": split_sha}, "tiny test"
    )
    # Opus m-4 / D-285: analysis.final.ir_candidates is decided (D-285); candidate guard refuses
    ir_leaf = probe_cfg.leaf("analysis.final.ir_candidates")
    assert ir_leaf is not None and ir_leaf.is_final and ir_leaf.decision == "D-285"
    probe_cfg.entries[ir_leaf.key] = C.Leaf(
        **{**ir_leaf.as_dict(), "key": ir_leaf.key, "status": "candidate", "decision": None}
    )
    with pytest.raises(C.NotFinalError, match=r"analysis\.final\.ir_candidates"):
        P.probe_job(
            probe_cfg,
            tmp_path,
            v_from=v_dir.name,
            f6_tag=_F6,
            model_dir=model_dir,
            device="cpu",
            dtype=torch.float32,
            now=datetime(2026, 12, 1, 14, 0, 0, tzinfo=UTC),
        )
    probe_cfg.entries[ir_leaf.key] = ir_leaf
    out_dir = P.probe_job(
        probe_cfg,
        tmp_path,
        v_from=v_dir.name,
        f6_tag=_F6,
        model_dir=model_dir,
        device="cpu",
        dtype=torch.float32,
        now=datetime(2026, 12, 1, 14, 0, 0, tzinfo=UTC) + timedelta(seconds=1),
    )
    assert runs.read_status(out_dir) == runs.DONE
    assert (out_dir / "features" / "probe_features.npz").is_file()
    assert (out_dir / "grid.csv").is_file()
    assert (out_dir / "probe_result.json").is_file()
    assert (out_dir / "probe_summary.txt").is_file()
    res = json.loads((out_dir / "probe_result.json").read_text("utf-8"))
    assert res["ir_candidates_key"] == "analysis.final.ir_candidates"
    assert res["evaluated_labels"] == [
        "abnormal",
        "cardiomegaly",
        "pulmonary atelectasis",
        "opacity",
    ]
    assert "analysis.final.ir_candidates" in probe_cfg.keys_read
    assert all(probe_cfg.leaf(k) is None or probe_cfg.leaf(k).is_final for k in probe_cfg.keys_read)
