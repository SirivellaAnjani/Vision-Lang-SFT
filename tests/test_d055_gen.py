"""D-055 pre-T generation support in ``vlsft.generate`` (D-281, analysis plan §14b, §17.1 l.578)."""

from __future__ import annotations

import itertools
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from vlsft import aft as A
from vlsft import manifest, runs, schema
from vlsft.config import override
from vlsft.train import load_cfg

_BASE_NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
_CALL_SEQ = itertools.count()


def _fake_train_folder(
    root: Path,
    *,
    arm: str = "A1",
    phase: str = "main",
    stage: str | None = None,
    seed: int = 1000,
    merger_lr: Any = 1e-4,
    run_kind: Any = "pre-registered sensitivity (D-055)",
    variant: str = "lr2e-4-mlr1e-4",
    include_resolved_mlr: bool = True,
    meta_merger_lr: Any = ...,
    now: datetime | None = None,
) -> tuple[Path, dict[str, Any]]:
    cfg_stage = phase if stage is None else stage
    cfg = load_cfg(arm, cfg_stage, False)
    if (
        isinstance(merger_lr, int | float)
        and not isinstance(merger_lr, bool)
        and merger_lr > 0
        and merger_lr != cfg.peek("merger.lr")
    ):
        override(cfg, "merger.lr", float(merger_lr), "--merger-lr (D-055 sensitivity run)")
    stamp = now if now is not None else _BASE_NOW + timedelta(seconds=next(_CALL_SEQ))
    run_id = runs.build_run_id(
        phase=phase, stage="train", arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6(), now=stamp
    )
    folder = root / "runs" / run_id
    folder.mkdir(parents=True)
    resolved = cfg.to_nested()
    if not include_resolved_mlr:
        resolved["merger"].pop("lr")
    elif merger_lr != cfg.peek("merger.lr"):
        resolved["merger"]["lr"]["value"] = merger_lr
    (folder / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=True, allow_unicode=True), encoding="utf-8"
    )
    meta: dict[str, Any] = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "phase": phase,
        "variant": variant,
        "stage": cfg_stage,
        "pilot": False,
        "lr": cfg.peek("optim.lr"),
        "sched": cfg.peek("sched.type"),
    }
    if meta_merger_lr != "OMIT":
        meta["merger_lr"] = merger_lr if meta_merger_lr is ... else meta_merger_lr
    if run_kind is not None:
        meta["run_kind"] = run_kind
    (folder / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (folder / "checkpoints" / "checkpoint-240").mkdir(parents=True)
    return folder, meta


def test_resolve_train_run_overrides_d055_merger_lr_and_cfg6(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from vlsft import generate as G

    (tmp_path / "runs").mkdir()
    d055_dir, d055_meta = _fake_train_folder(tmp_path)
    headline_dir, headline_meta = _fake_train_folder(
        tmp_path,
        merger_lr=1e-5,
        run_kind=None,
        variant="lr2e-4",
    )

    cfg_headline = load_cfg("A1", "main", False)
    base_cfg6 = cfg_headline.cfg6()
    assert G.resolve_train_run(cfg_headline, headline_dir, headline_meta) == ("", None, 1e-5)
    assert cfg_headline.cfg6() == base_cfg6
    assert cfg_headline.leaf("merger.lr").note is None

    cfg_d055 = load_cfg("A1", "main", False)
    suffix, run_kind, actual_mlr = G.resolve_train_run(cfg_d055, d055_dir, d055_meta)
    assert suffix == "-mlr1e-4"
    assert run_kind == "pre-registered sensitivity (D-055)"
    assert actual_mlr == 1e-4
    assert cfg_d055.peek("merger.lr") == 1e-4
    assert "merger.lr" in cfg_d055.keys_read
    assert cfg_d055.leaf("merger.lr").is_final
    assert "was 1e-05" in cfg_d055.leaf("merger.lr").note
    assert cfg_d055.cfg6() != base_cfg6


def test_resolve_train_run_bt_a26_and_variant_token_handling(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from vlsft import generate as G

    (tmp_path / "runs").mkdir()
    bt_dir, bt_meta = _fake_train_folder(
        tmp_path, arm="Bt", merger_lr=None, run_kind=None, variant="lr2e-4"
    )
    cfg_bt = load_cfg("Bt", "main", False)
    assert G.resolve_train_run(cfg_bt, bt_dir, bt_meta) == ("", None, None)

    # Real A26 ablation metadata (merger.lr == 1e-5): must NOT append -mlr1e-5
    a26_dir, a26_meta = _fake_train_folder(
        tmp_path,
        arm="A1",
        phase=A.PHASE,
        stage="ablation",
        merger_lr=1e-5,
        run_kind=A.RUN_KIND,
        variant="aft-lr2e-4",
    )
    cfg_a26 = load_cfg("A1", "ablation", False)
    assert G.resolve_train_run(cfg_a26, a26_dir, a26_meta) == ("", A.RUN_KIND, 1e-5)

    # Explicit -mlr1e-5 token is preserved; prefix-collision -mlr1e-50 is NOT matched
    keep_dir, keep_meta = _fake_train_folder(
        tmp_path, arm="A1", merger_lr=1e-5, run_kind=None, variant="lr2e-4-mlr1e-5"
    )
    assert G.resolve_train_run(load_cfg("A1", "main", False), keep_dir, keep_meta) == (
        "-mlr1e-5",
        None,
        1e-5,
    )

    pref_dir, pref_meta = _fake_train_folder(
        tmp_path, arm="A1", merger_lr=1e-5, run_kind=None, variant="lr2e-4-mlr1e-50"
    )
    assert G.resolve_train_run(load_cfg("A1", "main", False), pref_dir, pref_meta) == (
        "",
        None,
        1e-5,
    )

    # Omitting merger_lr in train_meta.json falls back cleanly to config.resolved.yaml
    omit_dir, omit_meta = _fake_train_folder(tmp_path, merger_lr=1e-4, meta_merger_lr="OMIT")
    assert G.resolve_train_run(load_cfg("A1", "main", False), omit_dir, omit_meta) == (
        "-mlr1e-4",
        "pre-registered sensitivity (D-055)",
        1e-4,
    )


def test_resolve_train_run_refuses_mismatched_or_invalid_merger_lr(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from vlsft import generate as G

    (tmp_path / "runs").mkdir()
    bad_mismatch, meta_mismatch = _fake_train_folder(tmp_path, merger_lr=1e-4, meta_merger_lr=1e-5)
    with pytest.raises(SystemExit, match="differs"):
        G.resolve_train_run(load_cfg("A1", "main", False), bad_mismatch, meta_mismatch)

    bad_missing, meta_missing = _fake_train_folder(tmp_path, include_resolved_mlr=False)
    with pytest.raises(SystemExit, match="missing"):
        G.resolve_train_run(load_cfg("A1", "main", False), bad_missing, meta_missing)

    bt_bad, bt_meta = _fake_train_folder(tmp_path, arm="Bt", merger_lr=1e-4, variant="lr2e-4")
    with pytest.raises(SystemExit, match=r"merger\.train is false"):
        G.resolve_train_run(load_cfg("Bt", "main", False), bt_bad, bt_meta)

    a1_none, a1_none_meta = _fake_train_folder(tmp_path, arm="A1", merger_lr=None)
    with pytest.raises(SystemExit, match=r"when merger\.train is true"):
        G.resolve_train_run(load_cfg("A1", "main", False), a1_none, a1_none_meta)

    for bad in (-1e-4, 0.0, float("nan"), True, "bad-float"):
        bad_val, bad_meta = _fake_train_folder(tmp_path, merger_lr=bad, variant="lr2e-4-bad")
        with pytest.raises(SystemExit, match=r"invalid merger\.lr"):
            G.resolve_train_run(load_cfg("A1", "main", False), bad_val, bad_meta)

    bad_rk_dir, bad_rk_meta = _fake_train_folder(tmp_path, run_kind=123)
    with pytest.raises(SystemExit, match="invalid run_kind"):
        G.resolve_train_run(load_cfg("A1", "main", False), bad_rk_dir, bad_rk_meta)


def test_generate_main_d055_avoids_run_id_and_cfg6_collision_and_preserves_schema_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL")
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft import noimg_template as NT

    (tmp_path / "runs").mkdir()
    d055_dir, _ = _fake_train_folder(tmp_path)
    headline_dir, _ = _fake_train_folder(
        tmp_path,
        merger_lr=1e-5,
        run_kind=None,
        variant="lr2e-4",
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
    monkeypatch.setattr(
        M,
        "load_cases",
        lambda _cfg, _root, slices: (
            {
                s: [SimpleNamespace(uid=101, frontal_bytes_sha256="a" * 64, findings="clear.")]
                for s in slices
            },
            {"split/SHA256SUMS": "0" * 64},
        ),
    )
    monkeypatch.setattr(M, "load_trained", lambda *_a: (object(), {"merger_fix": "fix1"}))
    monkeypatch.setattr(M, "load_processor", lambda *_a: object())
    monkeypatch.setattr(G, "effective_generation_config", lambda _m, dec: dict(dec))
    monkeypatch.setattr(G, "noimg_checker", lambda *_a: lambda *_x: None)
    monkeypatch.setattr(G, "encode", lambda *_a: {"input_ids": [[1, 2]]})
    monkeypatch.setattr(
        M, "iter_rows", lambda cases, *_a, **_k: [{"case_id": c.uid} for c in cases]
    )
    monkeypatch.setattr(NT, "golden_input_hash", lambda: {"noimg_template/SHA256SUMS": "1" * 64})
    monkeypatch.setattr(
        G,
        "generate",
        lambda _m, _p, rows, *_a, **_k: [
            {
                "ids": [10, 11],
                "output": "No acute disease.",
                "hit_cap": False,
                "seconds": 0.1,
                "image_tokens": 4,
            }
            for _ in rows
        ],
    )
    # Identical UTC stamp for all gen runs: run_id and cfg6 must still differ!
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: "20261201-120000")

    head_out = tmp_path / "head.txt"
    d055_out = tmp_path / "d055.txt"
    d055_noimg_out = tmp_path / "d055_noimg.txt"

    for args, out_file in (
        ([str(headline_dir), "checkpoint-240", "real"], head_out),
        ([str(d055_dir), "checkpoint-240", "real"], d055_out),
        ([str(d055_dir), "checkpoint-600", "no_image"], d055_noimg_out),
    ):
        assert (
            G.main(
                [
                    "--train-run",
                    args[0],
                    "--checkpoint",
                    args[1],
                    "--slice",
                    "T20",
                    "--condition",
                    args[2],
                    "--out-file",
                    str(out_file),
                ]
            )
            == 0
        )

    head_folder = Path(head_out.read_text("utf-8").strip())
    d055_folder = Path(d055_out.read_text("utf-8").strip())
    d055_noimg_folder = Path(d055_noimg_out.read_text("utf-8").strip())

    assert head_folder.name != d055_folder.name
    assert len(d055_folder.name) <= runs.MAX_ID_LENGTH
    assert len(d055_noimg_folder.name) <= runs.MAX_ID_LENGTH
    assert "-img-c240-mlr1e-4-" in d055_folder.name
    assert "-noimg-c600-mlr1e-4-" in d055_noimg_folder.name
    assert "-mlr1e-4" not in head_folder.name
    assert head_folder.name.rsplit("-", 1)[-1] != d055_folder.name.rsplit("-", 1)[-1]

    d055_resolved = manifest.load_resolved(d055_folder)
    assert d055_resolved["merger.lr"]["value"] == 1e-4
    assert "was 1e-05" in d055_resolved["merger.lr"]["note"]
    assert manifest.diff_manifests(head_folder, d055_folder) == ["merger.lr"]
    assert "merger.lr" in json.loads((d055_folder / "keys_read.json").read_text("utf-8"))

    for folder in (d055_folder, d055_noimg_folder):
        meta = json.loads((folder / "run_meta.json").read_text("utf-8"))
        summ = json.loads((folder / "gen_summary.json").read_text("utf-8"))
        assert meta["run_kind"] == "pre-registered sensitivity (D-055)"
        assert meta["merger_lr"] == 1e-4
        assert summ["run_kind"] == "pre-registered sensitivity (D-055)"
        assert summ["merger_lr"] == 1e-4
        rows = list(schema.read_generations(folder / "generations.jsonl"))
        assert len(rows) == 1
        assert rows[0]["schema_version"] == 1
        assert set(rows[0]) == set(schema.GENERATION_FIELDS)
        assert rows[0]["run_id"] == folder.name

    head_meta = json.loads((head_folder / "run_meta.json").read_text("utf-8"))
    head_summ = json.loads((head_folder / "gen_summary.json").read_text("utf-8"))
    assert head_meta["run_kind"] is None and head_meta["merger_lr"] == 1e-5
    assert head_summ["run_kind"] is None and head_summ["merger_lr"] == 1e-5
