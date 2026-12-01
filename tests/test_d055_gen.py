"""D-055 pre-T generation support in ``vlsft.generate`` (D-281, analysis plan §14b, §17.1 l.578)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from vlsft import manifest, runs, schema
from vlsft.config import override
from vlsft.train import load_cfg


def _fake_train_folder(
    root: Path,
    *,
    arm: str = "A1",
    seed: int = 1000,
    merger_lr: float | None = 1e-4,
    run_kind: str | None = "pre-registered sensitivity (D-055)",
    variant: str = "lr2e-4-mlr1e-4",
    include_resolved_mlr: bool = True,
    meta_merger_lr: float | object | None = ...,
) -> tuple[Path, dict[str, Any]]:
    cfg = load_cfg(arm, "main", False)
    if merger_lr is not None and merger_lr != cfg.peek("merger.lr"):
        override(cfg, "merger.lr", merger_lr, "--merger-lr (D-055 sensitivity run)")
    run_id = runs.build_run_id(
        phase="main", stage="train", arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
    )
    folder = root / "runs" / run_id
    folder.mkdir(parents=True)
    resolved = cfg.to_nested()
    if not include_resolved_mlr:
        resolved["merger"].pop("lr")
    (folder / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=True, allow_unicode=True), encoding="utf-8"
    )
    meta: dict[str, Any] = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "phase": "main",
        "variant": variant,
        "stage": "main",
        "pilot": False,
        "lr": cfg.peek("optim.lr"),
        "merger_lr": merger_lr if meta_merger_lr is ... else meta_merger_lr,
        "sched": cfg.peek("sched.type"),
    }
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


def test_resolve_train_run_bt_and_a26_keep_empty_mlr_suffix(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from vlsft import generate as G

    (tmp_path / "runs").mkdir()
    bt_dir, bt_meta = _fake_train_folder(
        tmp_path, arm="Bt", merger_lr=None, run_kind=None, variant="lr2e-4"
    )
    cfg_bt = load_cfg("Bt", "main", False)
    assert G.resolve_train_run(cfg_bt, bt_dir, bt_meta) == ("", None, None)

    # A26 sets run_kind="A26" with default merger.lr=1e-5: must NOT append -mlr1e-5
    a26_dir, a26_meta = _fake_train_folder(
        tmp_path, arm="A1", merger_lr=1e-5, run_kind="A26", variant="aft-lr2e-4"
    )
    cfg_a26 = load_cfg("A1", "main", False)
    assert G.resolve_train_run(cfg_a26, a26_dir, a26_meta) == ("", "A26", 1e-5)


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

    bt_bad, bt_meta = _fake_train_folder(tmp_path, arm="Bt", merger_lr=None, variant="lr2e-4")
    # Force an invalid override attempt on Bt where merger.train is False
    resolved = yaml.safe_load((bt_bad / "config.resolved.yaml").read_text("utf-8"))
    resolved["merger"]["lr"]["value"] = 1e-4
    (bt_bad / "config.resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    bt_meta["merger_lr"] = 1e-4
    with pytest.raises(SystemExit, match=r"merger\.train is false"):
        G.resolve_train_run(load_cfg("Bt", "main", False), bt_bad, bt_meta)

    bad_val, bad_meta = _fake_train_folder(tmp_path, merger_lr=-1e-4, variant="lr2e-4-bad")
    with pytest.raises(SystemExit, match=r"invalid merger\.lr"):
        G.resolve_train_run(load_cfg("A1", "main", False), bad_val, bad_meta)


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
    # Identical UTC stamp for both runs: run_id and cfg6 must still differ!
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: "20261201-120000")

    head_out = tmp_path / "head.txt"
    d055_out = tmp_path / "d055.txt"
    d055_noimg_out = tmp_path / "d055_noimg.txt"

    assert (
        G.main(
            [
                "--train-run",
                str(headline_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "real",
                "--out-file",
                str(head_out),
            ]
        )
        == 0
    )
    assert (
        G.main(
            [
                "--train-run",
                str(d055_dir),
                "--checkpoint",
                "checkpoint-240",
                "--slice",
                "T20",
                "--condition",
                "real",
                "--out-file",
                str(d055_out),
            ]
        )
        == 0
    )
    assert (
        G.main(
            [
                "--train-run",
                str(d055_dir),
                "--checkpoint",
                "checkpoint-600",
                "--slice",
                "T20",
                "--condition",
                "no_image",
                "--out-file",
                str(d055_noimg_out),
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

    d055_meta = json.loads((d055_folder / "run_meta.json").read_text("utf-8"))
    d055_summ = json.loads((d055_folder / "gen_summary.json").read_text("utf-8"))
    assert d055_meta["run_kind"] == "pre-registered sensitivity (D-055)"
    assert d055_meta["merger_lr"] == 1e-4
    assert d055_summ["run_kind"] == "pre-registered sensitivity (D-055)"
    assert d055_summ["merger_lr"] == 1e-4

    head_meta = json.loads((head_folder / "run_meta.json").read_text("utf-8"))
    head_summ = json.loads((head_folder / "gen_summary.json").read_text("utf-8"))
    assert head_meta["run_kind"] is None and head_meta["merger_lr"] == 1e-5
    assert head_summ["run_kind"] is None and head_summ["merger_lr"] == 1e-5

    rows = list(schema.read_generations(d055_folder / "generations.jsonl"))
    assert len(rows) == 1
    assert rows[0]["schema_version"] == 1
    assert set(rows[0]) == set(schema.GENERATION_FIELDS)
    assert rows[0]["run_id"] == d055_folder.name
