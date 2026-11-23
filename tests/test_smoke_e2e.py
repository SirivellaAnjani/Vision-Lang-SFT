"""The S-run script (scripts/smoke_e2e.py): plumbing only; synthetic shards + the tiny model.

The ``train_env`` tests train the pinned tiny Qwen2.5-VL on the CPU past one epoch for each arm,
save, reload and generate, then read the JSONL back through M0's schema reader.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")
pytest.importorskip("pyarrow")

import conftest
from fixtures import synth
from vlsft import runs, schema
from vlsft.config import load_config

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "smoke_e2e.py"
spec = importlib.util.spec_from_file_location("smoke_e2e", SCRIPT)
SM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SM)


class Cfg:
    """The repo config with the data keys pointed at synthetic shards (as test_prepare_data)."""

    def __init__(self, base: Any, overrides: dict[str, Any]) -> None:
        self._base = base
        self._over = overrides
        self.seed_uses = base.seed_uses

    def get(self, key: str) -> Any:
        return self._over[key] if key in self._over else self._base.get(key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def make_server(tmp_path: Path, arm: str, n: int = 12) -> tuple[Path, Cfg]:
    rows = [
        synth.row(uid, f"Finding {uid}: heart size normal, lungs clear.", f"Impression {uid}.")
        for uid in range(1, n + 1)
    ]
    sums = synth.write_shards(rows, tmp_path / "data" / "open-i-test")
    (tmp_path / "runs").mkdir()
    base = load_config(
        conftest.CONFIGS / "base.yaml",
        conftest.CONFIGS / "arms" / f"{arm}.yaml",
        stage="pilot",
        pilot=True,
    )
    cfg = Cfg(base, {"data.source.local_dir": "data/open-i-test", "data.source.shard_sha256": sums})
    return tmp_path, cfg


def test_sha_file_keeps_the_dotted_model_name() -> None:
    model_dir = Path("/data/DLproject/models/Qwen2.5-VL-3B-Instruct")
    assert SM.sha_file_of(model_dir) == model_dir.parent / "Qwen2.5-VL-3B-Instruct.sha256"


def test_load_cases_takes_only_r_slice_cases_when_a_split_is_given(tmp_path: Path) -> None:
    root, cfg = make_server(tmp_path, "Bt")
    split = tmp_path / "split.csv"
    with split.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid", "slice"])
        w.writerows([u, "R" if u % 2 else "T20"] for u in range(1, 13))
    local = root / cfg.get("data.source.local_dir")
    cases = SM.load_cases(local, cfg.get("data.source.shard_sha256"), 4, split)
    assert [c.uid for c in cases] == [1, 3, 5, 7]
    assert [c.uid for c in SM.load_cases(local, cfg.get("data.source.shard_sha256"), 3)] == [
        1,
        2,
        3,
    ]
    with pytest.raises(SystemExit, match="only 6 usable cases"):
        SM.load_cases(local, cfg.get("data.source.shard_sha256"), 7, split)


@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_rows_follow_the_arm_and_the_dataset_hands_out_fresh_copies(tmp_path, arm) -> None:
    root, cfg = make_server(tmp_path, arm)
    cases = SM.load_cases(root / "data/open-i-test", cfg.get("data.source.shard_sha256"), 3)
    rows = SM.make_rows(cases, arm)
    assert all(len(r["images"]) == (1 if arm == "A1" else 0) for r in rows)
    ds = SM.RowDataset(rows)
    first = ds[0]
    assert set(first) == {"prompt", "completion", "images"}
    first["prompt"] = "rewritten by a collator"
    first["completion"][0]["content"] = "changed"
    assert ds[0]["prompt"] == rows[0]["prompt"]
    assert ds[0]["completion"][0]["content"] == "Impression 1."


@pytest.mark.train_env
def test_main_refuses_without_exactly_one_gpu() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available() and torch.cuda.device_count() == 1:
        pytest.skip("one GPU visible: main would run")
    with pytest.raises(SystemExit, match="exactly one visible GPU"):
        SM.main(["--arm", "Bt"])


@pytest.mark.train_env
@pytest.mark.parametrize("arm", ["Bt", "A1"])
def test_s_run_end_to_end_on_the_tiny_model(tmp_path: Path, hf_assets, arm: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    model_dir = hf_assets(conftest.TINY)
    root, cfg = make_server(tmp_path, arm)
    cases = SM.load_cases(root / "data/open-i-test", cfg.get("data.source.shard_sha256"), 8)
    steps, n_gen = 6, 2  # batch 2 over 8 rows = 4 steps per epoch, so this runs past one epoch
    s = SM.run_arm(
        cfg,
        root,
        arm,
        model_dir,
        cases,
        steps=steps,
        batch=2,
        n_gen=n_gen,
        cases_note="synthetic",
        device="cpu",
        dtype=torch.float32,
    )
    assert s["PLUMBING_NOT_A_RESULT"] is True
    assert s["attn"] == "sdpa"
    assert s["trainable_params"] > 0 and s["trainable_on_vision"] == 0
    assert s["loss_finite"]
    assert s["reload_same_tokens"] == f"{n_gen}/{n_gen}"

    train = root / "runs" / s["run_ids"]["train"]
    gen = root / "runs" / s["run_ids"]["gen"]
    assert train.name.startswith(f"xsrun-train-{arm}-s8000-smoke-")
    assert runs.read_status(train) == runs.DONE and runs.read_status(gen) == runs.DONE
    assert (
        (train / "s_run_summary.txt")
        .read_text(encoding="utf-8")
        .startswith("S-run: PLUMBING, NOT A RESULT")
    )
    assert len((train / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == steps
    adapter_cfg = json.loads((train / SM.CHECKPOINT / "adapter_config.json").read_text("utf-8"))
    assert adapter_cfg["target_modules"] == SM.LORA_TARGETS
    assert (adapter_cfg["r"], adapter_cfg["lora_alpha"]) == (16, 32)
    meta = json.loads((gen / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["parent_run"] == train.name and meta["checkpoint"] == SM.CHECKPOINT

    got = list(schema.read_generations(gen / "generations.jsonl"))
    assert [g["case_id"] for g in got] == [str(c.uid) for c in cases[:n_gen]]
    condition = "real" if arm == "A1" else "no_image"
    for g in got:
        assert g["input_condition"] == condition and g["parent_run"] == train.name
        assert (g["frontal_image_id"] is not None) == (arm == "A1")
        assert g["decoding"]["repetition_penalty"] == 1.0 and g["decoding"]["do_sample"] is False
        assert g["n_new_tokens"] <= SM.DECODING["max_new_tokens"]
    assert s["outputs_after_reload"] == [g["output"] for g in got]


@pytest.mark.train_env
def test_a_failure_marks_the_train_folder_failed(tmp_path: Path, hf_assets) -> None:
    torch = pytest.importorskip("torch")
    model_dir = hf_assets(conftest.TINY)
    root, cfg = make_server(tmp_path, "Bt")
    cases = SM.load_cases(root / "data/open-i-test", cfg.get("data.source.shard_sha256"), 2)
    with pytest.raises((OSError, ValueError)):  # a missing model folder (HFValidationError)
        SM.run_arm(
            cfg,
            root,
            "Bt",
            model_dir / "missing",
            cases,
            steps=1,
            batch=1,
            n_gen=1,
            cases_note="synthetic",
            device="cpu",
            dtype=torch.float32,
        )
    (folder,) = (root / "runs").iterdir()
    assert runs.read_status(folder).startswith("failed: ")
    assert (folder / "s_run_summary.txt").is_file()
