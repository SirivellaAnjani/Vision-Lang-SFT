"""T-MODELS-1, T-JOB-1 and the refcheck/batchcheck reports (M5 spec §2.4, §3.7-3.9, §6)."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from _score_helpers import REPO, judge_text
from vlsft_score import cache as cache_mod
from vlsft_score import job, models, modes
from vlsft_score.green_parse import DEFAULT_NONE_PATTERNS

from vlsft.config import load_config
from vlsft.frozen import HashMismatchError, write_model_sha256
from vlsft.runs import RunIdError, read_status

NOW = datetime(2026, 11, 23, 12, 0, 0, tzinfo=UTC)


# -------------------------------------------------------------------------------- T-MODELS-1


def model_dir(tmp_path: Path, name: str) -> tuple[Path, Path]:
    d = tmp_path / name
    (d / "sub").mkdir(parents=True)
    (d / "weights.bin").write_bytes(b"\x00\x01")
    (d / "sub" / "config.json").write_text("{}", encoding="utf-8")
    sha = tmp_path / f"{name}.sha256"
    write_model_sha256(d, sha)
    return d, sha


def test_sha_mismatch_stops_before_scoring(tmp_path: Path) -> None:
    green = model_dir(tmp_path, "GREEN")
    scorers = model_dir(tmp_path, "scorers-v1")
    models.verify_before([green, scorers])
    (scorers[0] / "weights.bin").write_bytes(b"\x00\x02")
    with pytest.raises(HashMismatchError):
        models.verify_before([green, scorers])


def test_new_or_changed_file_after_scoring_fails(tmp_path: Path) -> None:
    d, _ = model_dir(tmp_path, "scorers-v1")
    before = models.snapshot(d)
    models.check_unchanged(d, before)
    (d / "sub" / "x.lock").write_text("", encoding="utf-8")
    with pytest.raises(models.ModelsChangedError, match=r"x\.lock"):
        models.check_unchanged(d, before)
    (d / "sub" / "x.lock").unlink()
    (d / "weights.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(models.ModelsChangedError, match="weights"):
        models.check_unchanged(d, before)


# ------------------------------------------------------------------------------------ T-JOB-1


def test_score_run_ids() -> None:
    rid = job.score_run_id(
        phase="pilot", arms=["A1", "Bt"], seed=None, variant="all", cfg6="abcdef", now=NOW
    )
    assert rid == "pilot-score-A1Bt-s0-all-20261123-120000-abcdef"
    one = job.score_run_id(
        phase="main", arms=["Bt"], seed=1000, variant="pairs-swap", cfg6="abcdef", now=NOW
    )
    assert one.startswith("main-score-Bt-s1000-pairs-swap-")
    with pytest.raises(RunIdError, match="64"):
        job.score_run_id(
            phase="pilot",
            arms=["A1", "Bt"],
            seed=None,
            variant="pairs-" + "x" * 30,
            cfg6="abcdef",
            now=NOW,
        )


def test_job_folder_is_fail_if_exists_and_status_ends(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    with job.run_job(runs, "pilot-score-A1Bt-s0-all-x") as folder:
        assert read_status(folder) == "running"
    assert read_status(folder) == "done"
    with pytest.raises(FileExistsError), job.run_job(runs, "pilot-score-A1Bt-s0-all-x"):
        pass

    with pytest.raises(ValueError, match="boom"), job.run_job(runs, "pilot-score-y") as f2:
        raise ValueError("boom\nsecond line")
    assert read_status(f2) == "failed: ValueError: boom"


def test_manifest_records_parents_inputs_and_caches(tmp_path: Path) -> None:
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="pilot",
        pilot=True,
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    gen = tmp_path / "generations.jsonl"
    gen.write_text("{}\n", encoding="utf-8")
    cache = tmp_path / "pair_cache.jsonl"
    cache.write_text("{}\n", encoding="utf-8")
    with job.run_job(runs, "pilot-score-A1Bt-s0-all-x") as folder:
        job.write_score_manifest(
            folder,
            cfg,
            run_id=folder.name,
            repo=REPO,
            inputs={"gen/A1/generations.jsonl": gen},
            parent_runs=["run-b", "run-a"],
            caches_read=[(cache, "f" * 64)],
            extra={"mode": "gen"},
        )
    meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["parent_run"] == "run-a,run-b"
    sums = (folder / "inputs.sha256").read_text(encoding="utf-8")
    assert "gen/A1/generations.jsonl" in sums and "cache_from/" in sums
    score_inputs = json.loads((folder / "score_inputs.json").read_text(encoding="utf-8"))
    assert score_inputs["parent_runs"] == ["run-a", "run-b"]
    assert score_inputs["caches_read"][0]["sha256"] == "f" * 64
    assert score_inputs["mode"] == "gen"


def test_visible_devices_set_before_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert job.set_visible_devices("cuda:1") == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.setitem(sys.modules, "torch", object())
    with pytest.raises(job.JobError, match="torch"):
        job.set_visible_devices("cuda:0")
    with pytest.raises(ValueError, match="device"):
        monkeypatch.delitem(sys.modules, "torch")
        job.set_visible_devices("gpu0")


# ------------------------------------------------------------------- refcheck / batchcheck


def test_refcheck_report() -> None:
    refs = ["No acute  disease.", "XXXX", "Effusion left."]
    anns = [
        {"entities": {}},
        None,
        {
            "entities": {
                "1": {"tokens": "effusion", "label": "OBS-DP", "relations": [["located_at", "2"]]},
                "2": {"tokens": "left", "label": "ANAT-DP", "relations": []},
            }
        },
    ]
    rep = modes.refcheck_report(refs, anns, ratescore_zero=[True, True, False])
    assert rep["n"] == 3
    assert rep["normalize_changed"] == 1
    assert rep["strip_changed"] == 1 and rep["empty_after_strip"] == 1
    assert rep["radgraph_zero_entity_share"] == pytest.approx(2 / 3)
    assert rep["ratescore_zero_share"] == pytest.approx(2 / 3)
    assert rep["no_relation_share"] == pytest.approx(2 / 3)
    assert rep["partial_units_k"]["counts"] == {"0": 2, "2": 1}


def test_batchcheck_order_is_a_seeded_permutation() -> None:
    a = modes.batchcheck_order(10, np.random.default_rng(7008))
    b = modes.batchcheck_order(10, np.random.default_rng(7008))
    assert a == b and sorted(a) == list(range(10))


def test_batchcheck_report() -> None:
    t0 = judge_text(sig=(1, 0, 0, 0, 0, 0), matched=1)
    t1 = judge_text(sig=(2, 0, 0, 0, 0, 0), matched=1)
    t_bad = judge_text(sig_body="garbled", matched=1)
    passes = {"B1a": [t0, t0, t1, t1], "B1b": [t0, t0, t1, t1], "B8-in": [t0, t1, t1, t_bad]}
    arms = ["A1", "A1", "Bt", "Bt"]
    rep = modes.batchcheck_report(passes, arms, DEFAULT_NONE_PATTERNS)
    assert rep["B1b"]["identical_text_share"] == 1.0
    assert rep["B1b"]["sig_flip_rate"] == 0.0
    b8 = rep["B8-in"]
    assert b8["identical_text_share"] == 0.5
    assert b8["sig_flip_rate"] == pytest.approx(1 / 3)  # 3 pairs parse in both; 1 flips
    assert b8["sig_flip_distribution"] == {"1": 1}
    assert b8["per_category_flip_rate"]["a"] == pytest.approx(1 / 3)
    assert b8["parse_failure_rate"]["sig"] == 0.25
    assert rep["arm_mean_delta"]["B1a"] == pytest.approx(1 - 2)
    assert rep["arm_mean_delta"]["B8-in"] == pytest.approx(1.5 - 2)


def _score_entry():
    import importlib.util

    spec = importlib.util.spec_from_file_location("score_entry", REPO / "score" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_implemented_values_match_the_config_and_fail_loud() -> None:  # S4 F-3, F-5
    entry = _score_entry()
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    )
    entry._check_implemented(cfg)

    class Flipped:
        def get(self, key):
            return True if key == "scoring.too_short.as_missing" else cfg.get(key)

        def peek(self, key):
            return self.get(key)

    with pytest.raises(NotImplementedError, match="as_missing"):
        entry._check_implemented(Flipped())


def test_parallel_cards_implemented_accepts_bools_and_rejects_non_bools() -> None:
    entry = _score_entry()
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )

    class Custom:
        def __init__(self, val):
            self.val = val

        def get(self, key):
            return self.val if key == "scoring.parallel_cards" else cfg.get(key)

        def peek(self, key):
            return self.get(key)

    entry._check_implemented(Custom(False))
    entry._check_implemented(Custom(True))
    for bad in (1, 0, "yes"):
        with pytest.raises(NotImplementedError, match="parallel_cards"):
            entry._check_implemented(Custom(bad))


def test_only_done_inputs_are_read(tmp_path: Path) -> None:  # S4 F-2
    entry = _score_entry()
    (tmp_path / "STATUS").write_text("running\n", encoding="utf-8")
    with pytest.raises(job.JobError, match="running"):
        entry._require_done(tmp_path)
    (tmp_path / "STATUS").write_text("done\n", encoding="utf-8")
    entry._require_done(tmp_path)


def test_refcheck_keeps_radgraph_numbers_when_ratescore_cannot_run() -> None:
    """P2 warm-up 2026-11-27: RaTEScore failed to import; refcheck reports it instead of dying."""
    entry = _score_entry()
    scored = ["No effusion.", "", "Normal heart."]

    def broken(_name, _refs, _hyps):
        raise ValueError("numpy.dtype size changed")

    zero, err = entry.ratescore_zero(scored, broken)
    assert zero is None and err.startswith("ValueError: numpy.dtype size changed")

    def works(name, refs, hyps):
        assert name == "ratescore" and refs == hyps == ["No effusion.", "Normal heart."]
        return [0.0, 0.7]

    assert entry.ratescore_zero(scored, works) == ([True, True, False], None)
    assert entry.ratescore_zero(["No effusion.", ".", "", "Normal heart."], works) == (
        [True, True, True, False],
        None,
    )


def test_run_job_announces_its_folder_for_a_watchdog(tmp_path, monkeypatch) -> None:
    """Rule 36: the driver learns the folder at once, so it can mark it failed after a stop."""
    from vlsft_score import job

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    note = tmp_path / "announce.txt"
    monkeypatch.setenv(job.ANNOUNCE_ENV, str(note))
    (tmp_path / "runs").mkdir()
    with job.run_job(tmp_path / "runs", "pilot-score-refs-s0-refcheck-20261130-230000-abcdef") as f:
        assert note.read_text().strip() == str(f)


def test_run_unique_job_retries_on_timestamp_collision(tmp_path, monkeypatch) -> None:
    import time as time_mod

    monkeypatch.delenv("VLSFT_CODE_PIN", raising=False)
    (tmp_path / "runs").mkdir()
    first = "main-score-A1-s1000-all-20261202-010000-abcdef"
    second = "main-score-A1-s1000-all-20261202-010001-abcdef"
    (tmp_path / "runs" / first).mkdir()
    sleeps: list[float] = []
    monkeypatch.setattr(time_mod, "sleep", sleeps.append)
    ids = iter([first, second])
    with job.run_unique_job(tmp_path / "runs", lambda: next(ids), retries=2) as (rid, folder):
        assert rid == second and folder.name == second
    assert len(sleeps) == 1
    assert read_status(folder) == "done"

    with pytest.raises(ValueError, match="retries"):
        with job.run_unique_job(tmp_path / "runs", lambda: "never", retries=-1):
            pass

    def fail_create(*_a):
        raise FileExistsError

    monkeypatch.setattr(job, "create_job_folder", fail_create)
    with pytest.raises(FileExistsError):
        with job.run_unique_job(tmp_path / "runs", lambda: second, retries=1):
            pass


def test_pair_cache_write_new_is_atomic_and_rejects_existing(tmp_path: Path, monkeypatch) -> None:
    fp = cache_mod.fingerprint({"v": 3})
    c = cache_mod.PairCache(fp, "scored_strings")
    k = c.key("Clear lungs.", "Clear.", "stripped")
    c.put(k, {"rougeL_f1": 0.5})
    out = tmp_path / "pair_cache.jsonl"
    assert c.write_new(out) == 1
    assert not list(tmp_path.glob(".pair_cache.jsonl.tmp-*"))
    c2 = cache_mod.PairCache(fp, "scored_strings")
    c2.read_from([out])
    assert c2.get(k) == {"rougeL_f1": 0.5}
    with pytest.raises(FileExistsError):
        c.write_new(out)

    def fail_replace(*_a):
        raise OSError("disk full")

    # Temp file is cleaned up if rename fails mid-publish
    c.put(c.key("A", "B", "raw"), {"rougeL_f1": 0.1})
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        c.write_new(tmp_path / "pair_cache_fail.jsonl")
    assert not list(tmp_path.glob(".pair_cache_fail.jsonl.tmp-*"))
    assert not (tmp_path / "pair_cache_fail.jsonl").exists()
