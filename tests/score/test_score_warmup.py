"""Scorer warm-up pure parts (score/warmup.py; track p2-scoring). Core: no RadEval needed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from _score_helpers import REPO

_spec = importlib.util.spec_from_file_location("score_warmup", REPO / "score" / "warmup.py")
warmup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(warmup)

STAGING = Path("/opt/dlproject/staging/scorers-v1")


def _env(**kw):
    base = {
        "HF_HUB_CACHE": str(STAGING / "hf"),
        "NLTK_DATA": str(STAGING / "nltk"),
        "STANZA_RESOURCES_DIR": "/opt/dlproject/cache/stanza",
    }
    return {**base, **kw}


def test_setup_check_wants_local_staging_online_and_stanza_dir() -> None:
    assert warmup.check_setup(STAGING, _env()) == []
    bad = warmup.check_setup(Path("/data/DLproject/models/x"), _env(HF_HUB_OFFLINE="1"))
    assert any("HF_HUB_CACHE" in p for p in bad)
    assert any("offline" in p for p in bad)
    assert any("/opt" in p for p in bad)
    env = _env()
    del env["STANZA_RESOURCES_DIR"]
    assert any("STANZA" in p for p in warmup.check_setup(STAGING, env))


def _repo(base: Path, name: str, refs: dict[str, str], snaps: list[str]) -> None:
    d = base / f"models--{name.replace('/', '--')}"
    (d / "refs").mkdir(parents=True)
    for k, v in refs.items():
        (d / "refs" / k).write_text(v + "\n")
    for s in snaps:
        (d / "snapshots" / s).mkdir(parents=True)


def test_pins_match_mismatch_new_and_tag_only(tmp_path) -> None:
    hf = tmp_path / "hf"
    _repo(hf, "distilbert-base-uncased", {"main": "aaa"}, ["aaa"])
    _repo(hf, "bert-base-uncased", {"main": "bbb"}, ["bbb"])
    _repo(hf, "org/new-backbone", {"main": "ccc"}, ["ccc"])
    _repo(hf, "stanfordnlp/stanza-en", {"v1.15.0": "ddd"}, ["ddd"])
    pins = {"distilbert-base-uncased": "aaa", "bert-base-uncased": "zzz"}
    got = {r["repo"]: r["status"] for r in warmup.pin_status(warmup.hf_repos([hf]), pins)}
    assert got == {
        "distilbert-base-uncased": "MATCH",
        "bert-base-uncased": "MISMATCH",
        "org/new-backbone": "NEW",
        "stanfordnlp/stanza-en": "NEW",
    }
    assert warmup.hf_repos([tmp_path / "missing"]) == []


def test_exit_code_order_pin_first_then_must_have_nice_to_have_never() -> None:
    ok = {"ok": True, "tier": warmup.MUST}
    nice_fail = {"ok": False, "tier": warmup.NICE}
    must_fail = {"ok": False, "tier": warmup.MUST}
    test_fail = {"ok": False, "tier": warmup.TEST}
    match = {"status": "MATCH"}
    assert warmup.exit_code([ok, nice_fail], [match, {"status": "NEW"}]) == warmup.EXIT_OK
    assert warmup.exit_code([ok, must_fail], [match]) == warmup.EXIT_SCORER
    assert warmup.exit_code([test_fail], [match]) == warmup.EXIT_SCORER
    assert warmup.exit_code([must_fail], [{"status": "MISMATCH"}]) == warmup.EXIT_PIN


def test_steps_never_stop_early_and_record_errors() -> None:
    def boom():
        raise RuntimeError("no network")

    out = warmup.run_steps([("a", warmup.NICE, boom), ("b", warmup.MUST, lambda: [1, 2])])
    assert [s["ok"] for s in out] == [False, True]
    assert "no network" in out[0]["error"] and out[1]["value"] == "[1, 2]"


def test_radgraph_backbones_read_from_archive_configs_only(tmp_path) -> None:
    arch = tmp_path / "radgraph" / "radgraph-xl"
    arch.mkdir(parents=True)
    (arch / "config.json").write_text(json.dumps({"model": {"model_name": "org/xl-backbone"}}))
    snap = tmp_path / "radgraph" / "models--org--x" / "snapshots" / "s"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_name": "ignored"}))
    got = warmup.radgraph_backbones([tmp_path / "radgraph"])
    assert [b["model_name"] for b in got] == ["org/xl-backbone"]


def test_peak_gpu_memory_is_none_without_cuda(monkeypatch) -> None:
    """Report-only (P2): never imports torch itself; None when the process never used CUDA."""
    import sys

    from vlsft_score import scorers

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert scorers.peak_gpu_memory() == {
        "gpu_peak_allocated_gib": None,
        "gpu_peak_reserved_gib": None,
    }
    assert "torch" not in sys.modules


def test_ratescore_gates_two_and_three() -> None:
    """D-249: gate 2 = step OK and both model repos MATCH; gate 3 = within 1% of RadEval's value."""
    ok = [{"step": "ratescore (nice-to-have)", "ok": True}]
    match = [{"repo": r, "status": "MATCH"} for r in warmup.RATESCORE_REPOS]
    g = warmup.ratescore_gates(ok, match, 0.5900, 0.5877872, 0.01)
    assert g["gate2_pass"] and g["gate3_pass"]
    g = warmup.ratescore_gates(ok, match[:1], 0.6000, 0.5877872, 0.01)
    assert not g["gate2_pass"] and not g["gate3_pass"]  # a repo absent; 2.1% off
    assert g["gate2_repos"][warmup.RATESCORE_REPOS[1]] == "absent"
    failed = [{"step": "ratescore (nice-to-have)", "ok": False}]
    g = warmup.ratescore_gates(failed, match, None, 0.5877872, 0.01, "ValueError: x")
    assert not g["gate2_pass"] and not g["gate3_pass"] and g["gate3_error"] == "ValueError: x"
