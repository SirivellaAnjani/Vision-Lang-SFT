"""D-249 code (track p2-scoring): T-RE-1 follows the config, gate 1's comparison, the lock term."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

from _score_helpers import REPO, basics_for_config, config_nice_to_have, load_fixture


def _module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_t_re1_leaves_out_nice_to_haves_the_config_dropped() -> None:
    fix = load_fixture("radeval_basics.json")
    metrics, expected = basics_for_config(fix, ["radcliq"])  # ratescore dropped
    assert "ratescore" not in metrics and "ratescore" not in expected
    assert "radcliq" in metrics and "radcliq_v1" in expected
    assert "temporal" in metrics and "radgraph" in metrics  # test-only and must-have stay
    metrics, expected = basics_for_config(fix, config_nice_to_have())
    assert metrics == fix["metrics"] and expected == fix["expected"]  # today's config keeps all


def test_gate1_fixture_and_comparison() -> None:
    check = _module("ratescore_split_check", "score/ratescore_split_check.py")
    fix = load_fixture("ratescore_split_expected.json")
    assert fix["texts"] == load_fixture("radeval_basics.json")["refs"]

    def fake_nlp(text):  # one "sentence" per period-ended chunk
        parts = [p + "." for p in text.split(".") if p.strip()]
        return SimpleNamespace(sents=parts)

    got = check.split_with(fake_nlp, ["A b. Cd.", ""])
    assert got == [["A b.", "Cd."], []]
    same = {"pipe_names": fix["expected_pipe_names"], "splits": fix["expected"]}
    assert check.compare(same, fix) == []
    other = {"pipe_names": fix["expected_pipe_names"], "splits": {"utils_py": [], "score_py": []}}
    assert check.compare(other, fix) == ["utils_py: splits differ", "score_py: splits differ"]


def test_fingerprint_carries_the_score_lock_hash() -> None:
    entry = _module("score_entry_d249", "score/score.py")
    from vlsft.frozen import sha256_file

    assert entry.score_lock_sha256() == sha256_file(REPO / "score" / "uv.lock")


def test_scoring_reads_the_local_copy_and_checks_the_canonical_hash(tmp_path, monkeypatch) -> None:
    """D-173 / M5 spec §2.4: scorers are read from local disk; the hash file stays on /data."""
    from vlsft import frozen

    entry = _module("score_entry_local", "score/score.py")
    canonical = tmp_path / "data" / "models" / "scorers-v1"
    (canonical / "nltk").mkdir(parents=True)
    (canonical / "nltk" / "p.zip").write_bytes(b"x")
    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, str(tmp_path / "opt"))
    cfg = SimpleNamespace(get=lambda _key: "models/scorers-v1")
    folder, sha = entry._scorers(cfg, tmp_path / "data")
    assert folder == tmp_path / "opt" / "scorers-v1" and (folder / "nltk" / "p.zip").exists()
    assert sha == tmp_path / "data" / "models" / "scorers-v1.sha256"
    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, "off")
    assert entry._scorers(cfg, tmp_path / "data")[0] == canonical
