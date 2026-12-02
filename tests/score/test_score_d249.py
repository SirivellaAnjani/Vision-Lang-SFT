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


def test_d283_scoring_code_version_and_all_scoring_keys_decided() -> None:
    """D-283/D-285: SCORING_CODE_VERSION = 3 (I-C2 lineage isolation) & all scoring.* decided."""
    from vlsft_score.green_parse import DEFAULT_NONE_PATTERNS, PARSE_RULE

    from vlsft.config import load_config

    entry = _module("score_entry_d283", "score/score.py")
    assert entry.SCORING_CODE_VERSION == 3
    assert PARSE_RULE == "strict_template_v2"
    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    entry._check_implemented(cfg)
    assert cfg.get("scoring.green.parse_rule") == "strict_template_v2"
    assert cfg.get("scoring.green.none_pattern") == dict(DEFAULT_NONE_PATTERNS)
    assert cfg.get("scoring.too_short.as_missing") is False
    assert cfg.get("scoring.green.fallback_trigger_hours") == 48
    assert cfg.get("scoring.parallel_cards") is True
    assert cfg.get("scoring.green.near_cap_margin") == 8
    assert cfg.get("scoring.models.scorers_dir") == "models/scorers-v1"
    assert len(cfg.get("scoring.models.pins")) == 11


def test_d283_ratescore_empty_string_guard_partial_and_all_empty(tmp_path, monkeypatch) -> None:
    """D-283: ratescore returns NaN for empty strings without raising IndexError (partial & all),
    and B76 preserves ratescore across fresh and PairCache-reloaded rows."""
    import math
    import sys
    import types

    from _fake_scorers import FakeScorers
    from vlsft_score import cache as cache_mod
    from vlsft_score import pipeline, radeval_run, table
    from vlsft_score.green_parse import DEFAULT_NONE_PATTERNS

    calls: list[tuple[list[str], list[str]]] = []

    class FakeRadEval:
        def __init__(self, *, metrics, per_sample, show_progress):
            assert metrics == ["ratescore"] and per_sample is True and show_progress is False

        def __call__(self, *, refs, hyps):
            calls.append((list(refs), list(hyps)))
            if any(not r.strip() or not h.strip() for r, h in zip(refs, hyps, strict=True)):
                raise IndexError("list index out of range")
            return {"ratescore": [0.75 + 0.05 * i for i in range(len(refs))]}

    fake_mod = types.ModuleType("radeval")
    fake_mod.RadEval = FakeRadEval
    monkeypatch.setitem(sys.modules, "radeval", fake_mod)

    # Partial-empty batch: non-empty scored, empty ref or hyp -> NaN
    partial = radeval_run.optional(
        "ratescore",
        ["Clear lungs.", "Clear lungs.", "", "Mild edema."],
        ["Clear lungs.", "", "Clear.", "Edema."],
    )
    assert len(partial) == 4
    assert partial[0] == 0.75
    assert math.isnan(partial[1]) and math.isnan(partial[2])
    assert partial[3] == 0.80
    assert calls == [(["Clear lungs.", "Mild edema."], ["Clear lungs.", "Edema."])]

    # All-empty batch (as in p2empty): short-circuits to [NaN, NaN] without calling RadEval
    all_empty = radeval_run.optional("ratescore", ["Clear lungs.", "Normal."], ["", "   "])
    assert len(all_empty) == 2 and all(math.isnan(v) for v in all_empty)
    assert len(calls) == 1  # no second RadEval call

    # End-to-end pipeline + PairCache round-trip: B76 keeps ratescore on fresh and cached NaN rows
    scorers = FakeScorers()
    scorers.optional = radeval_run.optional
    fp = cache_mod.fingerprint({"v": 2})
    settings = pipeline.Settings(
        forms=("stripped",),
        key_rule="scored_strings",
        none_patterns=DEFAULT_NONE_PATTERNS,
        batch_size=1,
        near_cap_margin=8,
        too_short_threshold=2.0,
        optional_metrics=("ratescore",),
    )
    meta = {
        "run_id": "r1",
        "arm": "A1",
        "seed": 1000,
        "input_condition": "real",
        "donor_pass": None,
        "plumbing_only": False,
        "hit_cap": False,
        "starts_with_impression_prefix": False,
    }
    items = [
        pipeline.Item(meta={**meta, "case_id": "C1"}, reference="Clear lungs.", output="Clear."),
        pipeline.Item(meta={**meta, "case_id": "C2"}, reference="Clear lungs.", output=""),
    ]
    c1 = cache_mod.PairCache(fp, "scored_strings")
    res1 = pipeline.score_items(items, scorers=scorers, cache=c1, settings=settings)
    assert res1.removed_metrics == [] and res1.optional_errors == {}
    assert res1.rows[0]["ratescore"] == 0.75 and math.isnan(res1.rows[1]["ratescore"])
    cache_path = tmp_path / "pair_cache.jsonl"
    c1.write_new(cache_path)
    scores_path = tmp_path / "scores.jsonl"
    table.write_scores(scores_path, res1.rows)
    reloaded_rows = table.read_scores(scores_path)
    assert reloaded_rows[0]["ratescore"] == 0.75 and math.isnan(reloaded_rows[1]["ratescore"])

    c2 = cache_mod.PairCache(fp, "scored_strings")
    c2.read_from([cache_path])
    res2 = pipeline.score_items(items, scorers=scorers, cache=c2, settings=settings)
    assert res2.removed_metrics == [] and res2.cache_stats["reused_keys"] == 2
    assert res2.rows[0]["ratescore"] == 0.75 and math.isnan(res2.rows[1]["ratescore"])


def test_ratescore_non_alnum_punctuation_only_guard(tmp_path, monkeypatch) -> None:
    """Punctuation-only & <3-char strings ('XXXX .' -> '.', 'No', '1.', 'A. B.') return NaN."""
    import math
    import sys
    import types

    from _fake_scorers import FakeScorers
    from vlsft_score import cache as cache_mod
    from vlsft_score import pipeline, radeval_run, table
    from vlsft_score.green_parse import DEFAULT_NONE_PATTERNS

    calls: list[tuple[list[str], list[str]]] = []

    class FakeRadEval:
        def __init__(self, *, metrics, per_sample, show_progress):
            assert metrics == ["ratescore"] and per_sample is True and show_progress is False

        def __call__(self, *, refs, hyps):
            calls.append((list(refs), list(hyps)))
            if any(
                not radeval_run.has_ratescore_content(r) or not radeval_run.has_ratescore_content(h)
                for r, h in zip(refs, hyps, strict=True)
            ):
                raise RuntimeError("RaTEScore dropped non-alnum or <3-char pair")
            return {"ratescore": [0.85 for _ in refs]}

    fake_mod = types.ModuleType("radeval")
    fake_mod.RadEval = FakeRadEval
    monkeypatch.setitem(sys.modules, "radeval", fake_mod)

    partial = radeval_run.optional(
        "ratescore",
        ["Clear lungs.", "Clear lungs.", ".", "Normal.", "Normal.", "Normal.", "Normal."],
        ["Clear.", ".", "Normal.", "!?", "No", "1.", "A. B."],
    )
    assert partial[0] == 0.85
    assert all(math.isnan(partial[i]) for i in range(1, 7))
    assert calls == [(["Clear lungs."], ["Clear."])]

    all_degenerate = radeval_run.optional(
        "ratescore", ["Clear lungs.", ".", "No"], [".", "A. B.", "1."]
    )
    assert len(all_degenerate) == 3 and all(math.isnan(v) for v in all_degenerate)
    assert len(calls) == 1

    entry = _module("score_entry_ratescore_zero", "score/score.py")
    assert entry.ratescore_zero(
        ["No effusion.", ".", "No", "1.", "A. B.", "", "Normal heart."],
        radeval_run.optional,
    ) == ([False, True, True, True, True, True, False], None)

    scorers = FakeScorers()
    scorers.optional = radeval_run.optional
    fp = cache_mod.fingerprint({"v": 3})
    settings = pipeline.Settings(
        forms=("stripped",),
        key_rule="scored_strings",
        none_patterns=DEFAULT_NONE_PATTERNS,
        batch_size=1,
        near_cap_margin=8,
        too_short_threshold=2.0,
        optional_metrics=("ratescore",),
    )
    meta = {
        "run_id": "r1",
        "arm": "A1",
        "seed": 4000,
        "input_condition": "real",
        "donor_pass": None,
        "plumbing_only": False,
        "hit_cap": False,
        "starts_with_impression_prefix": False,
    }
    items = [
        pipeline.Item(meta={**meta, "case_id": "1"}, reference="Clear lungs.", output="Clear."),
        pipeline.Item(meta={**meta, "case_id": "2322"}, reference="No disease.", output="XXXX ."),
    ]
    c1 = cache_mod.PairCache(fp, "scored_strings")
    res1 = pipeline.score_items(items, scorers=scorers, cache=c1, settings=settings)
    assert res1.removed_metrics == [] and res1.optional_errors == {}
    assert res1.rows[0]["ratescore"] == 0.85 and math.isnan(res1.rows[1]["ratescore"])
    cache_path = tmp_path / "pair_cache.jsonl"
    c1.write_new(cache_path)
    scores_path = tmp_path / "scores.jsonl"
    table.write_scores(scores_path, res1.rows)
    reloaded_rows = table.read_scores(scores_path)
    assert math.isnan(reloaded_rows[1]["ratescore"])

    c2 = cache_mod.PairCache(fp, "scored_strings")
    c2.read_from([cache_path])
    res2 = pipeline.score_items(items, scorers=scorers, cache=c2, settings=settings)
    assert res2.removed_metrics == [] and res2.cache_stats["reused_keys"] == 2
    assert res2.rows[0]["ratescore"] == 0.85 and math.isnan(res2.rows[1]["ratescore"])
