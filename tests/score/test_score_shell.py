"""Shell tests T-RE-1-8 (M5 spec §6): the RadEval environment, server only.

Run: ``pytest tests/score -m radeval`` in ``envs/score`` (spec §2.1). RadEval, torch and sklearn
are imported inside the tests, because CI imports this file while deselecting it (spec §2.3).
Model locations come from the environment, set as in spec §2.4:
- ``VLSFT_GREEN_DIR``: ``models/GREEN-RadLlama2-7b-832389d5``;
- ``VLSFT_SCORERS_DIR``: ``models/scorers-v1`` (``hf/``, ``radgraph/``, ``nltk/``).
Tests that need a model skip when its variable is unset, unless ``VLSFT_REQUIRE_SCORERS=1``;
the server command sets it, so the R1 gate (T-RE-1, T-RE-3, T-RE-4) can't pass by skipping.
T-RE-5 (offline, dead-port proxy) and T-RE-6 (P2's real judge texts) are server procedures in
``planning/m5_server_commands.md``; T-RE-6 is a report, not an assertion.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from _score_helpers import basics_for_config, config_nice_to_have, load_fixture

pytestmark = pytest.mark.radeval

GREEN_FIX = load_fixture("radeval_green_test.json")


def _model_dir(var: str) -> Path:
    value = os.environ.get(var)
    if not value or not Path(value).is_dir():
        if os.environ.get("VLSFT_REQUIRE_SCORERS") == "1":
            pytest.fail(f"{var} is unset or missing")
        pytest.skip(f"{var} is unset or missing")
    return Path(value)


def _close(actual, expected, rel_tol, key="") -> None:
    if isinstance(expected, list):
        assert len(actual) == len(expected), key
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _close(a, e, rel_tol, f"{key}[{i}]")
    else:
        assert math.isclose(float(actual), float(expected), rel_tol=rel_tol), (key, actual)


def test_re1_cpu_regression_fixture() -> None:
    from radeval import RadEval

    fix = load_fixture("radeval_regression_cpu.json")
    ev = RadEval(metrics=["bleu", "rouge"], per_sample=True, show_progress=False)
    got = ev(refs=fix["refs"], hyps=fix["hyps"])
    for key in ("rougeL", "bleu"):
        _close(got[key], fix["expected"]["per_sample"][key], fix["rel_tol"], key)


def test_re1_direct_bleu_equals_radevals_aggregate() -> None:
    """Every reported BLEU-4 comes from our direct call; it must match RadEval's (S4 F-15)."""
    from vlsft_score import radeval_run

    fix = load_fixture("radeval_regression_cpu.json")
    ours = radeval_run.bleu_corpus(fix["refs"], fix["hyps"])
    assert round(ours, 4) == fix["expected"]["default"]["bleu"]  # RadEval rounds to 4 places


def test_re1_basics_aggregates() -> None:
    _model_dir("VLSFT_SCORERS_DIR")
    from radeval import RadEval

    fix = load_fixture("radeval_basics.json")
    metrics, expected = basics_for_config(fix, config_nice_to_have())  # D-249: follows config
    ev = RadEval(metrics=metrics)
    got = ev(refs=fix["refs"], hyps=fix["hyps"])
    for key, exp in expected.items():
        assert got[key] == pytest.approx(exp["value"], exp["rel"]), key


def test_re2_per_sample_key_set() -> None:
    _model_dir("VLSFT_SCORERS_DIR")
    from radeval import RadEval

    ev = RadEval(metrics=["rouge", "bertscore"], per_sample=True, show_progress=False)
    got = ev(refs=["No effusion.", "Clear."], hyps=["No effusion.", "Opacity."])
    assert {"rougeL", "bertscore"} <= set(got)
    assert all(len(got[k]) == 2 for k in ("rougeL", "bertscore"))


def test_re3_green_batch8_against_committed_scores() -> None:
    green_dir = _model_dir("VLSFT_GREEN_DIR")
    from radeval.metrics.green_score import GREEN

    scorer = GREEN(str(green_dir), output_dir=".", cpu=False, num_gpus=1)
    assert scorer.batch_size == 8
    mean, std, _, df = scorer(GREEN_FIX["refs"], GREEN_FIX["hyps"])
    eps = GREEN_FIX["epsilon"]
    for i, t in enumerate(GREEN_FIX["judge_texts"]):
        assert math.isclose(df["green_score"][i], scorer.compute_green(t), rel_tol=eps), i
    assert math.isclose(mean, GREEN_FIX["expected_mean"], rel_tol=eps)
    assert math.isclose(std, GREEN_FIX["expected_std"], rel_tol=eps)


def test_re4_direct_calls_equal_radeval_and_sklearn() -> None:
    scorers = _model_dir("VLSFT_SCORERS_DIR")
    from radeval import RadEval
    from sklearn.metrics import classification_report
    from vlsft_score import chexbert_f1, chexbert_run, radgraph_run

    refs = load_fixture("radeval_basics.json")["refs"]
    hyps = load_fixture("radeval_basics.json")["hyps"]
    ev = RadEval(metrics=["radgraph", "f1chexbert"], per_sample=True, show_progress=False)
    via = ev(refs=refs, hyps=hyps)
    direct = radgraph_run.score(refs, hyps, model_cache_dir=scorers / "radgraph")
    for level in ("radgraph_simple", "radgraph_partial", "radgraph_complete"):
        _close([d[level] for d in direct], via[level], 1e-9, level)
    cxb = chexbert_run.load(hf_cache=scorers / "hf")
    ref_l = chexbert_run.labels(refs, scorer=cxb)
    hyp_l = chexbert_run.labels(hyps, scorer=cxb)
    ours = chexbert_f1.classification_report(ref_l, hyp_l, chexbert_f1.TARGET_NAMES)
    theirs = classification_report(
        ref_l, hyp_l, target_names=chexbert_f1.TARGET_NAMES, output_dict=True, zero_division=0
    )
    for name, row in theirs.items():
        for metric, value in row.items():
            assert math.isclose(ours[name][metric], value, abs_tol=1e-12), (name, metric)
    acc_all, _ = chexbert_f1.per_case_agreement(ref_l, hyp_l)
    _close(acc_all, via["f1chexbert_sample_acc_all"], 1e-9)


def test_re7_oracle_pairs_at_batch1_report(tmp_path: Path) -> None:
    """A report, not a gate: batch 1 vs the committed batch-8 judge texts (C1's first look)."""
    green_dir = _model_dir("VLSFT_GREEN_DIR")
    from radeval.metrics.green_score import GREEN
    from vlsft_score import green_parse, green_run

    scorer = GREEN(str(green_dir), output_dir=str(tmp_path), cpu=False, num_gpus=1)
    texts = green_run.judge_texts(scorer, GREEN_FIX["refs"], GREEN_FIX["hyps"], batch_size=1)
    same = sum(a == b for a, b in zip(texts, GREEN_FIX["judge_texts"], strict=True))
    parsed = [green_parse.parse_judge_text(t, green_parse.DEFAULT_NONE_PATTERNS) for t in texts]
    print(
        f"T-RE-7: {same}/5 identical judge texts at batch 1; "
        f"sig counts {[p.sig.value for p in parsed]}"
    )


def test_re8_parser_equality_with_installed_class() -> None:
    import _score_helpers as h
    from radeval.metrics.green_score import GREEN
    from vlsft_score import green_parse

    radeval = GREEN(None, cpu=True)
    canned = [
        *GREEN_FIX["judge_texts"],
        h.judge_text(sig=(1, 2, 0, 0, 0, 1), insig=(0, 1, 0, 0, 0, 0), matched=3),
        h.judge_text(sig_body="No clinically significant errors.", matched=1),
        h.judge_text(sig_body="garbled", matched=2),
        h.judge_text(matched_body="Findings."),
    ]
    for t in canned:
        p = green_parse.parse_judge_text(t, green_parse.DEFAULT_NONE_PATTERNS)
        if p.sig.value is not None:
            assert p.sig.value == radeval.parse_error_counts(t, h.SIG)[0]
        if p.matched.value is not None:
            assert p.matched.value == radeval.parse_error_counts(t, h.MATCHED)[0]
        score = p.columns()["green_score"]
        if not math.isnan(score):
            assert math.isclose(score, radeval.compute_green(t))
