"""T-CACHE-1-7, T-CORP-1, T-TABLE-1-6 (M5 spec §3.4-3.6, §6; D-104, D-172 R5, B51, B76)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from _fake_scorers import FakeScorers
from _score_helpers import judge_text
from vlsft_score import cache as cache_mod
from vlsft_score import pipeline, table
from vlsft_score.green_parse import DEFAULT_NONE_PATTERNS

FP = cache_mod.fingerprint({"radeval": "d412dc2", "green": "832389d5", "batch_size": 1})


def item(
    case: str, ref: str, out: str, *, run: str = "runA", arm: str = "A1", **meta
) -> pipeline.Item:
    m = {
        "run_id": run,
        "arm": arm,
        "seed": 8000,
        "case_id": case,
        "input_condition": "real",
        "donor_pass": None,
        "plumbing_only": False,
        "hit_cap": False,
        "starts_with_impression_prefix": False,
    }
    m.update(meta)
    return pipeline.Item(meta=m, reference=ref, output=out)


def settings(**over) -> pipeline.Settings:
    base = {
        "forms": ("stripped", "raw"),
        "key_rule": "scored_strings",
        "none_patterns": DEFAULT_NONE_PATTERNS,
        "batch_size": 1,
        "near_cap_margin": 8,
        "too_short_threshold": 2.0,
        "optional_metrics": (),
    }
    base.update(over)
    return pipeline.Settings(**base)


def run(items, scorers=None, cache=None, **over) -> pipeline.ScoreResult:
    scorers = scorers or FakeScorers()
    cache = cache or cache_mod.PairCache(FP, over.get("key_rule", "scored_strings"))
    return pipeline.score_items(items, scorers=scorers, cache=cache, settings=settings(**over))


# ---------------------------------------------------------------------------------- T-CACHE


def test_identical_scored_strings_give_identical_rows() -> None:  # T-CACHE-1
    fake = FakeScorers()
    res = run([item("C1", "Clear.", "Opacity."), item("C2", "Clear.", "Opacity.")], fake)
    assert fake.judged == [("Clear.", "Opacity.")]
    a, b = (r for r in res.rows if r["form"] == "stripped")
    drop = {"case_id"}
    assert {k: v for k, v in a.items() if k not in drop} == {
        k: v for k, v in b.items() if k not in drop
    }


def test_scored_strings_key_scores_no_xxxx_pairs_once() -> None:  # T-CACHE-2
    fake = FakeScorers()
    run([item("C1", "No acute disease.", "Clear."), item("C2", "Heart XXXX normal.", "Ok.")], fake)
    assert sorted(fake.judged) == sorted(
        [("No acute disease.", "Clear."), ("Heart XXXX normal.", "Ok."), ("Heart normal.", "Ok.")]
    )


def test_form_label_key_scores_every_form() -> None:  # T-CACHE-3
    fake = FakeScorers()
    run([item("C1", "No acute disease.", "Clear.")], fake, key_rule="form_label")
    assert fake.judged == [("No acute disease.", "Clear."), ("No acute disease.", "Clear.")]


def test_count_of_pairs_identical_only_after_the_strip() -> None:  # T-CACHE-4
    res = run(
        [
            item("C1", "Clear.", "No XXXX effusion."),
            item("C2", "Clear.", "No effusion."),
            item("C3", "Clear.", "Opacity."),
        ]
    )
    assert res.cache_stats["identical_only_after_strip"] == 2


def test_read_through_reuses_earlier_jobs(tmp_path: Path) -> None:  # T-CACHE-5
    first = cache_mod.PairCache(FP, "scored_strings")
    run([item("C1", "Clear.", "Opacity.")], cache=first)
    f1 = tmp_path / "job1" / "pair_cache.jsonl"
    f1.parent.mkdir()
    first.write_new(f1)

    second = cache_mod.PairCache(FP, "scored_strings")
    read = second.read_from([f1])
    assert read[0][0] == f1 and len(read[0][1]) == 64
    fake = FakeScorers()
    res = run([item("C1", "Clear.", "Opacity."), item("C2", "Clear.", "Mass.")], fake, cache=second)
    assert fake.judged == [("Clear.", "Mass.")]
    assert res.cache_stats["reused_keys"] == 1 and res.cache_stats["new_keys"] == 1
    f2 = tmp_path / "pair_cache2.jsonl"
    second.write_new(f2)
    lines = f2.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["header"]["fingerprint"] == FP
    assert len(lines) == 2  # header + the one new key
    with pytest.raises(FileExistsError):
        second.write_new(f2)


def test_ic2_conflicting_values_fail(tmp_path: Path) -> None:  # T-CACHE-6
    a = cache_mod.PairCache(FP, "scored_strings")
    b = cache_mod.PairCache(FP, "scored_strings")
    run([item("C1", "Clear.", "Opacity.")], cache=a)
    run(
        [item("C1", "Clear.", "Opacity.")],
        scorers=FakeScorers(
            judge_texts={("Clear.", "Opacity."): judge_text(sig=(3, 0, 0, 0, 0, 0), matched=1)}
        ),
        cache=b,
    )
    fb = tmp_path / "b.jsonl"
    b.write_new(fb)
    with pytest.raises(cache_mod.CacheConflictError, match="I-C2"):
        a.check_ic2([fb])
    fa = tmp_path / "a.jsonl"
    a.write_new(fa)
    a.check_ic2([fa])  # its own values agree


def test_fingerprint_mismatch_is_refused_and_texts_are_reparsed(tmp_path: Path) -> None:
    none_text = judge_text(sig_body="No clinically significant errors.", matched=1)
    first = cache_mod.PairCache(FP, "scored_strings")
    run(
        [item("C1", "Clear.", "Clear!")],
        scorers=FakeScorers(judge_texts={("Clear.", "Clear!"): none_text}),
        cache=first,
    )
    f1 = tmp_path / "c.jsonl"
    first.write_new(f1)

    other = cache_mod.PairCache(cache_mod.fingerprint({"batch_size": 8}), "scored_strings")
    with pytest.raises(cache_mod.CacheError, match="fingerprint"):
        other.read_from([f1])

    again = cache_mod.PairCache(FP, "scored_strings")
    again.read_from([f1])
    fake = FakeScorers()
    strict = {"errors": r"^\s*Zzz", "matched": r"^\s*Zzz"}
    res = run([item("C1", "Clear.", "Clear!")], fake, cache=again, none_patterns=strict)
    assert fake.judged == []  # cached; parse settings are not in the fingerprint
    assert {r["green_sig_status"] for r in res.rows} == {"parse_failure"}  # re-parsed (T-CACHE-7)


def test_key_rule_must_match_the_cache_file(tmp_path: Path) -> None:
    c = cache_mod.PairCache(FP, "scored_strings")
    run([item("C1", "a", "b")], cache=c)
    c.write_new(tmp_path / "c.jsonl")
    with pytest.raises(cache_mod.CacheError, match="key"):
        cache_mod.PairCache(FP, "form_label").read_from([tmp_path / "c.jsonl"])


# ----------------------------------------------------------------------------------- T-CORP-1


def test_corpus_metrics_use_the_full_case_list() -> None:
    fake = FakeScorers()
    items = [
        item("C1", "Small effusion.", "Small effusion."),
        item("C2", "Small effusion.", "Small effusion."),
        item("C3", "Left effusion.", "Clear."),
    ]
    res = run(items, fake, forms=("raw",))
    refs, hyps = fake.bleu_calls[0]
    assert len(refs) == len(hyps) == 3  # the repeated pair counts twice
    (corp,) = res.corpus
    assert corp["bleu4_corpus"] == pytest.approx(2 / 3)
    # Pleural Effusion: TP 2, FN 1 on the full list (micro F1 0.8); 2/3 if de-duplicated.
    assert corp["chexbert_micro_f1_all"] == pytest.approx(0.8)
    assert corp["n"] == 3


# ---------------------------------------------------------------------------------- T-TABLE


def test_one_row_per_case_run_condition_pass_form() -> None:  # T-TABLE-1
    items = [
        item("C1", "Clear.", "Clear."),
        item("C1", "Clear.", "Mass.", input_condition="no_image"),
        item("C1", "Clear.", "Mass.", run="runB", arm="Bt"),
    ]
    res = run(items)
    keys = [(r["run_id"], r["case_id"], r["input_condition"], r["form"]) for r in res.rows]
    assert len(keys) == len(set(keys)) == 6
    assert all(r["score_schema_version"] == 1 for r in res.rows)
    assert all(len(r["key_hash"]) == 64 for r in res.rows)


def test_column_guard_raises() -> None:  # T-TABLE-2
    rows = [{"run_id": "a", "rougeL_f1": 1.0}, {"run_id": "b", "bertscore_f1": 1.0}]
    with pytest.raises(table.ColumnGuardError, match="B76"):
        table.check_same_columns(rows)
    table.check_same_columns([{"run_id": "a", "x": 1.0}, {"run_id": "b", "x": 2.0}])


def test_guard_statistics_on_a_toy_table() -> None:  # T-TABLE-3
    fake = FakeScorers(judge_texts={("Clear.", ""): judge_text(sig_body="garbled", matched=0)})
    items = [
        item("C1", "Clear.", "Clear.", hit_cap=True),
        item("C2", "Clear.", ""),
        item("C3", "No acute disease.", "No acute disease.", starts_with_impression_prefix=True),
        item("C4", "Clear.", "Mass."),
    ]
    res = run(items, fake, forms=("raw",), too_short_threshold=1.0)
    (g,) = res.guards.values()
    assert g["n"] == 4
    assert g["empty_output_rate"] == 0.25
    assert g["bertscore_empty_output_share"] == 0.25
    assert g["green_parse_failure_rate"]["sig"] == 0.25
    assert g["green_rerun_count"] == 1
    assert g["nan_counts"]["green_sig_count"] == 1
    assert g["hit_cap_rate"] == 0.25 and g["prefix_rate"] == 0.25
    assert g["too_short_rate"] == 0.25
    assert g["green_normal_pair_share"] == 0.25
    assert g["green_normal_pair_zero_sig_share"] == 1.0
    assert g["radgraph"]["either_zero_entities"] == 1.0  # fake annotations have no entities
    assert g["judge_near_cap_rate"] == 0.0


def test_null_round_trips_as_missing_never_zero(tmp_path: Path) -> None:  # T-TABLE-4
    rows = [{"run_id": "a", "case_id": "C1", "green_sig_count": float("nan"), "rougeL_f1": 0.0}]
    p = tmp_path / "scores.jsonl"
    table.write_scores(p, rows)
    text = p.read_text(encoding="utf-8")
    assert '"green_sig_count": null' in text and "NaN" not in text
    (back,) = table.read_scores(p)
    assert math.isnan(back["green_sig_count"]) and back["rougeL_f1"] == 0.0
    with pytest.raises(FileExistsError):
        table.write_scores(p, rows)


def test_ints_are_cast_to_float() -> None:  # T-TABLE-5
    res = run([item("C1", "Clear.", "Clear.")])
    for r in res.rows:
        assert isinstance(r["rougeL_f1"], float) and r["rougeL_f1"] == 1.0
        assert isinstance(r["green_sig_count"], float)


def test_nice_to_have_failure_removes_the_metric_for_every_arm() -> None:  # T-TABLE-6
    items = [item("C1", "Clear.", "Clear."), item("C1", "Clear.", "Mass.", run="rB", arm="Bt")]
    ok = run(items, optional_metrics=("ratescore", "srrbert"))
    assert all("ratescore" in r and "srrbert" in r for r in ok.rows)
    res = run(
        items, FakeScorers(optional_fail=["ratescore"]), optional_metrics=("ratescore", "srrbert")
    )
    assert res.removed_metrics == ["ratescore"]
    assert all("ratescore" not in r and "srrbert" in r for r in res.rows)


def test_output_changed_score_tied() -> None:  # B51, job-level
    items = [
        item("C1", "Clear.", "Mass.", run="rA"),
        item("C1", "Clear.", "Mass!", run="rB", arm="Bt"),
        item("C2", "Clear.", "Clear.", run="rA"),
        item("C2", "Clear.", "Clear.", run="rB", arm="Bt"),
    ]
    res = run(items, forms=("raw",))
    tied = res.job_guards["output_changed_score_tied"]["raw"]
    assert tied["pairs_changed"] == 1
    assert tied["rougeL_f1"] == 1.0  # both 0.5 in the fake


def test_pairs_mode_rows_carry_pair_ids() -> None:
    it = pipeline.Item(
        meta={"pair_id": "p1", "label": "swap", "case_id": None, "arm": None, "seed": None},
        reference="Left effusion.",
        output="Right effusion.",
    )
    res = run([it], forms=("raw",))
    (row,) = res.rows
    assert row["pair_id"] == "p1" and row["label"] == "swap"


def test_end_of_job_ic2_reads_other_jobs_and_skips_other_lineages(tmp_path: Path) -> None:
    """S4 F-1: score.py checks every other score job's cache; another fingerprint is skipped."""
    a = cache_mod.PairCache(FP, "scored_strings")
    run([item("C1", "Clear.", "Opacity.")], cache=a)
    other = cache_mod.PairCache(cache_mod.fingerprint({"batch_size": 8}), "scored_strings")
    run(
        [item("C1", "Clear.", "Opacity.")],
        scorers=FakeScorers(
            judge_texts={("Clear.", "Opacity."): judge_text(sig=(3, 0, 0, 0, 0, 0), matched=1)}
        ),
        cache=other,
    )
    fo = tmp_path / "other.jsonl"
    other.write_new(fo)
    a.check_ic2([fo], skip_other_fingerprints=True)  # a batch-8 lineage: not compared
    with pytest.raises(cache_mod.CacheError, match="fingerprint"):
        a.check_ic2([fo])


def test_annotations_keep_error_sentences() -> None:  # spec §3.3, S4 F-10
    text = judge_text(sig=(1, 0, 0, 0, 0, 0), matched=1)
    res = run(
        [item("C1", "Clear.", "Mass.")],
        FakeScorers(judge_texts={("Clear.", "Mass."): text}),
        forms=("raw",),
    )
    (ann,) = res.annotations
    assert ann["error_sentences"]["sig"]["a"] == ["Finding one", "Finding two"]
    assert ann["error_sentences"]["insig"]["b"] == []
