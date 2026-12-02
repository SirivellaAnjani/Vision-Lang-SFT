"""Regression tests for Wave 1 zero-conflict audit fixes (F2, F4, F8, F9, F10, F13)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from test_prepare_data import PUSH_SCRIPT, _would_push
from vlsft import donors as D
from vlsft import refpool, watchdog
from vlsft.data import near_dup
from vlsft.stats.errors import StatsError
from vlsft.stats.intervals import studentized_interval
from vlsft.stats.multiplicity import holm_tost
from vlsft.stats.permutation import group_sign_flip
from vlsft.stats.resample import bootstrap_draws, cluster_sums

# --- F2: push_results.sh allow-list & commit scoping ---


def test_push_results_allowlist_covers_all_wave1_job_payloads() -> None:
    """Every job payload file written by P8, P8 extras, P9 gates, AFT, generate, ceiling, S-1."""
    must_push = (
        "p8_report.md",
        "p8_record.json",
        "p8extras.json",
        "p8extras_report.md",
        "p8extras_record.json",
        "inputs_read.json",
        "gates.json",
        "aft_trace.jsonl",
        "aft_summary.json",
        "effective_generation_config.json",
        "ceiling_result.json",
        "s1_result.json",
        "s1_replicates.npz",
        "power_table.json",
        "power_table.npz",
    )
    missing = [name for name in must_push if not _would_push(name)]
    assert missing == [], f"push_results.sh would drop: {missing}"


def test_push_results_never_pushes_protected_files() -> None:
    for name in (
        "references.jsonl",
        "split.csv",
        "p1_rendered_prompt.txt",
        "medoid.json",
        "pair_cache.jsonl",
        "judge_texts.jsonl",
        "radgraph_annotations.jsonl",
        "score_inputs.json",
    ):
        assert not _would_push(name)


def test_push_results_allowlist_includes_batchcheck_report() -> None:
    assert _would_push("batchcheck.json")
    assert _would_push("refcheck.json")


def test_push_results_script_hardening() -> None:
    text = PUSH_SCRIPT.read_text(encoding="utf-8")
    assert "tr -d '\\r\\n'" in text
    assert "has an empty STATUS" in text
    assert "skipping unallow-listed file" in text
    assert 'git -C "$RESULTS" commit -q -m "results: $KIND/$ID" -- "$KIND/$ID"' in text


# --- F10: watchdog.py broken stdout, PID cycle, non-UTF8 cmdline ---


def test_watchdog_survives_broken_stdout_and_still_logs(tmp_path: Path, monkeypatch) -> None:
    """A closed terminal (BrokenPipeError/OSError on sys.stdout.write) must not deadlock child."""

    class BrokenStdout:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("terminal closed")

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdout", BrokenStdout())
    log = tmp_path / "broken.log"
    # Emit >128 KB (>64 KB pipe buffer) so a dead pump would deadlock the child.
    rc, _ = watchdog.run_watched(
        [sys.executable, "-c", "for i in range(4000): print(f'line-{i:04d}-' + 'x' * 40)"],
        env=dict(os.environ),
        log_file=log,
        cwd=tmp_path,
        label="broken-stdout",
        say=lambda _m: None,
        poll_s=0.1,
        cpu_probe=lambda _pid: 1.0,
    )
    assert rc == 0
    content = log.read_text(encoding="utf-8")
    assert "line-0000-" in content and "line-3999-" in content


def test_watchdog_tree_terminates_on_pid_cycle(tmp_path: Path) -> None:
    for pid, ppid in ((10, 11), (11, 10)):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} (p) S {ppid} " + "0 " * 15, encoding="utf-8")
    tree = watchdog._tree(10, tmp_path)
    assert set(tree) == {10, 11}


def test_watchdog_diagnose_handles_non_utf8_cmdline(tmp_path: Path) -> None:
    d = tmp_path / "42"
    (d / "task" / "42").mkdir(parents=True)
    (d / "fd").mkdir()
    (d / "stat").write_text("42 (x) S 1 " + "0 " * 15, encoding="utf-8")
    (d / "cmdline").write_bytes(b"python\x00\xff\xfe\x00arg")
    (d / "status").write_text("State:\tS (sleeping)\n", encoding="utf-8")
    (d / "task" / "42" / "wchan").write_text("poll_schedule_timeout\n", encoding="utf-8")
    out = watchdog.diagnose(42, tmp_path)
    assert "pid 42 [S (sleeping)]" in out


# --- F8: holm_tost p-value & alpha validation ---


@pytest.mark.parametrize(
    "bad_pm",
    [
        {"studentized": float("nan"), "percentile": 0.01},
        {"studentized": 0.001, "percentile": float("nan")},
        {"studentized": -0.01, "percentile": 0.01},
        {"studentized": 0.01, "percentile": 1.05},
        {"studentized": float("inf"), "percentile": 0.01},
    ],
)
def test_holm_tost_rejects_invalid_pvalues(bad_pm: dict[str, float]) -> None:
    with pytest.raises(StatsError, match="TOST p-values"):
        holm_tost([bad_pm], 0.05, method="holm")


@pytest.mark.parametrize("bad_alpha", [0.5, 0.75, 0.99])
def test_holm_tost_rejects_alpha_ge_half(bad_alpha: float) -> None:
    fam = [{"studentized": 0.01, "percentile": 0.02}]
    with pytest.raises(StatsError, match="TOST alpha"):
        holm_tost(fam, bad_alpha, method="holm")


def test_holm_tost_allows_untrusted_nan() -> None:
    fam = [
        {"studentized": 0.001, "percentile": 0.002},
        {"studentized": float("nan"), "percentile": float("nan")},
    ]
    v = holm_tost(fam, 0.05, method="holm", trusted=[True, False])
    assert [x.verdict for x in v] == ["equivalent", "untrusted_not_rejected"]


# --- F9: group_sign_flip OverflowError at G >= 1024 ---


def test_group_sign_flip_large_cluster_count_no_overflow() -> None:
    gs = np.random.default_rng(0).normal(0.0, 1.0, 1200)
    res = group_sign_flip(gs, 1200, 1000, np.random.default_rng(1), batch=1000)
    assert not res.exact
    assert 0.0 <= res.p <= 1.0


def test_group_sign_flip_rejects_non_positive_resamples() -> None:
    with pytest.raises(StatsError):
        group_sign_flip(np.array([1.0, -1.0]), 2, 0, np.random.default_rng(0), batch=1)


# --- F4: bootstrap_draws near-zero sestar on equal cluster means ---


def test_bootstrap_draws_zeros_near_zero_sestar_on_equal_cluster_means() -> None:
    """Clusters 0 ([0.7, 0.2, 0.0], mean 0.3) and 1 ([0.3], mean 0.3) have equal cluster means
    with IEEE-754 rounding: a draw containing only clusters 0 & 1 must get sestar == 0.0."""
    num = np.array([0.7, 0.2, 0.0, 0.3, 0.9])
    cl = np.array([0, 0, 0, 1, 2])
    sums = cluster_sums(num, None, cl)
    # Build an index matrix containing the adversarial draw [0, 0, 1] plus varied draws.
    idx = np.array([[0, 0, 1], [0, 1, 2], [0, 2, 2], [1, 2, 2]])
    draws = bootstrap_draws(sums, idx)
    assert draws.sestar[0, 0] == 0.0
    assert not draws.degenerate[0]
    iv = studentized_interval(
        draws.m_hat[0], draws.se_hat[0], draws.rstar[:, 0], draws.sestar[:, 0], 0.95
    )
    assert iv.n_dropped == 1
    assert abs(iv.low) < 100 and abs(iv.high) < 100


# --- F13: near_dup pair normalization, donors validation/postcondition, refpool break_even ---


def test_donor_barred_pairs_normalizes_reversed_uids() -> None:
    pairs = [
        {"uid_a": 500, "uid_b": 100, "candidate": True},
        {"uid_a": 200, "uid_b": 300, "candidate": False},
    ]
    assert near_dup.donor_barred_pairs(pairs, alarm=False) == {(100, 500)}


def test_donors_enforces_unsorted_barred_pairs_and_validates_max_tries() -> None:
    xs = [D.Item(100 + i, True, 100 + i, frozenset({f"h{i}"})) for i in range(6)]
    m = D.same_label_pass(xs, np.random.default_rng(7), barred={(105, 100)})
    assert all(p.soft_ok for p in m.pairs)
    assert all({p.recipient, p.donor} != {100, 105} for p in m.pairs)
    with pytest.raises(D.DonorError, match="max_tries"):
        D.same_label_pass(xs, np.random.default_rng(0), max_tries=0)


def test_donors_repaired_is_false_when_zero_swaps_possible() -> None:
    # All 3 recipients share group_id=1: soft violations are unavoidable, 0 swaps occur.
    xs = [D.Item(100 + i, True, 1, frozenset({f"h{i}"})) for i in range(3)]
    m = D.same_label_pass(xs, np.random.default_rng(0), max_tries=2)
    assert m.repaired["normal<-normal"] is False
    assert all(p.recipient != p.donor for p in m.pairs)


@pytest.mark.parametrize(("n", "rate"), [(0, 0.10), (20, 0.10), (40, 0.10), (500, 0.0)])
def test_refpool_break_even_returns_inf_when_unreachable(n: int, rate: float) -> None:
    assert math.isinf(refpool.break_even(n, 0.01, rate, refpool.gate_z(0.05)))
