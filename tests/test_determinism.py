"""Determinism modes for P5 and the same-seed-twice check (D-071, D-190).

Light tests (no torch): mode names, manifest strings, the pchecks CLI refusing bad timing flags
before anything is enabled. ``train_env`` tests: what each mode actually sets, and the refusal
after CUDA has started. The GPU-side proof (two same-seed runs bit-identical under ``lean``) is
the server's ``python -m vlsft.ssd --det lean`` judge, not a unit test.
"""

from __future__ import annotations

import os

import pytest

from vlsft import determinism


def test_modes_and_manifest_strings():
    assert determinism.MODES == ("lean", "hf") and determinism.DEFAULT == "lean"
    lean = determinism.describe("lean", False)
    assert "CUDA_LAUNCH_BLOCKING unset" in lean and ":4096:8" in lean and "D-190" in lean
    assert "fill_uninitialized_memory on" in lean and lean.endswith("warn_only=False")
    hf = determinism.describe("hf", True)
    assert "CUDA_LAUNCH_BLOCKING=1" in hf and ":16:8" in hf and hf.endswith("warn_only=True")


def test_unknown_mode_is_refused_before_anything_is_set():
    with pytest.raises(ValueError, match="not in"):
        determinism.enable(9000, mode="fast")


@pytest.mark.parametrize(
    "argv",
    [
        ["p5", "--arm", "Bt", "--steps", "8"],  # timing steps in the pilot phase
        ["p5", "--arm", "Bt", "--phase", "xdet"],  # x phase without --steps
        ["p5", "--arm", "Bt", "--steps", "8", "--phase", "pilotx"],  # not an x<tag> phase
        ["p5", "--arm", "Bt", "--steps", "0", "--phase", "xdet"],
        ["p1", "--arm", "Bt", "--det", "hf"],  # --det is P5 only
        ["p6", "--arm", "A1", "--steps", "8", "--phase", "xdet"],
        ["p5", "--arm", "Bt", "--det", "fast"],
    ],
)
def test_pchecks_cli_refuses_bad_timing_flags(argv, monkeypatch):
    pytest.importorskip("PIL")
    pytest.importorskip("pyarrow")
    from vlsft import pchecks

    def boom(*_a, **_kw):
        raise AssertionError("determinism.enable must not run for a refused command line")

    monkeypatch.setattr(determinism, "enable", boom)
    with pytest.raises(SystemExit) as e:
        pchecks.main(argv)
    assert e.value.code == 2


@pytest.fixture
def det_state():
    """Restore the process-wide state ``enable_full_determinism`` changes."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    env = dict(os.environ)
    flags = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.utils.deterministic.fill_uninitialized_memory,
    )
    yield torch
    os.environ.clear()
    os.environ.update(env)
    torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[2], flags[3]
    torch.utils.deterministic.fill_uninitialized_memory = flags[4]


@pytest.mark.train_env
def test_lean_keeps_the_determinism_switches_and_drops_launch_blocking(det_state):
    torch = det_state
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # even a shell value is removed
    out = determinism.enable(9000, mode="lean")
    assert "CUDA_LAUNCH_BLOCKING" not in os.environ
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert torch.utils.deterministic.fill_uninitialized_memory  # safety net stays on (D-190)
    assert out == determinism.describe("lean", False)


@pytest.mark.train_env
def test_hf_mode_is_transformers_unchanged(det_state):
    torch = det_state
    out = determinism.enable(9000, warn_only=True, mode="hf")
    assert os.environ["CUDA_LAUNCH_BLOCKING"] == "1"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    assert out == determinism.describe("hf", True)


@pytest.mark.train_env
def test_refuses_after_cuda_has_started(det_state, monkeypatch):
    torch = det_state
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before anything touches CUDA"):
        determinism.enable(9000)
    assert "CUDA_LAUNCH_BLOCKING" not in os.environ  # nothing was set
