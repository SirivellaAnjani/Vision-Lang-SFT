"""Run-to-run determinism for P5 and the same-seed-twice check (D-071, amended by D-190).

Two modes, both bit-deterministic (research/p5_determinism_speed_choice.md v2.1):

- ``lean`` (default, D-190): ``transformers.enable_full_determinism`` (seeds,
  ``torch.use_deterministic_algorithms(True)``, cuDNN deterministic, no benchmark, the memory fill
  left on), then two debugging/speed switches undone before CUDA starts:
  ``CUDA_LAUNCH_BLOCKING`` removed (a CUDA 10.1 workaround; we run 12.6) and
  ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` instead of ``:16:8`` (both accepted as deterministic by
  PyTorch; NVIDIA: ``:16:8`` "may limit overall performance").
- ``hf``: ``enable_full_determinism`` unchanged (how Bt's P5 ran on 2026-11-25).

``enable`` must run before anything touches CUDA: the driver reads ``CUDA_LAUNCH_BLOCKING`` at
context creation and PyTorch checks the cuBLAS setting on its first deterministic matmul.
"""

from __future__ import annotations

import os

MODES = ("lean", "hf")
DEFAULT = "lean"
CUBLAS_LEAN = ":4096:8"


def describe(mode: str, warn_only: bool) -> str:
    """The manifest's ``determinism`` string: exactly what was set."""
    if mode == "hf":
        return (
            "enable_full_determinism (D-071, mode hf: CUDA_LAUNCH_BLOCKING=1, "
            f"CUBLAS_WORKSPACE_CONFIG=:16:8), warn_only={warn_only}"
        )
    return (
        "enable_full_determinism (D-071, mode lean per D-190: CUDA_LAUNCH_BLOCKING unset, "
        f"CUBLAS_WORKSPACE_CONFIG={CUBLAS_LEAN}, fill_uninitialized_memory on), "
        f"warn_only={warn_only}"
    )


def enable(seed: int, *, warn_only: bool = False, mode: str = DEFAULT) -> str:
    """Switch on deterministic training in ``mode``; returns the manifest string."""
    if mode not in MODES:
        raise ValueError(f"determinism mode {mode!r} not in {MODES}")
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("determinism.enable must run before anything touches CUDA (D-071)")
    from transformers import enable_full_determinism

    enable_full_determinism(seed, warn_only=warn_only)
    if mode == "lean":
        os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_LEAN
    return describe(mode, warn_only)
