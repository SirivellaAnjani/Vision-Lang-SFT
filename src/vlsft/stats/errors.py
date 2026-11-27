"""Errors of the stats core (planning/specs/M2.md)."""

from __future__ import annotations

from typing import Any

import numpy as np


class StatsError(ValueError):
    """Bad input or a statistic that can't be computed."""


class NeedsDecision(StatsError):
    """A branch no decision covers yet; its config key is still a placeholder (D-029).

    ``key`` names the config key that will settle it (spec M2 §3, §4.3; Ask 2).
    """

    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"{message} [needs a decision: {key}; spec M2 §4.3]")
        self.key = key


class LRCheckBug(StatsError):
    """Every LR value was vetoed: stop the check as a bug (D-067; guide §4 item 3)."""


class LRCheckStop(StatsError):
    """D-201: a "no learning" veto with learning LRs on both sides is a bug signature. The check
    stops with pre-written exits (fault checks; fix and re-run once; or re-run the vetoed run
    once and pass ``no_learning_reproduced`` if it fails again)."""

    def __init__(self, lr: float, message: str) -> None:
        super().__init__(message)
        self.lr = lr


def require_generator(rng: Any) -> np.random.Generator:
    """Randomness enters only as a Generator from ``vlsft.seeds.stream`` (D-158)."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            f"expected numpy.random.Generator (from vlsft.seeds.stream), got {type(rng).__name__}"
        )
    return rng


def check_level(level: float) -> float:
    if not 0.0 < float(level) < 1.0:
        raise StatsError(f"confidence level must be in (0, 1), got {level!r}")
    return float(level)
