"""M2 stats core: paired cluster bootstrap, group sign-flip permutation, Holm, TOST, the LR-check
rule, the D-111 ceiling-hit check and the D-031 shadow replay (planning/specs/M2.md v1.2, D-163).

Pure functions on NumPy arrays; randomness enters only as a ``numpy.random.Generator``. The only
module that reads the config or calls ``vlsft.seeds.stream`` is :mod:`vlsft.stats.params`.
"""

from vlsft.stats.errors import LRCheckBug, NeedsDecision, StatsError

__all__ = ["LRCheckBug", "NeedsDecision", "StatsError"]
