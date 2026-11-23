"""Shell: F1-CheXbert labels per text, called directly (spec §3.4; SF §1, §5).

``F1CheXbert.get_labels(texts, mode="rrg")`` gives 14 ints per text (positive or uncertain → 1).
The weights come through ``hf_hub_download(..., cache_dir=CACHE_DIR)``, where ``CACHE_DIR`` is a
module global read in ``_CheXbertLabeler.__init__``; it is set before construction so the
offline run reads ``models/scorers-v1/hf`` (spec §2.4).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def load(*, device: str = "cuda", hf_cache: Path | None = None) -> Any:
    from radeval.metrics.f1chexbert import f1chexbert as module

    if hf_cache is not None:
        module.CACHE_DIR = str(hf_cache)
    return module.F1CheXbert(device=device)


def labels(texts: Sequence[str], *, scorer: Any = None) -> list[list[int]]:
    scorer = scorer if scorer is not None else load()
    out = scorer.get_labels(list(texts), mode="rrg")
    if len(out) != len(texts) or any(len(r) != 14 for r in out):
        raise RuntimeError("CheXbert returned the wrong label shape")
    return [[int(v) for v in r] for r in out]
