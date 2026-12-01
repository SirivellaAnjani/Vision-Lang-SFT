"""D-147's reference-only script: the arithmetic of D-154's gate predictions (track m6, plan v2
step 3).

D-154 (amends D-114 item 7): a primary does not count toward S-1's 60/10/30 switch if this
script, on the **references only**, mechanically predicts that its D-147 positive-control gate
fails at n^60:

    predicted pass  iff  rate * c_bar - z * sqrt(rate * (1 - rate)) * c_bar / sqrt(N)  >=  delta_m

- ``rate`` = 0.10 (D-147: 2 x delta_count), so sqrt(rate * (1 - rate)) = 0.30;
- ``z`` = Holm step 1, the strictest step: the one-sided normal quantile at alpha / 3
  (D-145: alpha 0.05, Holm over 3) = 2.128;
- ``c_bar`` = the mean per-case drop over the 1/3 swap / 1/3 FP / 1/3 FN mix on eligible
  reference impressions. ROUGE-L, for an output equal to its reference of L tokens: a swap
  costs 1/L, an FP ("no X" -> "X", one token deleted) 1/(2L - 1), an FN ("X" -> "no X", one
  token inserted) 1/(2L + 1);
- ``N`` = n^60. The verdict is frozen before P2's swap check, when only the nominal
  |T20| + |T10| is known (missing rate 0). That is m6's reading of D-154 (plan §9.1); the S-1
  job prints the verdict at the realised n_m^60 beside it.
- **GREEN always counts.** **RadGraph counts**: its c_bar would mix in the unknown side-swap
  response, and D-154 says such a prediction counts.

L is counted as RadEval's ROUGE-L counts it: ``rouge_score`` tokens (lowercase, runs of
[a-z0-9]; stemming doesn't change the count) of the scored reference (whitespace-normalised,
``XXXX`` stripped; D-091, D-104). Drops are degradations (D-164): positive means the metric
registered the error.

Which references are eligible for each type needs the D-147 lexicon and string rules
(``analysis.positive_control_lexicon``, open; track ``tau-lexicon``). The job that reads
``references.jsonl``, applies them and writes a hashed ``refpool.json`` lands with them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from scipy.stats import norm

from vlsft.data.text import model_input_text, strip_xxxx

TYPES = ("laterality_swap", "false_positive", "false_negative")
PRIMARIES = ("rougeL_f1", "radgraph_partial", "green_sig_count")
_TOKEN = re.compile(r"[a-z0-9]+")


def rouge_len(text: str) -> int:
    """Tokens ROUGE-L sees in the scored form of ``text``."""
    return len(_TOKEN.findall(strip_xxxx(model_input_text(text)).lower()))


def drop(kind: str, length: int) -> float:
    """ROUGE-L F drop for one edit to an output equal to its reference of ``length`` tokens."""
    if length < 1:
        raise ValueError("an eligible reference has at least one token")
    if kind == "laterality_swap":
        return 1.0 / length
    if kind == "false_positive":
        if length < 2:
            raise ValueError("deleting a negation token needs at least two tokens")
        return 1.0 / (2 * length - 1)
    if kind == "false_negative":
        return 1.0 / (2 * length + 1)
    raise ValueError(f"unknown perturbation type {kind!r}; known {TYPES}")


def c_bar(lengths: Mapping[str, Sequence[int]]) -> float | None:
    """Mean per-case drop over the equal-thirds mix; None when any type's pool is empty."""
    means = []
    for kind in TYPES:
        pool = list(lengths.get(kind, ()))
        if not pool:
            return None
        means.append(sum(drop(kind, n) for n in pool) / len(pool))
    return sum(means) / len(means)


def gate_z(alpha: float, n_primaries: int = 3) -> float:
    """Holm step 1's one-sided quantile (the strictest step; D-145, D-154)."""
    return float(norm.ppf(1.0 - alpha / n_primaries))


def predicted_lhs(cbar: float, n: int, rate: float, z: float) -> float:
    return rate * cbar - z * math.sqrt(rate * (1.0 - rate)) * cbar / math.sqrt(n)


def break_even(n: int, delta: float, rate: float, z: float) -> float:
    """The c_bar at which the predicted gate exactly meets delta (``inf`` if unreachable)."""
    if n <= 0:
        return math.inf
    denom = rate - z * math.sqrt(rate * (1.0 - rate)) / math.sqrt(n)
    if denom <= 0.0:
        return math.inf
    return delta / denom


def predictions(
    lengths: Mapping[str, Sequence[int]] | None,
    *,
    n60: int,
    margins: Mapping[str, float],
    rate: float,
    alpha: float,
) -> dict[str, dict[str, Any]]:
    """D-154's per-primary verdicts: ``counts`` is what S-1's trigger reads."""
    z = gate_z(alpha)
    out: dict[str, dict[str, Any]] = {
        "green_sig_count": {
            "verdict": "not_predicted",
            "counts": True,
            "reason": "D-154: GREEN always counts",
        },
        "radgraph_partial": {
            "verdict": "not_predicted",
            "counts": True,
            "reason": "D-154: the prediction depends on RadGraph's unknown side-swap response",
        },
    }
    delta = float(margins["rougeL_f1"])
    cb = c_bar(lengths) if lengths is not None else None
    if cb is None:
        out["rougeL_f1"] = {
            "verdict": "cannot_predict",
            "counts": True,
            "reason": "an empty eligible pool (D-154: a prediction that can't be made counts)",
        }
    else:
        lhs = predicted_lhs(cb, n60, rate, z)
        verdict = "pass" if lhs >= delta else "fail"
        out["rougeL_f1"] = {
            "verdict": verdict,
            "counts": verdict == "pass",
            "c_bar": cb,
            "lhs": lhs,
            "delta": delta,
            "break_even_c_bar": break_even(n60, delta, rate, z),
            "n60": n60,
            "z": z,
            "pool_sizes": {k: len(lengths[k]) for k in TYPES},
        }
    return {m: out[m] for m in PRIMARIES}


def predictions_from_cfg(
    cfg: Any, lengths: Mapping[str, Sequence[int]] | None, n60: int
) -> dict[str, dict[str, Any]]:
    """``predictions`` with D-146's margins, D-147's rate and D-145's alpha from the config."""
    return predictions(
        lengths,
        n60=n60,
        margins=cfg.get("analysis.margins.primary"),
        rate=float(cfg.get("analysis.positive_control")["rate"]),
        alpha=float(cfg.get("analysis.alpha")),
    )
