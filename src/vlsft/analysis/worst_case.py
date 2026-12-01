"""Worst-case sensitivity for missing GREEN outputs (D-080 item 7, D-279; G-32 O3+s & G-26).

Spec ``research/green_missing_g32_g26_choice.md`` and ``planning/analysis_plan.md`` §1.2, §6,
§7.2-§7.4:

- Trigger: any non-finite ``green_sig_count`` in any run/condition of the contrast.
- Imputation: per seed and per condition (BEFORE orientation and complete-case dropping), each
  missing ``green_sig_count`` is replaced by the ``quantile`` (default 95th percentile) of finite
  scored outputs in that condition and seed over the contrast's test cases.
- Holm & claims: both superiority (same direction; opposite direction => worst-case p = 1.0) and
  TOST equivalence enter Holm with ``max(complete_case_p, worst_case_p)`` over every claim-level
  component, and D-268's 95% column includes worst-case TOST legs. D-147's gate is not recomputed
  on the imputed set.
- Verdict: when complete-case alone would claim a difference or equivalence while worst-case /
  combined does not agree, the verdict reads ``"undetermined: not robust to missing outputs"``
  (keeping a robust superiority claim if only the margin part of P-6 is lost).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

from vlsft.analysis.table import Cell, Table, complete_cases
from vlsft.stats.errors import StatsError

GREEN_METRIC = "green_sig_count"
DEFAULT_QUANTILE = 0.95
MISSING_ROBUST_TEXT = "undetermined: not robust to missing outputs"


def impute_worst_case_column(
    values: np.ndarray, *, quantile: float = DEFAULT_QUANTILE
) -> np.ndarray:
    """Impute missing (non-finite) entries per seed using that seed's ``quantile`` of finite
    scores (higher = worse significant-error count, applied before Delta orientation)."""
    if not 0.0 < quantile <= 1.0:
        raise StatsError(f"worst_case_quantile must be in (0, 1], got {quantile!r}")
    out = np.array(values, dtype=float, copy=True)
    if out.ndim != 2:
        raise StatsError(f"expected (n, S) score matrix, got shape {out.shape}")
    for j in range(out.shape[1]):
        col = out[:, j]
        fin = np.isfinite(col)
        if fin.all():
            continue
        if not fin.any():
            raise StatsError(f"{GREEN_METRIC}: seed column {j} has no finite score for D-279")
        out[~fin, j] = float(np.percentile(col[fin], 100.0 * quantile))
    return out


def green_worst_case_data(
    table: Table,
    image: Cell,
    comparator: Cell,
    *,
    form: str | None = None,
    quantile: float = DEFAULT_QUANTILE,
) -> dict[str, Any] | None:
    """Return G-32 imputed raw/oriented arrays when any GREEN output is missing, else None."""
    raw_a = table.values(GREEN_METRIC, image, form)
    raw_b = table.values(GREEN_METRIC, comparator, form)
    ok = complete_cases(raw_a, raw_b)
    if bool(ok.all()):
        return None
    wc_a = impute_worst_case_column(raw_a, quantile=quantile)
    wc_b = impute_worst_case_column(raw_b, quantile=quantile)
    # LOWER_IS_BETTER orientation: positive Delta = comparator has more errors than image
    wc_delta = wc_b - wc_a
    return {
        "raw_a": raw_a,
        "raw_b": raw_b,
        "imputed_a": wc_a,
        "imputed_b": wc_b,
        "delta": wc_delta,
        "quantile": float(quantile),
        "n_complete": int(ok.sum()),
        "n_cases": int(raw_a.shape[0]),
        "n_missing_outputs_image": int((~np.isfinite(raw_a)).sum()),
        "n_missing_outputs_comparator": int((~np.isfinite(raw_b)).sum()),
    }


def same_direction(mean_cc: float, mean_wc: float) -> bool:
    """True iff complete-case and worst-case point estimates share the same non-zero sign."""
    return bool(
        np.isfinite(mean_cc)
        and np.isfinite(mean_wc)
        and mean_cc != 0.0
        and mean_wc != 0.0
        and (mean_cc > 0.0) == (mean_wc > 0.0)
    )


def worst_case_perm_rng(rng_perm: np.random.Generator) -> np.random.Generator:
    """Deterministic independent RNG derived from ``rng_perm`` without mutating the caller's."""
    return np.random.default_rng(int(copy.deepcopy(rng_perm).integers(0, 2**63 - 1)))


def reconcile_verdict(
    cc_words: Mapping[str, Any],
    comb_words: Mapping[str, Any],
    *,
    sig_models_comb: bool,
    sig_proc_comb: bool,
    within_proc_comb: bool,
    sig_proc_cc: bool,
    within_proc_cc: bool,
    same_dir: bool,
    sig_models_cc: bool = False,
) -> dict[str, Any]:
    """Reconcile complete-case vs D-279 combined wording (G-32 O3+s).

    If complete-case alone would claim superiority or equivalence and the combined/worst-case check
    does not preserve that models-level claim, emit ``MISSING_ROBUST_TEXT`` (counted as not
    rejected). For P-6 ``sig_within``, keep superiority when superiority remains robust in both
    views and only the ``< delta`` part drops out. For a D-209 ``degenerate`` metric whose
    constant nonzero superiority fails worst-case, keep the D-209 degenerate row (without the
    superiority clause) and note the withdrawal under D-279.
    """
    cc_row = cc_words["row"]
    comb_row = comb_words["row"]
    notes = list(comb_words["notes"])

    if cc_row in ("sig_both", "sig_models"):
        if not sig_models_comb:
            reason = (
                "worst-case direction reversed" if not same_dir else "under D-279 worst-case check"
            )
            notes.append(f"re-worded from '{cc_words['text']}' ({reason})")
            return {"row": "overridden", "text": MISSING_ROBUST_TEXT, "notes": notes}
        if cc_row == "sig_both" and not sig_proc_comb:
            notes.append("procedure superiority claim not robust to missing outputs")
        return {"row": comb_row, "text": comb_words["text"], "notes": notes}

    if cc_row == "sig_within":
        if not sig_models_comb:
            reason = (
                "worst-case direction reversed" if not same_dir else "under D-279 worst-case check"
            )
            notes.append(f"re-worded from '{cc_words['text']}' ({reason})")
            return {"row": "overridden", "text": MISSING_ROBUST_TEXT, "notes": notes}
        if comb_row in ("sig_both", "sig_models"):
            notes.append(f"margin statement removed: {MISSING_ROBUST_TEXT}")
        if sig_proc_cc and not sig_proc_comb:
            notes.append("procedure superiority claim not robust to missing outputs")
        if within_proc_cc and not within_proc_comb and comb_row == "sig_within":
            notes.append("procedure equivalence claim not robust to missing outputs")
        return {"row": comb_row, "text": comb_words["text"], "notes": notes}

    if cc_row in ("equiv_both", "equiv_models"):
        if comb_row not in ("equiv_both", "equiv_models", "sig_within"):
            notes.append(f"re-worded from '{cc_words['text']}' under D-279 worst-case check")
            return {"row": "overridden", "text": MISSING_ROBUST_TEXT, "notes": notes}
        if cc_row == "equiv_both" and comb_row == "equiv_models":
            notes.append("procedure equivalence claim not robust to missing outputs")
        return {"row": comb_row, "text": comb_words["text"], "notes": notes}

    if cc_row == "degenerate" and sig_models_cc and not sig_models_comb:
        reason = "worst-case direction reversed" if not same_dir else "under D-279 worst-case check"
        notes.append(f"superiority statement removed ({reason}): {MISSING_ROBUST_TEXT}")
        return {"row": comb_row, "text": comb_words["text"], "notes": notes}

    return {"row": comb_row, "text": comb_words["text"], "notes": notes}
