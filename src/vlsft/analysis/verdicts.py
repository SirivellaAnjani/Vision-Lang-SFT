"""Verdict-to-wording table (plan section 7.2a; D-130, D-146, D-147, D-080 item 7, D-209, D-240,
D-242, D-257, P-6).

One function turns a metric's decided results into the reported wording. The wording strings are
copied from the plan's table; ``[metric]`` and ``δ`` are filled in. Inputs are the decided facts
only (significance at each claim level, each TOST verdict, the gate at each family's step level),
so the table can be tested row by row.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

METRIC_NAMES = {
    "rougeL_f1": "ROUGE-L F1",
    "radgraph_partial": "RadGraph partial reward",
    "green_sig_count": "GREEN clinically significant error count",
}

# Case-level TOST verdict strings from vlsft.stats.multiplicity.holm_tost / contrast.
EQUIVALENT = "equivalent"
DISAGREE = "undetermined_method_disagreement"
DEGENERATE = "degenerate_undetermined"


def metric_name(metric: str) -> str:
    return METRIC_NAMES.get(metric, metric)


def strict_note(strict: Mapping[str, Any] | None) -> str:
    """'(strict tier: …)' filler: whether the step-level intervals lie within the strict tier."""
    if not strict:
        return "strict tier: not computed"
    return f"strict tier δ = {strict['delta']:g}: " + (
        "also within" if strict["within"] else "not within"
    )


def wording(
    metric: str,
    *,
    delta: float,
    sig_models: bool,
    sig_procedure: bool,
    tost_models: str,
    within_procedure: bool,
    gate_models: Mapping[str, Any] | None,
    gate_procedure: Mapping[str, Any] | None,
    strict: Mapping[str, Any] | None = None,
    degenerate_note: str = "",
    untrusted: bool = False,
    override: str | None = None,
) -> dict[str, Any]:
    """The §7.2a row for one metric of one contrast.

    ``tost_models``: the case-level TOST verdict at the "these models" family's step
    (``equivalent``,
    ``undetermined_method_disagreement``, ``not_shown_equivalent``, ``not_tested_holm_stopped``,
    ``degenerate_undetermined``, ``untrusted_not_rejected``). ``within_procedure``: the
    procedure family's equivalence passed (case-level TOSTs and the MoM interval at that family's
    step). ``gate_*``: the D-147 gate at each family's step level (``passed``, ``wording``) or
    None when it was not run. ``override``: a pre-decided re-wording that replaces a pass (D-242's
    "undetermined: not robust to zero-entity references"), applied by the caller's rule."""
    name = metric_name(metric)
    notes: list[str] = []
    if untrusted:
        notes.append("untrustworthy judge result: counted as not significant (D-080 item 7)")
    if tost_models == DEGENERATE:
        row = "degenerate"
        text = degenerate_note or f"degenerate, undetermined ({name}; D-209)"
        if sig_models:
            text += f"; {name} differed with vs without the image for these five models"
        return {"row": row, "text": text, "notes": notes}
    within_models = tost_models == EQUIVALENT
    gm = bool(gate_models and gate_models.get("passed"))
    gp = bool(gate_procedure and gate_procedure.get("passed"))
    lexical = " (a lexical statement only)" if metric == "rougeL_f1" else ""
    pc = ""
    if gate_models and gate_models.get("pass_wording"):
        pc = f" ({gate_models['pass_wording']})"
    if sig_models and within_models and gm:
        row, text = "sig_within", f"{name} differed with vs without the image, by less than δ"
    elif sig_models and sig_procedure:
        row = "sig_both"
        text = (
            f"{name} differed with vs without the image, for these five models and for the "
            "procedure"
        )
    elif sig_models:
        row = "sig_models"
        text = (
            f"{name} differed with vs without the image for these five models; "
            "undetermined for the procedure"
        )
    elif tost_models == DISAGREE:
        row, text = "intervals_disagree", "undetermined"
    elif within_models and not gm:
        row, text = "gate_fail", "undetermined: insensitive at δ"
        if gate_models and gate_models.get("fail_wording"):
            text = gate_models["fail_wording"]
    elif within_models and within_procedure and gp:
        row = "equiv_both"
        text = (
            f"mean {name} changes by < δ{pc}, for these five models and for the procedure "
            f"({strict_note(strict)}){lexical}"
        )
    elif within_models:
        row = "equiv_models"
        text = (
            f"mean {name} changes by < δ{pc} for these five models ({strict_note(strict)})"
            f"{lexical}; undetermined for the procedure"
        )
    else:
        row = "neither"
        text = "neither a difference nor a change smaller than δ could be shown (undetermined)"
    if override and row in ("sig_within", "equiv_both", "equiv_models"):
        notes.append(f"re-worded from '{text}' by a pre-specified condition")
        row, text = "overridden", override
    text = text.replace("δ", f"δ = {delta:g}")
    return {"row": row, "text": text, "notes": notes}


def ci95_note(
    level: float, interval_step: tuple[float, float], ci95: tuple[float, float], delta: float
) -> dict[str, Any]:
    """D-257: whether the two-sided 95% interval also lies within ±δ (descriptive only)."""
    within95 = -delta < ci95[0] and ci95[1] < delta
    within_step = -delta < interval_step[0] and interval_step[1] < delta
    note = ""
    if within_step and not within95 and level < 0.95:
        note = "within ±δ at the planned 90% level, not at 95%"
    return {"within_delta_95": bool(within95), "note": note}
