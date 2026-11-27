"""D-147 positive control (vlsft.positive_control; D-197, D-198, D-212; track m6). Light.

The 40 golden rows are DLProject ``research/d147_lexicon_choice.md`` §7 (v2.2), each with its
expected eligibility and edited output; the properties are the reference ``selftest``'s.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vlsft import positive_control as pc
from vlsft.seeds import stream
from vlsft.train import load_cfg

REPO = Path(__file__).resolve().parents[1]
S = None  # "(same)": the reference equals the output

GOLDEN = [  # (row, type, output, reference, edited output or None)
    (1, "fp1", "No pneumothorax.", "No pneumothorax or pleural effusion.", "Pneumothorax."),
    (
        2,
        "fp1",
        "1. No evidence of pneumonia. 2. Cardiomegaly.",
        "No pneumonia. Cardiomegaly.",
        "1. Evidence of pneumonia. 2. Cardiomegaly.",
    ),
    (
        3,
        "fp1",
        "There is no focal consolidation.",
        "No focal airspace consolidation.",
        "There is focal consolidation.",
    ),
    (4, "fp1", "No pleural effusion or pneumothorax.", S, None),
    (5, "fp1", "No pericardial effusion.", S, None),
    (6, "fp1", "No new consolidation.", S, None),
    (7, "fp1", "No pneumothorax.", "Small right pneumothorax.", None),
    (
        8,
        "fp2",
        "No acute cardiopulmonary abnormality.",
        "No acute cardiopulmonary process.",
        "Acute cardiopulmonary abnormality.",
    ),
    (
        9,
        "fp2",
        "Negative for acute cardiopulmonary disease.",
        "No active disease.",
        "Acute cardiopulmonary disease.",
    ),
    (
        10,
        "fp2",
        "There is no evidence of acute cardiopulmonary disease.",
        "No acute disease.",
        "There is evidence of acute cardiopulmonary disease.",
    ),
    (
        11,
        "fp2",
        "No acute cardiopulmonary abnormality.",
        "Right lower lobe pneumonia. No acute osseous abnormality.",
        None,
    ),
    (
        12,
        "fp2",
        "No acute cardiopulmonary abnormality.",
        "Cardiomegaly. No acute cardiopulmonary abnormality.",
        None,
    ),
    (13, "fp2", "No acute osseous abnormality.", "No acute bony findings.", None),
    (
        14,
        "fp2",
        "Stable cardiomegaly without acute cardiopulmonary abnormality.",
        "No acute cardiopulmonary abnormality.",
        None,
    ),
    (
        15,
        "fn",
        "Cardiomegaly. No acute pulmonary disease.",
        "Cardiomegaly.",
        "No cardiomegaly. No acute pulmonary disease.",
    ),
    (
        16,
        "fn",
        "Right pleural effusion.",
        "Small right pleural effusion.",
        "No right pleural effusion.",
    ),
    (17, "fn", "Left pleural effusion.", "Right pleural effusion.", None),
    (18, "fn", "Mild cardiomegaly.", "Cardiomegaly.", None),
    (19, "fn", "Small right pneumothorax.", "Right pneumothorax is not seen.", None),
    (20, "fn", "Stable cardiomegaly.", "Cardiomegaly.", None),
    (21, "fn", "Resolution of left lower lobe pneumonia.", "Left lower lobe pneumonia.", None),
    (22, "lat", "Right upper lobe pneumonia.", S, "Left upper lobe pneumonia."),
    (
        23,
        "lat",
        "Small left pleural effusion. No pneumothorax.",
        "Left pleural effusion.",
        "Small right pleural effusion. No pneumothorax.",
    ),
    (24, "lat", "Right pneumothorax.", "Right rib fracture.", None),
    (
        25,
        "lat",
        "Right lower lobe pneumonia. Small right pleural effusion.",
        "Right lower lobe pneumonia. Right pleural effusion.",
        None,
    ),
    (26, "lat", "Improved left lower lobe pneumonia.", S, None),
    (27, "lat", "Right middle lobe pneumonia.", S, None),
    (
        28,
        "lat",
        "Bibasilar atelectasis, left greater than right.",
        "Left basilar atelectasis.",
        None,
    ),
    (29, "lat", "No right pneumothorax. Cardiomegaly.", "No right pneumothorax.", None),
    (30, "fn", "Cardiomegaly. Enlarged heart.", "Cardiomegaly.", None),
    (31, "fp1", "No pneumothorax. Pneumothorax not seen.", "No pneumothorax.", None),
    (32, "fn", "Pneumothorax is large.", S, None),
    (33, "fn", "Pleural effusion not evident.", "Pleural effusion.", None),
    (
        34,
        "fp2",
        "No acute cardiopulmonary abnormality. No acute disease.",
        "No acute disease.",
        None,
    ),
    (35, "fp1", "No cardiomegaly. Pulmonary edema.", "Cardiomegaly with edema resolved.", None),
    (36, "lat", "Left PICC tip in SVC with atelectasis.", S, None),
    (37, "fn", "Mass effect.", S, None),
    (38, "fn", "Atelectasis.", "Atelectasis or scarring, no effusion.", None),
    (39, "lat", "Opacities at the lateral left base.", S, "Opacities at the lateral right base."),
    (40, "lat", "7 mm right upper lobe lung nodule.", S, "7 mm left upper lobe lung nodule."),
]


@pytest.fixture(scope="module")
def rules() -> pc.Rules:
    cfg = load_cfg("A1")
    return pc.Rules(pc.load_lexicon(REPO, cfg.get("analysis.positive_control_lexicon")))


@pytest.mark.parametrize(
    ("row", "kind", "out", "ref", "edited"), GOLDEN, ids=[f"row{g[0]}" for g in GOLDEN]
)
def test_golden_rows(
    rules: pc.Rules, row: int, kind: str, out: str, ref: str | None, edited: str | None
) -> None:
    sites = rules.eligible(out, out if ref is None else ref)[kind]
    assert bool(sites) == (edited is not None), f"row {row} eligibility"
    if edited is not None:
        assert rules.apply(out, sites[0]) == edited


def test_lexicon_pin_is_checked() -> None:
    cfg = load_cfg("A1")
    pin = dict(cfg.get("analysis.positive_control_lexicon"))
    pin["sha256"] = "0" * 64
    with pytest.raises(pc.LexiconError):
        pc.load_lexicon(REPO, pin)


def test_golden_rng_vector_through_the_seed_helper() -> None:
    # §5 item 16: positive_control / injection = SeedSequence(7005, spawn_key=(0,)); NumPy recorded
    g = stream(load_cfg("A1"), "positive_control", "injection")
    assert (g.permutation(962)[:10].tolist(), int(g.integers(2))) == pc.GOLDEN_PERM_962
    ref = np.random.default_rng(np.random.SeedSequence(7005, spawn_key=(0,)))
    g2 = stream(load_cfg("A1"), "positive_control", "injection")
    assert g2.permutation(50).tolist() == ref.permutation(50).tolist()


def test_quotas_match_the_spec() -> None:
    assert pc.quotas(962, 0.10) == (97, {"fp1": 33, "fn": 32, "lat": 32})
    assert pc.quotas(640, 0.10) == (64, {"fp1": 22, "fn": 21, "lat": 21})


def _cases(n: int) -> list[tuple[str, str, str]]:
    """n synthetic cases cycling the golden rows (output, reference), with distinct uids."""
    out = []
    for i in range(n):
        _, _, o, r, _ = GOLDEN[i % len(GOLDEN)]
        out.append((f"{1000 + i}", o, o if r is None else r))
    return out


def _rng() -> np.random.Generator:
    return stream(load_cfg("A1"), "positive_control", "injection")


@pytest.mark.parametrize("n", [640, 962])
def test_assign_is_deterministic_order_free_and_generic_last(rules: pc.Rules, n: int) -> None:
    cases = _cases(n)
    a, sa = pc.assign(rules, cases, _rng(), 0.10)
    b, _ = pc.assign(rules, list(reversed(cases)), _rng(), 0.10)
    assert a == b
    eligible = {u: rules.eligible(o, r) for u, o, r in cases}
    if sa["achieved"]["fp2"]:
        for u, el in eligible.items():
            assert u in a or not (el["fp1"] or el["fn"] or el["lat"]), (
                f"generic used while {u} unused"
            )
    n_eligible = sum(1 for el in eligible.values() if any(el.values()))
    assert len(a) == min(sa["n_inj"], n_eligible)
    for e in a.values():  # exactly one edit, and it changes the text
        assert e.edited != e.original


def test_assign_refuses_repeated_uids(rules: pc.Rules) -> None:
    with pytest.raises(ValueError, match="unique"):
        pc.assign(rules, [("1", "x", "x"), ("1", "y", "y")], _rng(), 0.10)


def test_read_sample_takes_ten_per_type_and_tier(rules: pc.Rules) -> None:
    edits, _ = pc.assign(rules, _cases(962), _rng(), 0.10)
    rng = stream(load_cfg("A1"), "positive_control", "read_sample")
    sample = pc.read_sample(edits, rng)
    per = {t: sum(e.kind == t for e in sample) for t in pc.READ_ORDER}
    have = {t: sum(e.kind == t for e in edits.values()) for t in pc.READ_ORDER}
    assert per == {t: min(10, have[t]) for t in pc.READ_ORDER}
    again = pc.read_sample(edits, stream(load_cfg("A1"), "positive_control", "read_sample"))
    assert again == sample
