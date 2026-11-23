"""M1 spec §2.6: the D-105 near-duplicate audit (D-174 §4.9, §4.10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image

from fixtures import synth
from vlsft.data import near_dup as N


def img(seed: int, size=(80, 64)) -> Image.Image:
    return Image.fromarray(synth.picture(seed, size), mode="L")


def test_thumb_is_64x64_uint8_squashed() -> None:
    t = N.thumb(img(1, size=(120, 64)))  # landscape
    assert t.shape == (64, 64) and t.dtype == np.uint8


def test_ncc_self_is_one_and_symmetric() -> None:
    arrs = N.thumbs([img(1), img(2), img(3)])
    m = N.ncc_matrix(arrs)
    assert np.allclose(np.diag(m), 1.0)
    assert np.allclose(m, m.T)


def test_shifted_copy_scores_below_one() -> None:
    a = synth.picture(5, (80, 64))
    b = np.roll(a, 7, axis=1)
    m = N.ncc_matrix(N.thumbs([Image.fromarray(a), Image.fromarray(b)]))
    assert m[0, 1] < 0.999


def test_constant_image_gives_zero_not_nan() -> None:
    flat = Image.new("L", (80, 64), 128)
    m = N.ncc_matrix(N.thumbs([flat, img(1)]))
    assert np.isfinite(m).all() and m[0, 1] == 0.0


def test_audit_lists_candidates_then_top_extras() -> None:
    base = img(9)
    near = Image.fromarray(np.clip(np.asarray(base, dtype=np.int16) + 1, 0, 255).astype(np.uint8))
    images = [base, near] + [img(100 + k) for k in range(6)]
    uids = [50, 7] + [100 + k for k in range(6)]
    a = N.audit(uids, N.thumbs(images), None, extra_top=3)
    cands = [p for p in a.pairs if p["candidate"]]
    assert [(p["uid_a"], p["uid_b"]) for p in cands] == [(7, 50)]  # uid_a < uid_b
    assert len(a.pairs) == 1 + 3
    assert all(not p["candidate"] for p in a.pairs[1:])
    assert a.flagged_share == pytest.approx(2 / 8)
    assert a.alarm  # 25% > 5%


def test_phash_counts_are_reported() -> None:
    pytest.importorskip("imagehash")
    images = [img(1), img(1), img(2)]
    a = N.audit([1, 2, 3], N.thumbs(images), N.phash_bits(images))
    assert a.phash_le_max >= 1
    assert a.pairs[0]["phash_distance"] == 0


def test_verdicts_required_for_every_listed_pair(tmp_path: Path) -> None:
    pairs = [
        {"uid_a": 1, "uid_b": 2, "ncc": 0.99, "phash_distance": 0, "candidate": True, "verdict": ""}
    ]
    h = "ab" * 32
    head = N.VERDICT_HEADER + h + "\n"
    with pytest.raises(N.NearDupError, match="missing"):
        N.apply_verdicts(pairs, tmp_path / "none.csv", h)
    vf = tmp_path / "v.csv"
    vf.write_text(head + "uid_a,uid_b,verdict\n2,1,different\n", encoding="utf-8")
    out = N.apply_verdicts(pairs, vf, h)
    assert out[0]["verdict"] == "different"
    with pytest.raises(N.NearDupError, match="another pair list"):
        N.apply_verdicts(pairs, vf, "cd" * 32)
    vf.write_text(head + "uid_a,uid_b,verdict\n1,2,maybe\n", encoding="utf-8")
    with pytest.raises(N.NearDupError, match="not in"):
        N.apply_verdicts(pairs, vf, h)
    vf.write_text(
        head + "uid_a,uid_b,verdict\n1,2,same_acquisition\n5,6,different\n", encoding="utf-8"
    )
    with pytest.raises(N.NearDupError, match="not on the list"):
        N.apply_verdicts(pairs, vf, h)


def test_donor_rule_ignores_verdicts_but_respects_the_alarm() -> None:
    pairs = [
        {"uid_a": 1, "uid_b": 2, "candidate": True, "verdict": "different"},
        {"uid_a": 3, "uid_b": 4, "candidate": False, "verdict": "unsure"},
    ]
    assert N.donor_barred_pairs(pairs, alarm=False) == {(1, 2)}
    assert N.donor_barred_pairs(pairs, alarm=True) == set()


def test_pairs_round_trip_and_sheet(tmp_path: Path) -> None:
    pairs = [
        {"uid_a": 1, "uid_b": 2, "ncc": 0.99, "phash_distance": 3, "candidate": True, "verdict": ""}
    ]
    N.write_pairs(tmp_path / "p.csv", pairs)
    assert N.read_pairs(tmp_path / "p.csv") == pairs
    N.write_sheet(tmp_path / "s.html", pairs, {1: img(1), 2: img(2)})
    text = (tmp_path / "s.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in text and "0.9900" in text


def test_sheet_refuses_too_many_pairs(tmp_path: Path) -> None:
    pairs = [
        {
            "uid_a": i,
            "uid_b": i + 1,
            "ncc": 0.99,
            "phash_distance": 0,
            "candidate": True,
            "verdict": "",
        }
        for i in range(N.MAX_SHEET_PAIRS + 1)
    ]
    with pytest.raises(N.NearDupError, match="ask the user"):
        N.write_sheet(tmp_path / "s.html", pairs, {})


def test_summary_records_the_alarm() -> None:
    a = N.audit([1, 2, 3], N.thumbs([img(1), img(1), img(2)]), None)
    s = N.summary(a, 0.98)
    assert s["alarm"] is True and s["n_candidates"] == 1 and s["n_images"] == 3
