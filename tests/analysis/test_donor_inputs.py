"""D-255 items 1-3 (laptop parts): test donor maps, donor rows, nll donor conditions, grid log."""

from __future__ import annotations

import io

import numpy as np
import pytest

from vlsft import donor_maps, donor_rows, nll
from vlsft.data.cohort import Case


def _split_rows(n=24):
    rows = []
    for i in range(n):
        rows.append(
            {
                "uid": str(i + 1),
                "slice": "T20" if i % 3 else "T10",
                "group_id": str(i + 1),
                "label_normal": "True" if i % 2 else "False",
                "frontal_bytes_sha256": f"b{i}",
                "frontal_pixel_sha256": f"p{i}",
            }
        )
    rows.append(
        {
            **rows[0],
            "uid": "999",
            "slice": "V",
            "frontal_bytes_sha256": "bv",
            "frontal_pixel_sha256": "pv",
        }
    )
    return rows


def test_donor_maps_cover_the_test_set_with_opposite_and_same_labels(tmp_path) -> None:
    rows = _split_rows()
    label = {r["uid"]: r["label_normal"] == "True" for r in rows}
    rngs = {
        p: np.random.default_rng(7001 + k) for k, p in enumerate(("opposite_label", "same_label"))
    }
    maps = donor_maps.build_maps(rows, rngs)
    opp, same = maps["opposite_label"].pairs, maps["same_label"].pairs
    assert len(opp) == len(same) == 24  # V's case 999 is never a recipient (D-196 test only)
    assert all(label[str(p.recipient)] != label[str(p.donor)] for p in opp)
    assert all(label[str(p.recipient)] == label[str(p.donor)] for p in same)
    assert all(p.recipient != p.donor for p in opp + same)
    # the CSV round trip used by vlsft.nll and generation
    from vlsft import donors

    path = tmp_path / "m.csv"
    path.write_text(donors.donor_map_csv(maps["opposite_label"], 7001, "opposite_label"), "utf-8")
    back = donor_maps.read_map(path)
    assert {r: int(v["donor_uid"]) for r, v in back.items()} == {
        str(p.recipient): p.donor for p in opp
    }


def _case(uid: int, color: int) -> Case:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (color, color, color)).save(buf, format="PNG")
    return Case(
        uid=uid,
        findings=f"Findings {uid}.",
        impression=f"Impression {uid}.",
        impression_published=f"Impression {uid}.",
        mesh="normal",
        label_normal=True,
        mesh_stratum="normal",
        frontal=buf.getvalue(),
        frontal_bytes_sha256=str(uid),
        frontal_pixel_sha256=str(uid),
        frontal_width=32,
        frontal_height=32,
        lateral_bytes_sha256=None,
        lateral_pixel_sha256=None,
    )


def test_donor_row_keeps_the_recipient_text_and_takes_the_donor_image() -> None:
    a, b = _case(1, 10), _case(2, 200)
    row = donor_rows.donor_row(a, b, "A1")
    from vlsft import model as M

    own = M.make_rows([a], "A1", "real")[0]
    assert row["prompt"] == own["prompt"] and row["completion"] == own["completion"]
    assert row["images"][0].getpixel((0, 0)) == (200, 200, 200)  # the donor's X-ray
    assert row["donor_case_id"] == "2"
    with pytest.raises(donor_rows.DonorRowError):
        donor_rows.donor_row(a, a, "A1")  # no self-donor (D-039)
    with pytest.raises(donor_rows.DonorRowError):
        donor_rows.donor_row(a, b, "Bt")
    with pytest.raises(donor_rows.DonorRowError, match="no donor"):
        list(donor_rows.iter_donor_rows([a], "A1", {}, {"2": b}))


def test_nll_conditions_variants_and_grid_record() -> None:
    assert nll.resolve_condition("A1", "opposite_label") == "opposite_label"
    with pytest.raises(SystemExit):
        nll.resolve_condition("Bt", "same_label")
    assert nll.variant_code("opposite_label") == "mism-opp"
    assert nll.variant_code("same_label") == "mism-same"
    assert nll.variant_code("no_image") == "noimg"
    assert nll.SLICES["T"] == ("T20", "T10")
    batch = {"image_grid_thw": np.array([[1, 22, 30]]), "input_ids": np.array([[5, 7, 7, 7, 9]])}
    assert nll.grid_record({"case_id": "3"}, batch, 7) == ["3", 1, 22, 30, 3]
    assert nll.grid_record({"case_id": "3"}, {"input_ids": np.array([[5]])}, 7) == [
        "3",
        "",
        "",
        "",
        0,
    ]
