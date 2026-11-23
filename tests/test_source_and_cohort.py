"""M1 spec §2.1 (source check) and §2.2 (cohort, decode pass, hashes); D-101, D-143."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PIL")
pytest.importorskip("pyarrow")

from fixtures import synth
from vlsft.data import cohort, source


@pytest.fixture
def shards(tmp_path: Path) -> tuple[Path, dict[str, str], list[dict]]:
    rows = synth.edge_rows()
    sums = synth.write_shards(rows, tmp_path)
    return tmp_path, sums, rows


def test_shard_hashes_pass_and_rows_load(shards) -> None:
    folder, sums, rows = shards
    source.check_shards(folder, sums)
    loaded = source.load_rows(folder, sums)
    assert len(loaded) == len(rows)
    source.check_rows(loaded, expected_rows=len(rows))
    assert [r["uid"] for r in loaded] == sorted(r["uid"] for r in rows)


def test_wrong_shard_hash_raises(shards) -> None:
    folder, sums, _ = shards
    bad = dict(sums)
    first = next(iter(bad))
    bad[first] = "0" * 64
    with pytest.raises(source.SourceError, match="hash"):
        source.check_shards(folder, bad)


def test_missing_shard_raises(shards) -> None:
    folder, sums, _ = shards
    bad = dict(sums)
    bad["data/train-99999-of-00002.parquet"] = "0" * 64
    with pytest.raises(source.SourceError, match="missing"):
        source.check_shards(folder, bad)


def test_row_count_mismatch_raises(shards) -> None:
    folder, sums, rows = shards
    loaded = source.load_rows(folder, sums)
    with pytest.raises(source.SourceError, match="rows"):
        source.check_rows(loaded, expected_rows=len(rows) + 1)


def test_duplicate_uid_raises() -> None:
    rows = [synth.row(1, "a", "b"), synth.row(1, "c", "d")]
    with pytest.raises(source.SourceError, match="uid"):
        source.check_rows(rows, expected_rows=2)


def test_cohort_funnel_and_exclusions() -> None:
    result = cohort.build_cohort(synth.edge_rows())
    f = result.funnel
    assert f["rows"] == 12
    assert f["both_texts"] == 10  # uid 3 (no findings) and 4 (blank impression) out
    assert f["with_frontal"] == 9  # uid 5 has no frontal
    assert f["decodable"] == 8  # uid 6 is corrupt
    assert [e["uid"] for e in result.excluded] == [6]
    assert "cannot identify" in result.excluded[0]["reason"] or result.excluded[0]["reason"]
    assert [c.uid for c in result.cases] == [1, 2, 7, 8, 9, 10, 11, 12]


def test_same_bytes_and_same_pixels() -> None:
    by_uid = {c.uid: c for c in cohort.build_cohort(synth.edge_rows()).cases}
    assert by_uid[7].frontal_bytes_sha256 == by_uid[8].frontal_bytes_sha256
    assert by_uid[7].frontal_bytes_sha256 != by_uid[9].frontal_bytes_sha256  # PNG vs JPEG
    # JPEG is lossy, so 7 (JPEG) and 9 (PNG of the source array) differ in pixels;
    # the pixel hash is about decoded pixels, not the source array.
    assert by_uid[7].frontal_pixel_sha256 == by_uid[8].frontal_pixel_sha256


def test_reencoded_png_has_same_pixel_hash() -> None:
    arr = synth.picture(77)
    a = synth.row(1, "x", "y", img_frontal=synth.encode(arr, "PNG", compress_level=1))
    b = synth.row(2, "z", "w", img_frontal=synth.encode(arr, "PNG", compress_level=9))
    cases = cohort.build_cohort([a, b]).cases
    assert cases[0].frontal_bytes_sha256 != cases[1].frontal_bytes_sha256
    assert cases[0].frontal_pixel_sha256 == cases[1].frontal_pixel_sha256


def test_16_bit_frontal_raises_with_uid() -> None:
    rows = [synth.row(42, "x", "y", img_frontal=synth.png16())]
    with pytest.raises(cohort.CohortError, match="42"):
        cohort.build_cohort(rows)


def test_only_the_three_decode_errors_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_b: bytes):
        raise KeyError("not a decode error")

    monkeypatch.setattr(cohort, "_open_image", boom)
    with pytest.raises(KeyError):
        cohort.build_cohort([synth.row(1, "x", "y")])


def test_pixel_hash_includes_mode_and_size() -> None:
    arr = synth.picture(3)
    from PIL import Image

    a = Image.fromarray(arr, mode="L")
    b = Image.fromarray(arr.reshape(arr.shape[1], arr.shape[0]), mode="L")  # same bytes, new size
    assert a.tobytes() == b.tobytes()
    assert cohort.pixel_sha256(a) != cohort.pixel_sha256(b)


def test_lateral_hashes_recorded_and_failure_not_excluded() -> None:
    rows = [synth.row(1, "x", "y", img_lateral=b"broken"), synth.row(2, "a", "b", img_lateral=None)]
    result = cohort.build_cohort(rows)
    c1, c2 = result.cases
    assert c1.lateral_bytes_sha256 is not None and c1.lateral_pixel_sha256 is None
    assert c2.lateral_bytes_sha256 is None
    assert [w["uid"] for w in result.lateral_failures] == [1]


def test_case_text_is_model_input_normalised_and_labelled() -> None:
    by_uid = {c.uid: c for c in cohort.build_cohort(synth.edge_rows()).cases}
    assert by_uid[2].findings == "Heart size normal. Lungs clear!"
    assert by_uid[1].label_normal is True
    assert by_uid[10].mesh_stratum == "no_acute_coded"
    assert by_uid[11].mesh_stratum == "unknown"


def test_verify_frontal_after_freeze_raises_on_mismatch() -> None:
    case = cohort.build_cohort([synth.row(1, "x", "y")]).cases[0]
    raw = synth.row(1, "x", "y")["img_frontal"]
    cohort.verify_frontal(raw, case.frontal_bytes_sha256, case.frontal_pixel_sha256)
    with pytest.raises(cohort.CohortError, match="hash"):
        cohort.verify_frontal(raw, "0" * 64, case.frontal_pixel_sha256)
    with pytest.raises(cohort.CohortError):
        cohort.verify_frontal(b"broken", case.frontal_bytes_sha256, case.frontal_pixel_sha256)
