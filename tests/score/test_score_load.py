"""T-LOAD-1-6 and the reference/pairs readers (M5 spec §3.1, §3.10, §6; D-081, D-114, D-174)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _score_helpers import gen_row, ref_row, write_jsonl
from vlsft_score import load

from vlsft.config import MissingValueError
from vlsft.frozen import sha256_file
from vlsft.schema import SchemaError


def refs_file(tmp_path: Path, rows: list[dict]) -> Path:
    folder = tmp_path / "split-v1"
    folder.mkdir()
    write_jsonl(folder / "references.jsonl", rows)
    return folder


REFS = {
    "CXR1": ref_row("CXR1", "No acute  disease."),
    "CXR2": ref_row("CXR2", "Heart XXXX normal."),
    "CXR3": ref_row("CXR3", "Clear lungs.", "T20"),
    "CXR4": ref_row("CXR4", "Clear.", "T10"),
}


def two_case_file(tmp_path: Path, name: str, **over) -> Path:
    rows = [gen_row(case_id="CXR1", **over), gen_row(case_id="CXR2", **over)]
    return write_jsonl(tmp_path / name, rows)


# ------------------------------------------------------------------------------- T-LOAD-1..3


def test_wrong_schema_version_raises(tmp_path: Path) -> None:
    p = write_jsonl(tmp_path / "g.jsonl", [gen_row(schema_version=99)])
    with pytest.raises(SchemaError, match="schema_version"):
        load.load_generation_files([p])


def test_v2_two_view_generations_load_cleanly(tmp_path: Path) -> None:
    rows = [
        gen_row(
            schema_version=2,
            arm="A27",
            case_id="CXR1",
            frontal_image_id="front_sha_1",
            lateral_image_id="lat_sha_1",
            n_views=2,
        ),
        gen_row(
            schema_version=2,
            arm="A27",
            case_id="CXR2",
            frontal_image_id="front_sha_2",
            lateral_image_id=None,
            n_views=1,
        ),
    ]
    p = write_jsonl(tmp_path / "g_v2.jsonl", rows)
    loaded, infos = load.load_generation_files([p])
    assert len(loaded) == 2 and infos[0].rows == 2
    assert [r["n_views"] for r in loaded] == [2, 1]


def test_duplicate_key_in_a_file_raises(tmp_path: Path) -> None:
    p = write_jsonl(tmp_path / "g.jsonl", [gen_row(), gen_row(output="other")])
    with pytest.raises(load.LoadError, match="I-L2"):
        load.load_generation_files([p])


def test_case_sets_must_match_across_arms(tmp_path: Path) -> None:
    a = two_case_file(tmp_path, "a.jsonl")
    b = write_jsonl(tmp_path / "b.jsonl", [gen_row(arm="Bt", run_id="pilot-gen-Bt-x")])
    with pytest.raises(load.LoadError, match="I-L3"):
        load.load_generation_files([a, b])


def test_case_sets_must_match_across_conditions(tmp_path: Path) -> None:
    rows = [
        gen_row(case_id="CXR1"),
        gen_row(case_id="CXR2"),
        gen_row(case_id="CXR1", input_condition="no_image"),
    ]
    with pytest.raises(load.LoadError, match="I-L3"):
        load.load_generation_files([write_jsonl(tmp_path / "g.jsonl", rows)])


def test_case_sets_must_match_across_donor_passes(tmp_path: Path) -> None:
    def donor(case: str, dpass: str) -> dict:
        return gen_row(
            case_id=case, input_condition="donor", donor_pass=dpass, donor_case_id="CXR9"
        )

    rows = [
        donor("CXR1", "opposite_label"),
        donor("CXR2", "opposite_label"),
        donor("CXR1", "same_label"),
    ]
    with pytest.raises(load.LoadError, match="I-L3"):
        load.load_generation_files([write_jsonl(tmp_path / "g.jsonl", rows)])


def test_good_files_load_with_counts_and_hashes(tmp_path: Path) -> None:
    a = two_case_file(tmp_path, "a.jsonl")
    b = two_case_file(tmp_path, "b.jsonl", arm="Bt", run_id="pilot-gen-Bt-x")
    rows, infos = load.load_generation_files([a, b])
    assert len(rows) == 4
    assert [(i.rows, i.sha256) for i in infos] == [(2, sha256_file(a)), (2, sha256_file(b))]


# ------------------------------------------------------------------------------- T-LOAD-4..5


def test_case_missing_from_references_raises() -> None:
    rows = [gen_row(case_id="CXR7")]
    with pytest.raises(load.LoadError, match="I-L4"):
        load.check_references(rows, REFS, scheme=None)


def test_split_mismatch_raises() -> None:
    with pytest.raises(load.LoadError, match="I-L4"):
        load.check_references([gen_row(case_id="CXR3", split="V")], REFS, scheme=None)


def test_t_slices_follow_the_final_scheme() -> None:
    t20 = gen_row(case_id="CXR3", split="T")
    t10 = gen_row(case_id="CXR4", split="T")
    # Pending (D-114): either T slice counts as T; which one is recorded.
    assert load.check_references([t20, t10], REFS, scheme=None) == {"T20": 1, "T10": 1}
    assert load.check_references([t20, t10], REFS, scheme="60_10_30") == {"T20": 1, "T10": 1}
    # 70/10/20: T10 is training (M1 spec S2), so a T row on a T10 case is a mismatch.
    assert load.check_references([t20], REFS, scheme="70_10_20") == {"T20": 1}
    with pytest.raises(load.LoadError, match="I-L4"):
        load.check_references([t10], REFS, scheme="70_10_20")
    r10 = gen_row(case_id="CXR4", split="R")
    assert load.check_references([r10], REFS, scheme="70_10_20") == {}
    with pytest.raises(load.LoadError, match="I-L4"):
        load.check_references([r10], REFS, scheme="60_10_30")
    with pytest.raises(ValueError, match="scheme"):
        load.allowed_slices("T", "50_50")


def test_final_scheme_reads_pending_as_none() -> None:
    class Cfg:
        def __init__(self, value):
            self.value = value

        def get(self, key: str):
            assert key == "split.final_scheme"
            if self.value is None:
                raise MissingValueError("split.final_scheme is ???")
            return self.value

    assert load.final_scheme(Cfg(None)) is None
    assert load.final_scheme(Cfg("70_10_20")) == "70_10_20"
    with pytest.raises(ValueError, match="scheme"):
        load.final_scheme(Cfg("80_10_10"))


# --------------------------------------------------------------------------------- T-LOAD-6


def test_bad_last_row_raises_before_returning(tmp_path: Path) -> None:
    rows = [gen_row(case_id=f"C{i}") for i in range(50)] + [gen_row(case_id="Z", seed=True)]
    p = write_jsonl(tmp_path / "g.jsonl", rows)
    with pytest.raises(SchemaError, match=r"g\.jsonl:51"):
        load.load_generation_files([p])


# ------------------------------------------------------------------------- references, pairs


def test_read_references_keeps_text_as_published(tmp_path: Path) -> None:
    folder = refs_file(tmp_path, list(REFS.values()))
    refs = load.read_references(folder)
    assert refs["CXR1"]["impression"] == "No acute  disease."
    assert set(refs) == set(REFS)


@pytest.mark.parametrize(
    "rows",
    [
        [ref_row("A", "x"), ref_row("A", "y")],
        [{"case_id": "A", "slice": "V", "impression": "x"}],
        [{**ref_row("A", "x"), "extra": 1}],
        [ref_row("A", "x", "Q")],
    ],
    ids=["duplicate", "missing_field", "unknown_field", "bad_slice"],
)
def test_read_references_rejects_bad_tables(tmp_path: Path, rows: list[dict]) -> None:
    with pytest.raises(load.LoadError):
        load.read_references(refs_file(tmp_path, rows))


def test_read_references_reads_m1s_integer_ids(tmp_path: Path) -> None:
    """The frozen split-v1 file is written by M1 with integer case_id and group_id (D-182);
    the loader keys it by str(uid), the same key generation rows carry (str(c.uid))."""
    from vlsft.data.split import references_jsonl_text

    folder = tmp_path / "split-v1"
    folder.mkdir()
    rows = [
        {"case_id": 4, "slice": "V", "impression": "No acute disease.", "group_id": 17},
        {"case_id": 12, "slice": "R", "impression": "Effusion.", "group_id": 3},
    ]
    (folder / load.REFERENCES_FILE).write_text(references_jsonl_text(rows), encoding="utf-8")
    assert '"case_id": 4' in (folder / load.REFERENCES_FILE).read_text(encoding="utf-8")
    refs = load.read_references(folder)
    assert set(refs) == {"4", "12"}
    assert refs["4"]["case_id"] == "4" and refs["4"]["group_id"] == "17"
    load.check_references([gen_row(case_id="4", split="V")], refs, None)  # the join finds it


@pytest.mark.parametrize(
    "rows",
    [
        [{"case_id": True, "slice": "V", "impression": "x", "group_id": 1}],
        [{"case_id": 4.0, "slice": "V", "impression": "x", "group_id": 1}],
        [{"case_id": 4, "slice": "V", "impression": 7, "group_id": 1}],
        [
            {"case_id": 4, "slice": "V", "impression": "x", "group_id": 1},
            {"case_id": "4", "slice": "V", "impression": "y", "group_id": 1},
        ],
    ],
    ids=["bool_id", "float_id", "int_impression", "duplicate_after_normalising"],
)
def test_read_references_rejects_other_id_types(tmp_path: Path, rows: list[dict]) -> None:
    with pytest.raises(load.LoadError):
        load.read_references(refs_file(tmp_path, rows))


def test_load_pairs(tmp_path: Path) -> None:
    rows = [
        {"pair_id": "p1", "reference": "Left effusion.", "output": "Right effusion.", "label": "s"},
        {"pair_id": "p2", "reference": "A.", "output": "", "label": "empty", "case_id": "CXR1"},
    ]
    rows[1].update(arm="A1", seed=1000)
    p = write_jsonl(tmp_path / "pairs.jsonl", rows)
    pairs, info = load.load_pairs(p)
    assert [x["pair_id"] for x in pairs] == ["p1", "p2"]
    assert pairs[0]["case_id"] is None and pairs[1]["seed"] == 1000
    assert info.sha256 == sha256_file(p) and info.rows == 2


@pytest.mark.parametrize(
    "rows",
    [
        [{"pair_id": "p", "reference": "a", "output": "b", "label": "x"}] * 2,
        [{"pair_id": "p", "reference": "a", "output": "b"}],
        [{"pair_id": "p", "reference": "a", "output": "b", "label": "x", "colour": 1}],
        [{"pair_id": "p", "reference": "a", "output": 3, "label": "x"}],
    ],
    ids=["duplicate", "missing", "unknown", "type"],
)
def test_load_pairs_rejects_bad_rows(tmp_path: Path, rows: list[dict]) -> None:
    with pytest.raises(load.LoadError):
        load.load_pairs(write_jsonl(tmp_path / "pairs.jsonl", rows))


def test_image_only_rows_are_plumbing_only() -> None:
    assert load.is_plumbing_only(gen_row(input_condition="image_only"))
    assert not load.is_plumbing_only(gen_row())


def test_jsonl_rows_are_plain_dicts(tmp_path: Path) -> None:
    p = two_case_file(tmp_path, "a.jsonl")
    rows, _ = load.load_generation_files([p])
    assert json.loads(json.dumps(rows[0])) == rows[0]


def test_same_arm_seed_case_in_two_files_raises(tmp_path: Path) -> None:  # S4 F-12
    a = two_case_file(tmp_path, "a.jsonl")
    b = two_case_file(tmp_path, "b.jsonl", run_id="pilot-gen-A1-copy")
    with pytest.raises(load.LoadError, match="across files"):
        load.load_generation_files([a, b])


def test_repo_final_scheme_scores_like_pending() -> None:
    """D-196 fixed 60/10/30: the allowed slices are those the pending value already allowed."""
    import yaml

    base = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
    value = yaml.safe_load(base.read_text(encoding="utf-8"))["split"]["final_scheme"]["value"]
    assert value == "60_10_30" and value in load.SCHEMES
    for split in ("T", "R", "V"):
        assert load.allowed_slices(split, value) == load.allowed_slices(split, None)
