"""M1 spec §1.2: P0a and P0b end to end on synthetic shards (no real data on laptops)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")
pytest.importorskip("imagehash")

from conftest import CONFIGS
from fixtures import synth
from vlsft import prepare_data as PD
from vlsft import runs
from vlsft.config import load_config


class Cfg:
    """The repo config with a few P0 keys pointed at the synthetic data."""

    def __init__(self, base, overrides: dict[str, Any]) -> None:
        self._base = base
        self._over = overrides
        self.seed_uses = base.seed_uses

    def get(self, key: str) -> Any:
        return self._over[key] if key in self._over else self._base.get(key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def make_rows(n: int = 700) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        uid = 1 + i
        if i % 25 == 0:
            f, imp = "Heart size normal. Lungs clear.", "No acute disease."  # a template group
        else:
            f, imp = (
                f"Finding number {i}: opacity grade {i % 7}.",
                ("No acute disease." if i % 3 else f"Opacity {i % 7}."),
            )
        rows.append(synth.row(uid, f, imp))
    return rows


@pytest.fixture
def server(tmp_path: Path):
    rows = make_rows()
    data = tmp_path / "data" / "open-i-test"
    sums = synth.write_shards(rows, data)
    (tmp_path / "runs").mkdir()
    base = load_config(
        CONFIGS / "base.yaml", CONFIGS / "arms" / "A1.yaml", stage="pilot", pilot=True
    )
    both = sum(1 for r in rows if r["findings"] and r["impression"])
    cfg = Cfg(
        base,
        {
            "data.source.local_dir": "data/open-i-test",
            "data.source.shard_sha256": sums,
            "data.source.expected_rows": len(rows),
            "data.cohort.expected_pairs": both,
            "data.cohort.expected_frontal": both,
            "data.dedup.stop_component_share": 0.05,
        },
    )
    return tmp_path, cfg


def verdict_file(p0a: Path, path: Path, extra: str = "") -> Path:
    """The team's verdicts: a header tying it to P0a's pair list, then one row per pair."""
    import hashlib

    from vlsft.data.near_dup import VERDICT_HEADER

    sha = hashlib.sha256((p0a / "near_dup_pairs.csv").read_bytes()).hexdigest()
    pairs = list(csv.DictReader((p0a / "near_dup_pairs.csv").open(encoding="utf-8")))
    body = "".join(f"{q['uid_a']},{q['uid_b']},different\n" for q in pairs)
    path.write_text(
        VERDICT_HEADER + sha + "\nuid_a,uid_b,verdict\n" + body + extra, encoding="utf-8"
    )
    return path


def p0a(root: Path, cfg, name: str) -> Path:
    a = runs.create_job_folder(root / "runs", f"pilot-p0a-all-s42-cohort-20261123-000000-{name}")
    PD.run_p0a(cfg, root, a)
    runs.set_status(a, runs.DONE)
    return a


def test_p0a_then_p0b(server, tmp_path: Path) -> None:
    root, cfg = server
    a = runs.create_job_folder(root / "runs", "pilot-p0a-all-s42-cohort-20261123-000000-aaaaaa")
    res = PD.run_p0a(cfg, root, a, tokenize=None)
    verdicts = {r.check: r.verdict for r in res}
    assert verdicts["P0a-source"] == "PASS" and verdicts["P0a-counts"] == "PASS"
    assert verdicts["P0a-stop-check"] == "PASS"
    assert verdicts["P0a-calibration (report)"] == "NOT RUN"  # never a silent PASS (S4 MJ-3)
    assert verdicts["P0a-spacy-tokenizer (report)"] == "NOT RUN"
    for name in (
        "cohort.csv",
        "groups.csv",
        "funnel.json",
        "stop_check.json",
        "near_dup_pairs.csv",
        "near_dup_summary.json",
        "near_dup_sheet.html",
        PD.THUMBS,
        PD.THUMB_UIDS,
        "ncc_max.csv",
        PD.P0A_SUMS,
    ):
        assert (a / name).is_file(), name
    funnel = json.loads((a / "funnel.json").read_text(encoding="utf-8"))
    assert "findings_changed_by_whitespace" in funnel
    assert "mesh_values_normal_or_indexing" in funnel
    runs.set_status(a, runs.DONE)

    vf = verdict_file(a, tmp_path / "verdicts.csv")
    b = runs.create_job_folder(root / "runs", "pilot-p0b-all-s42-split-20261123-000100-bbbbbb")
    res = PD.run_p0b(cfg, root, b, a, vf)
    checks = {r.check: r.verdict for r in res}
    assert checks["P0b-leaks"] == "PASS" and checks["P0b-monitor"] == "PASS"
    assert checks["P0b-split"] in ("PASS", "FALLBACK (your sign-off)")  # never FAIL (S4 m-2)
    from vlsft.frozen import PRESETS

    for name in (*PRESETS["split"], "monitor_ids.csv"):
        assert (b / name).is_file(), name  # everything the freeze preset copies exists
    split_rows = list(csv.DictReader((b / "split.csv").open(encoding="utf-8")))
    assert len(split_rows) == 700
    refs = [
        json.loads(line)
        for line in (b / "references.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["slice"] for r in refs} == {"T20", "T10", "V", "R"}
    ids = (b / "monitor_ids.csv").read_text(encoding="utf-8").split()[1:]
    v = {r["uid"] for r in split_rows if r["slice"] == "V"}
    assert len(ids) == 64 and set(ids) <= v
    tol = json.loads((b / "split_tolerances.json").read_text(encoding="utf-8"))
    assert set(tol) == {"T20", "T10", "V", "R"}


def test_p0b_refusals(server, tmp_path: Path) -> None:
    root, cfg = server
    a = runs.create_job_folder(root / "runs", "pilot-p0a-all-s42-cohort-20261123-000000-cccccc")
    PD.run_p0a(cfg, root, a)
    b = runs.create_job_folder(root / "runs", "pilot-p0b-all-s42-split-20261123-000100-dddddd")
    with pytest.raises(RuntimeError, match="not done"):
        PD.run_p0b(cfg, root, b, a, tmp_path / "none.csv")
    runs.set_status(a, runs.DONE)
    from vlsft.data.near_dup import NearDupError

    with pytest.raises(NearDupError, match="missing"):
        PD.run_p0b(cfg, root, b, a, tmp_path / "none.csv")
    vf = verdict_file(a, tmp_path / "v.csv", extra="999998,999999,different\n")
    with pytest.raises(NearDupError, match="not on the list"):
        PD.run_p0b(cfg, root, b, a, vf)
    # a P0a file changed after P0a wrote it (S4 m-4)
    (a / "stop_check.json").write_text('{"passed": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since"):
        PD.run_p0b(cfg, root, b, a, verdict_file(a, tmp_path / "v2.csv"))


def test_p0b_refuses_a_different_cohort(server, tmp_path: Path) -> None:
    import hashlib

    root, cfg = server
    a = p0a(root, cfg, "eeeeee")
    cohort_csv = a / "cohort.csv"
    text = cohort_csv.read_text(encoding="utf-8").replace(",1,", ",0,", 1)
    cohort_csv.write_text(text, encoding="utf-8")
    # keep the sums consistent so the cohort check, not the hash check, is what fires
    sums = (a / PD.P0A_SUMS).read_text(encoding="utf-8").splitlines()
    new = hashlib.sha256(cohort_csv.read_bytes()).hexdigest()
    lines = [(new + "  cohort.csv" if s.endswith("cohort.csv") else s) + "\n" for s in sums]
    (a / PD.P0A_SUMS).write_text("".join(lines), encoding="utf-8")
    b = runs.create_job_folder(root / "runs", "pilot-p0b-all-s42-split-20261123-000100-ffffff")
    with pytest.raises(RuntimeError, match="cohort differs"):
        PD.run_p0b(cfg, root, b, a, verdict_file(a, tmp_path / "v.csv"))


def test_p0a_count_and_stop_check_fails(server, tmp_path: Path, monkeypatch) -> None:
    from vlsft import m1_config

    root, cfg = server
    cfg._over["data.cohort.expected_pairs"] = 3331
    # The 28-case template group is > 1% of N: a stop at 1% (config and code moved together).
    cfg._over["data.dedup.stop_component_share"] = 0.01
    monkeypatch.setitem(m1_config.EXPECTED, "data.dedup.stop_component_share", 0.01)
    a = runs.create_job_folder(root / "runs", "pilot-p0a-all-s42-cohort-20261123-000000-gggggg")
    res = {r.check: r.verdict for r in PD.run_p0a(cfg, root, a)}
    assert res["P0a-counts"] == "FAIL" and res["P0a-stop-check"] == "FAIL"
    runs.set_status(a, runs.DONE)
    b = runs.create_job_folder(root / "runs", "pilot-p0b-all-s42-split-20261123-000100-hhhhhh")
    with pytest.raises(RuntimeError, match="stop check"):
        PD.run_p0b(cfg, root, b, a, verdict_file(a, tmp_path / "v.csv"))


def test_main_end_to_end_writes_the_manifest_and_status(tmp_path: Path) -> None:
    """``main()``: argument checks first, the manifest, keys read, STATUS, exit code."""
    import shutil

    import yaml

    rows = make_rows()
    root = tmp_path / "server"
    sums = synth.write_shards(rows, root / "data" / "open-i-test")
    (root / "runs").mkdir()
    configs = tmp_path / "configs"
    shutil.copytree(CONFIGS, configs)
    base = yaml.safe_load((configs / "base.yaml").read_text(encoding="utf-8"))
    both = sum(1 for r in rows if r["findings"] and r["impression"])
    base["data"]["source"]["local_dir"]["value"] = "data/open-i-test"
    base["data"]["source"]["shard_sha256"]["value"] = sums
    base["data"]["source"]["expected_rows"]["value"] = len(rows)
    base["data"]["cohort"]["expected_pairs"] = both
    base["data"]["cohort"]["expected_frontal"] = both
    (configs / "base.yaml").write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    with pytest.raises(SystemExit):  # p0b without --parent: refused before any folder exists
        PD.main(["--stage", "p0b", "--server-root", str(root), "--configs", str(configs)])
    assert list((root / "runs").iterdir()) == []
    code = PD.main(
        ["--stage", "p0a", "--server-root", str(root), "--configs", str(configs)],
        tokenizer_factory=lambda: None,
    )
    (folder,) = list((root / "runs").iterdir())
    assert folder.name.startswith("pilot-p0a-all-s42-cohort-")
    assert code == 0 and runs.read_status(folder) == runs.DONE
    keys = json.loads((folder / "keys_read.json").read_text(encoding="utf-8"))
    assert "split.fold_map" in keys and "data.cohort.require" in keys  # S4 MJ-1
    assert (folder / "p0_summary.txt").is_file() and (folder / "config.resolved.yaml").is_file()


# --- What P0 sends to the results repo (scripts/push_results.sh; D-143 P-5) ---------------------

PUSH_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "push_results.sh"
# Each P0 output either travels to the laptop (and names its use there) or stays on the server.
P0_TRAVELS = {
    "funnel.json": "cohort funnel and counts for the P0 sign-off and the paper",
    "stop_check.json": "D-118 group sizes and shares (no report text)",
    "groups.csv": "duplicate-group sizes for the sign-off",
    "near_dup_summary.json": "D-105 counts and the alarm",
    "near_dup_pairs.csv": "the pair list the verdict file is built from (its hash heads that file)",
    "ncc_max.csv": "each image's highest rho, to look at the distribution",
    "calibration.json": "the K6 calibration row (D-040)",
    "P0A_SHA256SUMS": "ties the verdict file to one P0a pair list",
    "split_tolerances.json": "the sign-off (D-092 form)",
    "split_attempts.jsonl": "the sign-off (D-092 form)",
    "placement_log.csv": "the sign-off (D-092 form)",
    "slice_table.csv": "the sign-off and the paper's data table",
    "p0_summary.txt": "the P-check summary",
    "log.txt": "the job log",
    "STATUS": "done or failed",
}
P0_STAYS = {
    "references.jsonl": "report text",
    "near_dup_sheet.html": "image thumbnails",
    "thumbs64.npy": "image thumbnails",
    "thumbs64_uids.txt": "index of the thumbnails; no laptop use",
    "cohort.csv": "a per-case dataset table; no laptop use",
    "split.csv": "a per-case dataset table; frozen on the server",
    "monitor_ids.csv": "case IDs; frozen on the server, no laptop use",
    "spacy_tokenizer_check.json": "up to five report texts (its counts are in p0_summary.txt)",
    PD.STOP_SAMPLES: "sample findings of a too-large group",
}
# Strings of the synthetic reports (make_rows, synth.row): none may appear in a travelling file.
REPORT_TEXT = ("Heart size", "Lungs clear", "No acute disease", "Finding number", "opacity grade")


def _bash_array(text: str, name: str) -> list[str]:
    """The items of ``NAME=( ... )`` in the script (one line or several), comments dropped."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"{name}=("))
    body = [lines[start][len(name) + 2 :]]
    if body[0].rstrip().endswith(")"):
        body[0] = body[0].rstrip()[:-1]
    else:
        end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == ")")
        body = lines[start + 1 : end]
    return [x.strip("'\"") for ln in body for x in ln.split("#", 1)[0].split()]


def _would_push(name: str) -> bool:
    """The script's ``allowed()`` rule: NEVER_PUSH first, then exact names, then globs."""
    import fnmatch

    text = PUSH_SCRIPT.read_text(encoding="utf-8")
    if name in _bash_array(text, "NEVER_PUSH"):
        return False
    if name in _bash_array(text, "ALLOW_EXACT"):
        return True
    return any(fnmatch.fnmatchcase(name, g) for g in _bash_array(text, "ALLOW_GLOBS"))


def test_bash_array_parser_reads_the_script() -> None:
    text = PUSH_SCRIPT.read_text(encoding="utf-8")
    assert _bash_array(text, "ALLOW_GLOBS") == ["scores*.jsonl", "*_summary.txt", "p*_result.json"]
    exact = _bash_array(text, "ALLOW_EXACT")
    assert "config.resolved.yaml" in exact and "near_dup_pairs.csv" in exact
    assert not any(x.startswith("#") or x in ("(", ")") for x in exact)


def test_every_p0_output_is_classified_for_the_push(server, tmp_path: Path, monkeypatch) -> None:
    """A new P0 file fails here until it is put on the allow-list or the never-push list; a
    travelling file never carries report text (D-143 P-5)."""
    from vlsft import m1_config
    from vlsft.manifest import FINAL_FILES, MANIFEST_FILES
    from vlsft.summary import render_summary

    root, cfg = server

    def tokenize(t: str) -> list[list[str]]:
        return [t.split()]

    def spacy_check(texts):
        return {"n_texts": len(texts), "n_different": 0, "examples": list(texts[:5]),
                "spacy_version": "x", "model_version": "x"}  # fmt: skip

    a = runs.create_job_folder(root / "runs", "pilot-p0a-all-s42-cohort-20261123-000000-a1a1a1")
    res_a = PD.run_p0a(cfg, root, a, tokenize=tokenize, spacy_check=spacy_check)
    runs.set_status(a, runs.DONE)
    b = runs.create_job_folder(root / "runs", "pilot-p0b-all-s42-split-20261123-000100-b1b1b1")
    res_b = PD.run_p0b(cfg, root, b, a, verdict_file(a, tmp_path / "v.csv"))
    # A failed D-118 stop check writes the sample findings to their own file.
    stop_cfg = Cfg(cfg._base, {**cfg._over, "data.dedup.stop_component_share": 0.01})
    monkeypatch.setitem(m1_config.EXPECTED, "data.dedup.stop_component_share", 0.01)
    c = runs.create_job_folder(root / "runs", "pilot-p0a-all-s42-cohort-20261123-000200-c1c1c1")
    res_c = PD.run_p0a(stop_cfg, root, c, tokenize=tokenize, spacy_check=spacy_check)
    assert {r.check: r.verdict for r in res_c}["P0a-stop-check"] == "FAIL"
    assert (c / PD.STOP_SAMPLES).is_file()
    # main() adds the manifest, log.txt, STATUS and p0_summary.txt.
    for folder, res in ((a, res_a), (b, res_b), (c, res_c)):
        (folder / "p0_summary.txt").write_text(render_summary(folder.name, res), encoding="utf-8")
    made = {p.name for f in (a, b, c) for p in f.iterdir()}
    made |= {*MANIFEST_FILES, *FINAL_FILES, "log.txt"}
    travels = set(P0_TRAVELS) | set(MANIFEST_FILES) | set(FINAL_FILES)

    assert made - travels - set(P0_STAYS) == set(), "classify these P0 files"
    assert [n for n in sorted(travels) if not _would_push(n)] == []
    assert [n for n in sorted(P0_STAYS) if _would_push(n)] == []
    never = set(_bash_array(PUSH_SCRIPT.read_text(encoding="utf-8"), "NEVER_PUSH"))
    assert set(P0_STAYS) <= never
    for f in (a, b, c):
        for p in f.iterdir():
            if p.name in travels:
                body = p.read_text(encoding="utf-8")
                assert not [s for s in REPORT_TEXT if s in body], (f.name, p.name)
    # The carriers do hold text, so the content check above can see it.
    assert any(s in (c / PD.STOP_SAMPLES).read_text(encoding="utf-8") for s in REPORT_TEXT)


def test_row_check_fails_on_an_indication_line_and_counts_flags() -> None:
    """A19: an ``Indication:`` line in findings fails P0; B16's flags are counted."""
    from vlsft.data import cohort

    cases = cohort.build_cohort(synth.edge_rows()).cases  # uid 12 has an Indication line
    r = PD._row_check(cases, "all")
    assert r.verdict == "FAIL" and "[12]" in r.detail
    assert "impression header in findings 1" in r.detail  # uid 11
