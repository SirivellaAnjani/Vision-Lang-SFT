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


def test_p0a_then_p0b(server, tmp_path: Path) -> None:
    root, cfg = server
    a = runs.create_job_folder(root / "runs", "pilot-p0a-A1-s42-cohort-20261123-000000-aaaaaa")
    res = PD.run_p0a(cfg, root, a, "A1", tokenize=None)
    verdicts = {r.check: r.verdict for r in res}
    assert verdicts["P0a-source"] == "PASS" and verdicts["P0a-counts"] == "PASS"
    assert verdicts["P0a-stop-check"] == "PASS"
    for name in (
        "cohort.csv",
        "funnel.json",
        "stop_check.json",
        "near_dup_pairs.csv",
        "near_dup_sheet.html",
        PD.THUMBS,
        PD.THUMB_UIDS,
        "ncc_max.csv",
    ):
        assert (a / name).is_file(), name
    runs.set_status(a, runs.DONE)

    pairs = list(csv.DictReader((a / "near_dup_pairs.csv").open(encoding="utf-8")))
    vf = tmp_path / "verdicts.csv"
    vf.write_text(
        "uid_a,uid_b,verdict\n" + "".join(f"{p['uid_a']},{p['uid_b']},different\n" for p in pairs),
        encoding="utf-8",
    )
    b = runs.create_job_folder(root / "runs", "pilot-p0b-A1-s42-split-20261123-000100-bbbbbb")
    res = PD.run_p0b(cfg, root, b, a, vf, "A1")
    checks = {r.check for r in res}
    assert {"P0b-split", "P0b-leaks", "P0b-monitor"} <= checks
    for name in (
        "split.csv",
        "references.jsonl",
        "near_dup_pairs.csv",
        "split_attempts.jsonl",
        "placement_log.csv",
        "slice_table.csv",
        "monitor_ids.csv",
        *PD.P0A_CARRIED,
    ):
        assert (b / name).is_file(), name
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


def test_p0b_refuses_without_verdicts_or_a_done_parent(server, tmp_path: Path) -> None:
    root, cfg = server
    a = runs.create_job_folder(root / "runs", "pilot-p0a-A1-s42-cohort-20261123-000000-cccccc")
    PD.run_p0a(cfg, root, a, "A1")
    b = runs.create_job_folder(root / "runs", "pilot-p0b-A1-s42-split-20261123-000100-dddddd")
    with pytest.raises(RuntimeError, match="not done"):
        PD.run_p0b(cfg, root, b, a, tmp_path / "none.csv", "A1")
    runs.set_status(a, runs.DONE)
    from vlsft.data.near_dup import NearDupError

    with pytest.raises(NearDupError, match="missing"):
        PD.run_p0b(cfg, root, b, a, tmp_path / "none.csv", "A1")


def test_p0a_stop_check_fails_and_p0b_refuses(server, tmp_path: Path) -> None:
    root, cfg = server
    cfg._over["data.dedup.stop_component_share"] = 0.01  # the 28-case template group is > 1%
    a = runs.create_job_folder(root / "runs", "pilot-p0a-A1-s42-cohort-20261123-000000-eeeeee")
    res = PD.run_p0a(cfg, root, a, "A1")
    assert {r.check: r.verdict for r in res}["P0a-stop-check"] == "FAIL"
    runs.set_status(a, runs.DONE)
    vf = tmp_path / "v.csv"
    vf.write_text("uid_a,uid_b,verdict\n", encoding="utf-8")
    b = runs.create_job_folder(root / "runs", "pilot-p0b-A1-s42-split-20261123-000100-ffffff")
    with pytest.raises(RuntimeError, match="stop check"):
        PD.run_p0b(cfg, root, b, a, vf, "A1")
