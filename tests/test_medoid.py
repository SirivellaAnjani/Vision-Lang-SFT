"""D-185 medoid selection (M1 spec §2.12): the rule, and the rank -> look -> pick jobs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vlsft import frozen, runs
from vlsft.data import medoid as M
from vlsft.data import near_dup

MN, MX = 3136, 401408  # processor.min_pixels / max_pixels (D-083)


def test_grid_matches_the_pinned_processor() -> None:
    assert M.grid_thw(2496, 2048, MN, MX) == (1, 40, 48)  # F13's golden [[1, 40, 48]]
    assert M.grid_thw(2048, 2496, MN, MX) == (1, 48, 40)
    assert M.modal_grid([(1, 40, 48), (1, 48, 40), (1, 48, 40), (1, 40, 48)]) == (1, 40, 48)


def test_mean_rho_equals_the_near_dup_ncc_block() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(9, 64), dtype=np.uint8)
    full = near_dup.ncc_matrix(x)
    assert np.allclose(M.mean_rho(x[:3], x[3:]), full[:3, 3:].mean(axis=1))
    r_self = M.centre_self_scores(x[3:])
    sub = full[3:, 3:]
    assert np.allclose(r_self, (sub.sum(axis=1) - np.diag(sub)) / 5)


def test_skip_reads_the_list_and_verdicts_and_only_verdicts_under_the_alarm() -> None:
    pairs = [
        {"uid_a": 1, "uid_b": 2, "candidate": True, "verdict": "different"},
        {"uid_a": 3, "uid_b": 4, "candidate": False, "verdict": "unsure"},
        {"uid_a": 5, "uid_b": 6, "candidate": False, "verdict": "different"},
        {"uid_a": 7, "uid_b": 8, "candidate": True, "verdict": "same_acquisition"},
    ]
    assert M.skip_uids(pairs, alarm=False) == {1, 2, 3, 4, 7, 8}
    assert M.skip_uids(pairs, alarm=True) == {3, 4, 7, 8}


def _rank_example() -> list[M.Ranked]:
    g1, g2 = (1, 40, 48), (1, 48, 40)
    rows, mode = M.rank(
        v_uids=[10, 11, 12, 13],
        v_scores=np.array([0.9, 0.8, 0.9, 0.7]),
        v_grids=[g1, g1, g2, g1],
        r_grids=[g1, g1, g2],
        r_self=np.array([0.5, 0.85, 0.6]),
        skip={11},
    )
    assert mode == g1
    return rows


def test_rank_orders_ties_by_uid_and_assigns_tiers() -> None:
    rows = _rank_example()
    assert [r.uid for r in rows] == [10, 12, 11, 13]  # 0.9 tie -> lowest uid first
    by = {r.uid: r for r in rows}
    assert (by[10].tier, by[12].tier, by[11].tier, by[13].tier) == (1, 2, None, 1)
    assert (by[10].rank_eligible, by[13].rank_eligible, by[12].rank_eligible) == (1, 2, 3)
    assert by[10].pct_among_r == pytest.approx(100.0)  # above all three R self-scores
    assert by[13].pct_among_r == pytest.approx(200 / 3)


def test_pick_follows_tiers_and_stops_instead_of_guessing() -> None:
    rows = _rank_example()
    assert M.pick(rows, {10: True}).uid == 10
    assert M.pick(rows, {10: False, 13: True}).uid == 13
    assert M.pick(rows, {10: False, 13: False, 12: True}).uid == 12  # T2 after T1 is used up
    with pytest.raises(M.MedoidError, match="mark the next 5"):
        M.pick(rows, {10: False})  # uid 13 unmarked
    with pytest.raises(M.MedoidError, match="stop for the user"):
        M.pick(rows, {10: False, 13: False, 12: False})


# --- The two jobs on a synthetic frozen split ----------------------------------------------------


class _Cfg:
    def __init__(self, values: dict[str, Any]) -> None:
        self.v = values

    def get(self, key: str) -> Any:
        return self.v[key]


def _frozen_split(root: Path) -> tuple[_Cfg, dict[int, np.ndarray]]:
    pytest.importorskip("pyarrow")
    from fixtures import synth

    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, size=64 * 64).astype(np.float64)
    uids = list(range(1, 25))
    slices = ["R"] * 16 + ["V"] * 8
    # V uid 17 is a near-copy of the mean pattern -> most central; uid 18 second
    thumbs = {}
    for u, s in zip(uids, slices, strict=True):
        noise = 120 if s == "R" else (5 if u == 17 else 30 if u == 18 else 150)
        thumbs[u] = np.clip(base + rng.normal(0, noise, size=base.shape), 0, 255).astype(np.uint8)
    run = root / "runs" / "p0b"
    run.mkdir(parents=True)
    np.save(run / "thumbs64.npy", np.stack([thumbs[u] for u in uids]))
    (run / "thumbs64_uids.txt").write_text("\n".join(map(str, uids)) + "\n", encoding="utf-8")
    with (run / "split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["uid", "slice", "group_id", "group_size", "label_normal", "mesh_stratum",
                    "frontal_bytes_sha256", "frontal_width", "frontal_height"])  # fmt: skip
        for u, s in zip(uids, slices, strict=True):
            wh = (2048, 2496) if u == 18 else (2496, 2048)  # 18 is off the modal grid
            w.writerow([u, s, u, 1, 1, "normal", f"sha{u}", *wh])
    (run / "references.jsonl").write_text(
        "".join(json.dumps({"case_id": u, "impression": f"imp {u}"}) + "\n" for u in uids),
        encoding="utf-8",
    )
    (run / "near_dup_pairs.csv").write_text(
        "uid_a,uid_b,ncc,phash_distance,candidate,verdict\n19,3,0.97,6,0,different\n",
        encoding="utf-8",
    )
    (run / "near_dup_summary.json").write_text(json.dumps({"alarm": False}), encoding="utf-8")
    (run / "STATUS").write_text("done\n", encoding="utf-8")
    names = ["split.csv", "references.jsonl", "near_dup_pairs.csv", "near_dup_summary.json",
             "thumbs64.npy", "thumbs64_uids.txt"]  # fmt: skip
    (root / "data" / "processed").mkdir(parents=True)
    _, pin = frozen.freeze(
        run_folder=run, files=names, processed_root=root / "data" / "processed", name="split",
        version=1,
    )  # fmt: skip
    rows = [synth.row(u, f"Findings {u}.", f"Imp {u}.") for u in uids]
    sums = synth.write_shards(rows, root / "data" / "open-i-test")
    cfg = _Cfg(
        {
            "frozen.split": {"name": "split", "version": 1, "sha256": pin},
            "processor.min_pixels": MN,
            "processor.max_pixels": MX,
            "data.source.local_dir": "data/open-i-test",
            "data.source.shard_sha256": sums,
        }
    )
    return cfg, thumbs


def test_rank_then_pick_on_a_frozen_split(tmp_path: Path) -> None:
    from vlsft import select_medoid as S

    cfg, _ = _frozen_split(tmp_path)
    rank_dir = tmp_path / "runs" / "rank"
    rank_dir.mkdir()
    summary = S.run_rank(cfg, tmp_path, rank_dir)
    assert summary["n_R"] == 16 and summary["n_V"] == 8 and summary["alarm"] is False
    assert summary["modal_grid_R"] == [1, 40, 48]
    top = summary["top_eligible"]
    assert top[0]["uid"] == 17 and top[0]["tier"] == 1
    assert 18 not in [t["uid"] for t in top if t["tier"] == 1]  # off-grid -> tier 2
    assert 19 in [t["uid"] for t in top]  # a 0.97 'different' pair doesn't skip
    sheet = (rank_dir / "medoid_look_sheet.html").read_text(encoding="utf-8")
    assert "uid 17" in sheet and "imp 17" not in sheet  # image + uid only (n-7)
    runs.set_status(rank_dir, runs.DONE)
    look = tmp_path / "configs" / "medoid_look-v1.csv"
    look.parent.mkdir()
    look.write_text(
        f"{S.LOOK_HEADER}{summary['ranking_sha256']}\nuid,is_frontal\n17,false\n"
        + "".join(f"{t['uid']},true\n" for t in top[1:5]),
        encoding="utf-8",
    )
    pick_dir = tmp_path / "runs" / "pick"
    pick_dir.mkdir()
    out = S.run_pick(cfg, tmp_path, pick_dir, rank_dir, look)
    assert out["medoid_uid"] == top[1]["uid"] and out["tier"] == 1
    assert out["readout_excluded_group_ids"] == [out["medoid_uid"]]  # its D-037 group
    assert out["impression"] == f"imp {out['medoid_uid']}"
    stale = tmp_path / "configs" / "medoid_look-v2.csv"
    stale.write_text("# ranking_sha256=abc\nuid,is_frontal\n17,true\n", encoding="utf-8")
    with pytest.raises(M.MedoidError, match="first line"):
        S.run_pick(cfg, tmp_path, tmp_path / "runs" / "pick2", rank_dir, stale)


def test_medoid_outputs_are_in_one_push_list() -> None:
    """Each medoid output travels (counts only) or stays (images, report text, per-case rows)."""
    from test_prepare_data import _would_push

    assert _would_push("medoid_rank_summary.json")
    assert _would_push("medoid_rank_summary.txt") and _would_push("medoid_pick_summary.txt")
    for name in ("medoid_ranking.csv", "medoid_look_sheet.html", "medoid.json"):
        assert not _would_push(name)


def test_main_rank_then_pick_end_to_end(tmp_path: Path) -> None:
    """``main()``: run IDs, manifests, STATUS, the look-file key, the summaries (both stages)."""
    import shutil

    import yaml

    from vlsft import select_medoid as S

    root = tmp_path / "server"
    root.mkdir()
    cfg, _ = _frozen_split(root)
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", configs)
    base = yaml.safe_load((configs / "base.yaml").read_text(encoding="utf-8"))
    base["frozen"]["split"]["value"] = cfg.get("frozen.split")
    base["data"]["source"]["local_dir"]["value"] = cfg.get("data.source.local_dir")
    base["data"]["source"]["shard_sha256"]["value"] = cfg.get("data.source.shard_sha256")
    (configs / "base.yaml").write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    with pytest.raises(SystemExit):  # pick without --parent
        S.main(["--stage", "pick", "--server-root", str(root), "--configs", str(configs)])
    assert S.main(["--stage", "rank", "--server-root", str(root), "--configs", str(configs)]) == 0
    (rank_dir,) = [p for p in (root / "runs").iterdir() if "medoid-rank" in p.name]
    assert runs.read_status(rank_dir) == runs.DONE
    assert (rank_dir / "medoid_rank_summary.txt").is_file()
    assert (rank_dir / "config.resolved.yaml").is_file()
    summary = json.loads((rank_dir / "medoid_rank_summary.json").read_text(encoding="utf-8"))
    top = summary["top_eligible"]
    look = configs / "medoid_look-v1.csv"
    look.write_text(
        f"{S.LOOK_HEADER}{summary['ranking_sha256']}\nuid,is_frontal\n{top[0]['uid']},true\n",
        encoding="utf-8",
    )
    base["medoid"]["look_file"]["value"] = "configs/medoid_look-v1.csv"
    base["medoid"]["look_file"]["status"] = "decided"
    base["medoid"]["look_file"]["decision"] = "D-185"
    (configs / "base.yaml").write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    argv = ["--stage", "pick", "--parent", rank_dir.name]
    assert S.main([*argv, "--server-root", str(root), "--configs", str(configs)]) == 0
    (pick_dir,) = [p for p in (root / "runs").iterdir() if "medoid-pick" in p.name]
    out = json.loads((pick_dir / "medoid.json").read_text(encoding="utf-8"))
    assert out["medoid_uid"] == top[0]["uid"] and runs.read_status(pick_dir) == runs.DONE
