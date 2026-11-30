"""Main-run launch path (track main-run, D-260): queue logic, train CLI at stage main."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlsft import main_queue as Q
from vlsft import train as T


def test_parse_items() -> None:
    assert Q.parse_item("A1:1000") == Q.Item("A1", 1000)
    assert Q.parse_item("Bt:5000") == Q.Item("Bt", 5000)
    assert Q.parse_item("A1:1000:merger=1e-4") == Q.Item("A1", 1000, 1e-4)
    for bad in ("Bt:1000:merger=1e-4", "A2:1000", "A1", "A1:x"):
        with pytest.raises(SystemExit):
            Q.parse_item(bad)


def test_a_failed_job_is_logged_and_the_queue_moves_on() -> None:
    calls: list[list[str]] = []

    def job(cmd: list[str], _what: str) -> Path | None:
        calls.append(cmd)
        if "vlsft.train" in cmd and "2000" in cmd:
            return None  # training of s2000 fails
        if "vlsft.nll" in cmd and "train-A1-s3000" in cmd[cmd.index("--train-run") + 1]:
            return None  # F5 of s3000 fails
        if "vlsft.train" in cmd:
            return Path(f"/r/runs/main-train-{cmd[4]}-s{cmd[6]}-x")
        return Path("/r/runs/main-nll-x")

    items = [Q.parse_item(t) for t in ("A1:1000", "A1:2000", "A1:3000", "A1:1000:merger=1e-4")]
    done = Q.run_queue(items, job=job)
    assert [d["result"] for d in done] == [
        "ok",
        "train failed",
        "F5 failed (re-run it alone)",
        "ok",
    ]
    trains = [c for c in calls if "vlsft.train" in c]
    nlls = [c for c in calls if "vlsft.nll" in c]
    assert len(trains) == 4 and len(nlls) == 3  # no F5 after a failed training
    assert all(c[c.index("--phase") + 1] == "main" for c in trains)
    assert not any("--lr" in c or "--sched" in c for c in trains)  # decided values, no override
    assert trains[-1][trains[-1].index("--merger-lr") + 1] == "0.0001"
    assert "--merger-lr" not in trains[0]
    assert all(c[c.index("--slice") + 1] == "V" for c in nlls)


def test_check_only_passes_on_the_repo_config(capsys) -> None:
    assert Q.main(["--check-only"]) == 0
    out = capsys.readouterr().out
    assert "config OK for A1: stage main, optim.lr 0.0002" in out
    assert "config OK for Bt: stage main, optim.lr 0.0002" in out


def test_stage_for() -> None:
    assert [T.stage_for(p) for p in ("pilot", "main", "run2", "ablA22", "xfoo")] == [
        "pilot",
        "main",
        "run2",
        "ablation",
        "pilot",
    ]


def _fake_train_main(monkeypatch, tmp_path: Path) -> dict:
    """Run vlsft.train.main up to train_job, recording what it would launch."""
    from vlsft import frozen
    from vlsft import model as M

    got: dict = {}
    monkeypatch.setattr(T, "require_one_gpu", lambda: None)
    monkeypatch.setattr(frozen, "verify_model", lambda *_a, **_k: None)
    monkeypatch.setattr(frozen, "sha256_file", lambda *_a, **_k: "0" * 64)
    monkeypatch.setattr(M, "sha_file_of", lambda d: Path(str(d) + ".sha256"))
    monkeypatch.setattr(M, "load_cases", lambda _cfg, _root, _s: ({"R": [], "V": []}, {}))

    def fake_job(cfg, _root, arm, seed, **kw):
        got.update(cfg=cfg, arm=arm, seed=seed, **kw)
        return tmp_path, {}, None

    monkeypatch.setattr(T, "train_job", fake_job)
    return got


def test_train_main_runs_at_stage_main(monkeypatch, tmp_path) -> None:
    got = _fake_train_main(monkeypatch, tmp_path)
    T.main(["--arm", "A1", "--seed", "1000", "--phase", "main", "--server-root", str(tmp_path)])
    cfg = got["cfg"]
    assert (cfg.pilot, cfg.peek("run.stage"), got["phase"]) == (False, "main", "main")
    assert cfg.peek("optim.lr") == 2.0e-4 and got["variant"] == "lr2e-4"
    assert got["run_kind"] is None and cfg.leaf("optim.lr").note is None  # no override


def test_train_main_d055_run_has_its_own_variant_and_kind(monkeypatch, tmp_path) -> None:
    got = _fake_train_main(monkeypatch, tmp_path)
    args = ["--arm", "A1", "--seed", "1000", "--phase", "main", "--merger-lr", "1e-4"]
    T.main([*args, "--server-root", str(tmp_path)])
    assert got["variant"] == "lr2e-4-mlr1e-4"
    assert got["run_kind"] == "pre-registered sensitivity (D-055)"
    assert got["cfg"].peek("merger.lr") == 1e-4 and got["cfg"].leaf("merger.lr").is_final


def test_train_main_refuses_a_non_main_seed_at_phase_main(monkeypatch, tmp_path) -> None:
    _fake_train_main(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match=r"seeds\.main"):
        T.main(["--arm", "Bt", "--seed", "9000", "--phase", "main", "--server-root", str(tmp_path)])


def test_train_main_pilot_default_unchanged(monkeypatch, tmp_path) -> None:
    got = _fake_train_main(monkeypatch, tmp_path)
    T.main(["--arm", "Bt", "--seed", "9000", "--lr", "1e-4", "--server-root", str(tmp_path)])
    assert got["cfg"].pilot is True and got["phase"] == "pilot"
    assert got["variant"] == "lr1e-4"


def test_train_keys_cover_a_real_pilot_runs_reads() -> None:
    # results repo runs/pilot-train-A1-s9000-lr2e-4-20261127-090449-4c495f/keys_read.json
    # (Bt's 2e-4 pilot run read the same 35 keys).
    real = json.loads((Path(__file__).parent / "fixtures" / "train_keys_read.json").read_text())
    assert set(real) <= set(T.TRAIN_KEYS)
