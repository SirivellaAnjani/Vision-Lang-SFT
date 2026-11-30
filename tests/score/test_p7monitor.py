"""P7 monitor job (track bt-monitor-score): a fake runs tree with known val-loss curves and known
monitor outputs, a fake ROUGE, so every pick can be checked by hand. No RadEval needed."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import _score_helpers as H
import numpy as np
import pytest

from vlsft import frozen, runs
from vlsft import p7monitor as pm
from vlsft.config import load_config
from vlsft.stats.contrast import paired_intervals
from vlsft.stats.errors import StatsError

REPO = H.REPO
SPE = 4
CKPTS = tuple(range(2, 21, 2))  # e0.5 ... e5
EPOCHS = [s / SPE for s in CKPTS]
V = list(range(101, 113))  # 12 V cases
GROUP = {u: (u - 101) // 2 for u in V}  # 6 duplicate groups of 2, integer IDs as M1 writes them
MON = ["101", "102", "105", "106", "109", "110"]  # 6 monitor cases, 3 groups
TOK = 10
ABN = {105, 106, 111, 112}  # abnormal references; monitor cases 105, 106 (one group)
REF = {
    str(u): (
        f"Small left pleural effusion case {u}." if u in ABN else f"No acute disease case {u}."
    )
    for u in V
}
FINDINGS = {str(u): f"There is no acute disease. Small effusion case {u}." for u in V}


def _spec():
    spec = importlib.util.spec_from_file_location(
        "p7monitor_entry", REPO / "score" / "p7monitor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def fake_rouge(ref: str, hyp: str) -> float:
    """Token-overlap F1: enough to make a known ordering."""
    r, h = ref.lower().split(), hyp.lower().split()
    if not r or not h:
        return 0.0
    common = sum(min(r.count(w), h.count(w)) for w in set(h))
    if common == 0:
        return 0.0
    p, q = common / len(h), common / len(r)
    return 2 * p * q / (p + q)


def make_split(root: Path) -> str:
    folder = root / "data" / "processed" / "split-v1"
    folder.mkdir(parents=True)
    # M1's own writer, integer case_id and group_id, as in the frozen split-v1 (D-182)
    from vlsft.data.split import references_jsonl_text

    rows = [
        {"case_id": u, "slice": "V", "impression": REF[str(u)], "group_id": GROUP[u]} for u in V
    ]
    rows += [
        {"case_id": u, "slice": "R", "impression": "Other.", "group_id": 100 + u}
        for u in range(1, 5)
    ]
    (folder / "references.jsonl").write_text(references_jsonl_text(rows), encoding="utf-8")
    (folder / "SHA256SUMS").write_text(frozen.sums_text(folder), encoding="utf-8")
    return frozen.sha256_file(folder / "SHA256SUMS")


def make_train(root: Path, sched: str, best: float, n: int) -> str:
    const = "-const" if sched == "constant" else ""
    run_id = f"pilot-train-Bt-s9000-lr2e-4{const}-2026112{n}-000000-abcdef"
    f = root / "runs" / run_id
    f.mkdir(parents=True)
    _json(
        f / "train_meta.json",
        {
            "run_id": run_id,
            "arm": "Bt",
            "seed": 9000,
            "phase": "pilot",
            "lr": 2e-4,
            "sched": sched,
            "n_train": 8,
            "steps_per_epoch": SPE,
            "save_steps": 2,
            "max_steps": 20,
        },
    )
    _json(f / "train_summary.json", {"checkpoints": [f"checkpoint-{s}" for s in CKPTS]})
    runs.set_status(f, runs.DONE)
    # F5: per-token loss curve with a single minimum at `best`, plus a per-case offset
    nf = root / "runs" / f"pilot-nll-Bt-s9000-V-{n}-abcdef"
    nf.mkdir()
    with (nf / "nll.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "case_id", "nll_sum", "n_tokens"])
        for s in (0, *CKPTS):
            lvl = 2.5 if s == 0 else 1.0 + 0.05 * abs(s / SPE - best)
            if sched == "constant" and s / SPE == 1.5:
                lvl += 0.2  # a bump: patience 1 stops at e1.5 and picks e1, not the rule's e3
            for u in V:
                w.writerow([s, u, repr(TOK * (lvl + 0.001 * (u % 3))), TOK])
    _json(nf / "run_meta.json", {"run_id": nf.name, "parent_run": run_id})
    _json(nf / "nll_summary.json", {"slice": "V", "condition": "real"})
    runs.set_status(nf, runs.DONE)
    return run_id


def output_at(case: str, step: int) -> str:
    """Outputs that get closer to the reference as training goes on (ROUGE-L rises to e5)."""
    words = REF[case].split()
    keep = 2 + (step // 4)  # more reference words at later checkpoints
    return " ".join(words[:keep]) if keep < len(words) else REF[case]


def make_gen(
    root: Path, train: str, step: int, *, status: str = runs.DONE, tag: str = "D-113"
) -> Path:
    name = f"pilot-gen-Bt-s9000-{train.split('-')[4]}-m{step}-{train[-20:-7]}-abcdef"
    f = root / "runs" / name
    f.mkdir()
    rows = [
        H.gen_row(
            run_id=name,
            parent_run=train,
            checkpoint=f"checkpoint-{step}",
            arm="Bt",
            seed=9000,
            case_id=c,
            split="V",
            input_condition="no_image",
            output=output_at(c, step),
        )
        for c in MON
    ]
    H.write_jsonl(f / pm.GEN_FILE, rows)
    _json(f / "gen_summary.json", {"n": len(rows), "monitor": tag})
    runs.set_status(f, status)
    return f


def build(root: Path) -> tuple[list[str], str]:
    sha = make_split(root)
    (root / "analysis").mkdir()
    trains = [make_train(root, "cosine", 2.0, 1), make_train(root, "constant", 3.0, 2)]
    for t in trains:
        for s in CKPTS:
            make_gen(root, t, s)
    # a non-monitor generation folder (like base-p1): skipped, not an error
    extra = root / "runs" / "pilot-gen-Bt-s9000-base-p1-20261125-065108-b307b3"
    extra.mkdir()
    _json(extra / "gen_summary.json", {"n": 5})
    runs.set_status(extra, runs.DONE)
    return trains, sha


def cfg_file(tmp: Path, sha: str) -> Path:
    text = (REPO / "configs" / "base.yaml").read_text(encoding="utf-8")
    real = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "Bt.yaml",
        stage="pilot",
        pilot=True,
    ).get("scoring.references.sha256")
    assert text.count(real) >= 1
    out = tmp / "base.yaml"
    out.write_text(text.replace(real, sha), encoding="utf-8")
    return out


@pytest.fixture
def fake_radeval(monkeypatch: pytest.MonkeyPatch) -> None:
    from vlsft_score import radeval_run

    monkeypatch.setattr(radeval_run, "load_rouge", lambda: "fake")
    monkeypatch.setattr(
        radeval_run,
        "rouge_l",
        lambda _ev, refs, hyps: [fake_rouge(r, h) for r, h in zip(refs, hyps, strict=True)],
    )
    monkeypatch.setattr(radeval_run, "radeval_version", lambda: {"version": "x", "commit": None})


def fake_tokenize(text: str) -> list[list[str]]:
    return [[w for w in text.lower().replace(".", " ").split() if w]]


def _main(entry, base: Path, root: Path, *rest: str) -> int:
    return entry.main(
        ["--base", str(base), "--root", str(root), "--stage", "pilot", "--pilot", *rest]
    )


@pytest.mark.usefixtures("fake_radeval")
def test_all_end_to_end_without_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, sha = build(tmp_path)
    base = cfg_file(tmp_path, sha)
    entry = _spec()
    assert _main(entry, base, tmp_path, "all", "--expect-runs", "2") == 0
    [afolder] = list((tmp_path / "analysis").iterdir())
    assert runs.read_status(afolder) == runs.DONE
    res = json.loads((afolder / "p7_monitor.json").read_text(encoding="utf-8"))
    by = {r["train_run"]: r for r in res["runs"]}
    cos, con = by[trains[0]], by[trains[1]]
    # §2.6: loss picks at the built minima; ROUGE-L pick = the first checkpoint with the best mean
    assert cos["guide_2_6"]["loss_pick_epoch"] == 2.0
    assert con["guide_2_6"]["loss_pick_epoch"] == 3.0
    best_rouge = max(cos["rougeL_mean"]["stripped"])
    first_best = EPOCHS[cos["rougeL_mean"]["stripped"].index(best_rouge)]
    assert cos["guide_2_6"]["rouge_pick_epoch"] == first_best
    assert cos["guide_2_6"]["differ"] is (first_best != 2.0)
    stab = cos["guide_2_6"]["pick_stability"]
    assert abs(sum(stab.values()) - 1.0) < 1e-9
    # D-031: cosine's V-shaped curve never differs; constant's bump makes patience 1 differ
    assert not any(x["differs"] for x in cos["d031_shadow"]["replays"].values())
    con_rep = con["d031_shadow"]["replays"]
    assert con_rep["1"] == {"pick_epoch": 1.0, "stop_epoch": 1.5, "differs": True}
    comp = con["d031_shadow"]["comparisons"]["1"]
    assert set(comp["monitor_replay_minus_rule"]) == {"rougeL_f1", "template_rate"}
    assert set(comp["val_loss_gap_replay_minus_rule"]) == {"decider", "report_only"}
    gap = comp["val_loss_gap_replay_minus_rule"]["decider"]
    assert gap["point"] == pytest.approx(0.05 * 2, abs=1e-9)  # e1 vs e3 on the built curve
    assert cos["d031_shadow"]["metrics"] == ["rougeL_f1", "template_rate"]
    report = (afolder / "p7_monitor_report.md").read_text(encoding="utf-8")
    assert "copy_rate pending" in report
    assert "Guide §2.6" in report and "D-031 shadow check" in report
    # groups and strata: 6 monitor cases in 3 groups; abnormal = 105, 106 (one group)
    g = res["groups"]
    assert g["monitor"] == 3 and g["abnormal_cases"] == 2 and g["abnormal_groups"] == 1
    assert g["mixed_label_groups"] == 0 and g["val_groups"] == 6
    assert g["label_raw_vs_normalised_disagreements"] == 0
    # template rate in three cells; the abnormal cell is 0 when outputs copy abnormal references
    cells = cos["cells"]["template_rate"]
    assert set(cells) == {"all", "normal", "abnormal"}
    assert res["reference"]["template"]["all"] == pytest.approx(4 / 6)
    assert cells["abnormal"][-1] == 0.0 and cells["normal"][-1] == 1.0
    # extras: pooled and per stratum, flagged when few groups
    ext = cos["extras_exploratory"]
    assert set(ext) == {"all", "normal", "abnormal"} and ext["abnormal"]["few_groups"]
    # the score run: both forms, every (run, step, case), reference hashes for the laptop check
    [srun] = [p for p in (tmp_path / "runs").iterdir() if "-score-" in p.name]
    assert srun.name.startswith("pilot-score-Bt-s0-monitor-")
    assert len(pm.read_scores(srun / pm.SCORES_FILE)) == 2 * len(CKPTS) * len(MON) * 2
    hdr = json.loads((srun / "score_header.json").read_text(encoding="utf-8"))
    assert hdr["skipped_non_monitor_folders"] == [
        "pilot-gen-Bt-s9000-base-p1-20261125-065108-b307b3"
    ]
    with (srun / "reference_sha256.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["case_id"] for r in rows] == MON
    assert rows[0]["sha256_impression_as_published"] == pm.sha256_text(REF["101"])
    # analyse alone re-runs on the same score run (rule 27); a new ID even within the same second
    monkeypatch.setattr(runs, "build_analysis_id", lambda phase, what: f"{phase}-{what}-rerun")
    assert _main(entry, base, tmp_path, "analyse", "--scores", srun.name) == 0
    assert runs.read_status(tmp_path / "analysis" / "pilot-p7monitor-rerun") == runs.DONE


@pytest.mark.usefixtures("fake_radeval")
def test_copy_stage_then_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, sha = build(tmp_path)
    base = cfg_file(tmp_path, sha)
    cfg = load_config(base, REPO / "configs" / "arms" / "Bt.yaml", stage="pilot", pilot=True)
    monkeypatch.setattr(
        pm, "read_findings", lambda _cfg, _root, uids: {c: FINDINGS[c] for c in uids}
    )
    crun = pm.run_copy(
        cfg,
        tmp_path,
        phase="pilot",
        arm="Bt",
        expect_runs=2,
        tokenizer_factory=lambda: fake_tokenize,
    )
    assert crun.startswith("pilot-copy-Bt-s0-monitor-")
    _, copy, ref = pm.read_copy(tmp_path / "runs" / crun)
    assert len(copy) == 2 * len(CKPTS) * len(MON) and set(ref) == set(MON)
    # "No acute disease case 101." vs its findings: every token is in the fragments
    # "no acute disease" (3) and "case 101" (2): coverage 5/5, density (9 + 4) / 5
    assert ref["101"][0] == 1.0 and ref["101"][1] == pytest.approx(13 / 5)
    entry = _spec()
    assert _main(entry, base, tmp_path, "all", "--copy", crun) == 0
    [afolder] = list((tmp_path / "analysis").iterdir())
    res = json.loads((afolder / "p7_monitor.json").read_text(encoding="utf-8"))
    r = res["runs"][0]
    assert r["d031_shadow"]["metrics"] == ["rougeL_f1", "copy_rate", "template_rate"]
    assert set(r["cells"]["coverage"]) == {"all", "normal", "abnormal"}
    assert "coverage_mean" in res["reference"]["copy"]
    assert r["empties"]["zero_copy_tokens"] == 0
    report = (afolder / "p7_monitor_report.md").read_text(encoding="utf-8")
    assert "copy_rate pending" not in report and "coverage:" in report
    # every file the three jobs write travels to the results repo (push_results.sh allow-list)
    from test_prepare_data import _would_push

    srun = next(p for p in (tmp_path / "runs").iterdir() if "-score-" in p.name)
    for folder in (afolder, srun, tmp_path / "runs" / crun):
        names = sorted(p.name for p in folder.iterdir())
        assert [n for n in names if not _would_push(n)] == [], folder.name
    assert json.loads((afolder / "seed_uses.json").read_text("utf-8")) == {
        "bootstrap": ["p7_monitor", "shadow_check"]
    }


def test_template_flag_and_strata() -> None:
    assert pm.template_flag("  No acute cardiopulmonary abnormality. ") == 1.0
    assert pm.template_flag("Small left pleural effusion.") == 0.0
    assert pm.template_flag("") == 0.0
    refs = {"1": "No acute disease.", "2": "Effusion.", "3": "Effusion."}
    st = pm.strata(["1", "2", "3"], refs, ["g1", "g1", "g2"])
    assert [(s.name, s.idx) for s in st] == [
        ("all", [0, 1, 2]),
        ("normal", [0]),
        ("abnormal", [1, 2]),
    ]
    assert pm.mixed_groups(["1", "2", "3"], refs, ["g1", "g1", "g2"]) == 1


def test_missing_checkpoint_and_running_folder_stop(tmp_path: Path) -> None:
    trains, _ = build(tmp_path)
    found, _ = pm.find_monitor_runs(tmp_path / "runs")
    del found[trains[0]].gen_runs[CKPTS[3]]
    with pytest.raises(pm.MonitorError, match="monitor steps"):
        pm.check_monitor_grid(tmp_path / "runs", found, expect_runs=2)
    found, _ = pm.find_monitor_runs(tmp_path / "runs")
    with pytest.raises(pm.MonitorError, match="expected 3"):
        pm.check_monitor_grid(tmp_path / "runs", found, expect_runs=3)
    runs.set_status(tmp_path / "runs" / found[trains[1]].gen_runs[CKPTS[0]], runs.RUNNING)
    with pytest.raises(pm.MonitorError, match="must be done"):
        pm.find_monitor_runs(tmp_path / "runs")


def test_argmax_earliest_ties() -> None:
    assert pm.argmax_earliest([0.1, 0.5, 0.5, 0.2]) == 1


# ----- shadow_check's duplicate-group monitor unit (D-210) -----


def _shadow_cfg(tmp_path: Path, unit: str):
    text = (REPO / "configs" / "base.yaml").read_text(encoding="utf-8")
    text = text.replace(
        "monitor_resample_unit: {value: duplicate_group", f"monitor_resample_unit: {{value: {unit}"
    )
    p = tmp_path / f"base_{unit}.yaml"
    p.write_text(text, encoding="utf-8")
    return load_config(p, REPO / "configs" / "arms" / "Bt.yaml", stage="pilot", pilot=True)


def test_shadow_duplicate_group_unit_uses_monitor_groups(tmp_path: Path) -> None:
    from vlsft.seeds import stream
    from vlsft.stats.params import shadow_check

    cfg = _shadow_cfg(tmp_path, "duplicate_group")
    g = np.random.default_rng(1)
    curve = [2.0, 1.5, 1.6, 1.7, 1.8, 1.4]  # patience 1 and 2 stop early at index 1
    metrics = cfg.get("shadow.monitor_metrics")
    monitor = {i: {m: g.uniform(size=8) for m in metrics} for i in range(6)}
    n = 20
    val = {i: (g.gamma(2.0, 0.5, n) * 10, np.full(n, 10)) for i in range(6)}
    mg = ["a", "a", "b", "b", "c", "c", "d", "d"]
    out = shadow_check(
        cfg,
        curve=curve,
        monitor=monitor,
        val_losses=val,
        group_ids=np.repeat(np.arange(5), 4),
        case_ids=np.arange(n),
        monitor_group_ids=mg,
    )
    assert set(out["comparisons"]) == {1, 2}
    # same draw as a direct paired_intervals call on group clusters with the same stream
    rng = stream(cfg, "bootstrap", "shadow_check")
    want = paired_intervals(
        {m: monitor[1][m] for m in metrics},
        {m: monitor[5][m] for m in metrics},
        clusters=mg,
        n_resamples=cfg.get("shadow.monitor_resamples"),
        level=cfg.get("shadow.ci_level"),
        rng=rng,
    )
    got = out["comparisons"][1]["monitor"]
    assert {m: (v.low, v.high) for m, v in got.items()} == {
        m: (v.low, v.high) for m, v in want.items()
    }
    with pytest.raises(StatsError, match="monitor_group_ids"):
        shadow_check(
            cfg,
            curve=curve,
            monitor=monitor,
            val_losses=val,
            group_ids=np.repeat(np.arange(5), 4),
            case_ids=np.arange(n),
        )
    with pytest.raises(StatsError, match="7 monitor group IDs"):
        shadow_check(
            cfg,
            curve=curve,
            monitor=monitor,
            val_losses=val,
            group_ids=np.repeat(np.arange(5), 4),
            case_ids=np.arange(n),
            monitor_group_ids=mg[:7],
        )
