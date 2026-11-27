"""Official P7 monitor readouts (track ``bt-monitor-score``; DLProject
``planning/bt_monitor_score_plan.md`` and ``research/monitor_rates_and_readouts_choice.md`` v2):
guide §2.6, the D-031 shadow check (D-210 settings) and the labelled extras.

Three stages, each its own job folder (rule 27):

1. **copy** (``python -m vlsft.p7monitor copy``, in ``envs/train``, where P0a's spaCy model and
   ``punkt_tab`` live): Grusky coverage and density of every monitor output and of each reference
   against the case's findings (D-040 recipe, D-180 NaN rule) -> ``runs/<phase>-copy-…``.
2. **score** (``score/p7monitor.py``, in ``envs/score``): RadEval ROUGE-L F1 of every D-113
   monitor output against the frozen ``references.jsonl``, both text forms (D-091, D-104).
3. **analyse** (``score/p7monitor.py``; numpy/scipy only): per training run,
   - guide §2.6: loss pick (lowest token-averaged V loss, ties -> earlier, as P7) vs ROUGE-L pick
     (highest mean ROUGE-L F1, stripped form, ties -> earlier); "report both, keep the loss rule";
     plus a descriptive pick-stability line (the argmax re-picked in every group resample);
   - D-031: ``stats.params.shadow_check`` with ``copy_rate`` = coverage and ``template_rate`` =
     ``is_normal(output)``; without a copy run the comparison runs on the other metrics and the
     report says ``copy_rate`` is pending;
   - extras (N11's ROUGE-L sibling, labelled exploratory): e5 - loss pick and late (e3.5-e5 mean)
     - loss pick, pooled and per reference stratum;
   - the template rate in three cells (pooled, normal-reference, abnormal-reference), the top-1
     output share, a fixed-string bridge rate, coverage/density means, empties (D-180) and group
     counts.

Nothing here changes a pick, an LR or the checkpoint rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import frozen, manifest, runs
from vlsft.data.labels import is_normal
from vlsft.data.text import distinct_output_key, model_input_text
from vlsft.sched_readouts import Curves, ReadoutError, load_run
from vlsft.schema import read_generations

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("p7monitor")
MONITOR_TAG = "D-113"
GEN_FILE = "generations.jsonl"
SCORES_FILE = "monitor_scores.csv"
SCORE_COLUMNS = ("gen_run", "train_run", "step", "case_id", "form", "rougeL_f1")
COPY_FILE = "monitor_copy.csv"
COPY_COLUMNS = ("train_run", "step", "case_id", "coverage", "density", "n_tokens")
REF_COPY_FILE = "reference_copy.csv"
COPY_HEADER = "copy_header.json"
PRIMARY_FORM = "stripped"  # D-091
FIXED_TEMPLATE = "No acute cardiopulmonary abnormality."  # the preview's yardstick (bridge only)
LATE_EPOCHS = (3.5, 4.0, 4.5, 5.0)  # "late" = per-case mean over these (preview definition)
FINAL_EPOCH = 5.0
STRATA = ("all", "normal", "abnormal")
FEW_GROUPS = 15  # flag a cell with fewer duplicate groups (descriptive; research v2 §4)
DEFINITIONS = "research/monitor_rates_and_readouts_choice.md v2"


class MonitorError(RuntimeError):
    """An input is missing, partial or inconsistent; nothing is computed."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----- inputs: the monitor generations -----


@dataclass
class MonitorRun:
    """One training run's D-113 monitor generations: step -> gen run, step -> case -> output."""

    train: str
    gen_runs: dict[int, str] = field(default_factory=dict)
    outputs: dict[int, dict[str, str]] = field(default_factory=dict)

    @property
    def steps(self) -> list[int]:
        return sorted(self.gen_runs)


def find_monitor_runs(
    runs_dir: Path, *, phase: str = "pilot", arm: str = "Bt"
) -> tuple[dict[str, MonitorRun], list[str]]:
    """Every finished D-113 monitor generation run of ``arm``, grouped by training run.

    Returns (train run -> MonitorRun, names of ``<phase>-gen-<arm>-*`` folders that are not D-113
    monitor runs). A running or failed monitor folder stops the job (a checkpoint would be missing).
    """
    found: dict[str, MonitorRun] = {}
    skipped: list[str] = []
    for folder in sorted(runs_dir.glob(f"{phase}-gen-{arm}-*")):
        summ_path = folder / "gen_summary.json"
        if not summ_path.is_file():
            skipped.append(folder.name)
            continue
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        if summ.get("monitor") != MONITOR_TAG:
            skipped.append(folder.name)
            continue
        status = runs.read_status(folder)
        if status != runs.DONE:
            raise MonitorError(f"{folder.name}: STATUS {status!r}; every monitor run must be done")
        rows = list(read_generations(folder / GEN_FILE))
        if not rows:
            raise MonitorError(f"{folder.name}: no generations")
        parents = {r["parent_run"] for r in rows}
        ckpts = {r["checkpoint"] for r in rows}
        if len(parents) != 1 or len(ckpts) != 1:
            raise MonitorError(f"{folder.name}: rows from {parents} / {ckpts}; expected one each")
        bad = {(r["arm"], r["split"]) for r in rows} - {(arm, "V")}
        if bad:
            raise MonitorError(f"{folder.name}: rows not ({arm}, V): {sorted(bad)}")
        train, ckpt = parents.pop(), ckpts.pop()
        if not str(ckpt).startswith("checkpoint-"):
            raise MonitorError(f"{folder.name}: checkpoint {ckpt!r}")
        step = int(str(ckpt).split("-")[1])
        outs: dict[str, str] = {}
        for r in rows:
            if r["case_id"] in outs:
                raise MonitorError(f"{folder.name}: case {r['case_id']} twice")
            outs[r["case_id"]] = r["output"]
        mr = found.setdefault(train, MonitorRun(train))
        if step in mr.gen_runs:
            raise MonitorError(f"{train} step {step}: {mr.gen_runs[step]} and {folder.name}")
        mr.gen_runs[step] = folder.name
        mr.outputs[step] = outs
    return found, skipped


def check_monitor_grid(
    runs_dir: Path, found: Mapping[str, MonitorRun], *, expect_runs: int | None
) -> list[str]:
    """Every training run has a monitor run at each of its checkpoints, all on one case set.

    Returns the shared case IDs (sorted as integers).
    """
    if not found:
        raise MonitorError("no D-113 monitor generation runs found")
    if expect_runs is not None and len(found) != expect_runs:
        raise MonitorError(f"{len(found)} training runs have monitor runs; expected {expect_runs}")
    cases: set[str] | None = None
    for train, mr in sorted(found.items()):
        summ = runs_dir / train / "train_summary.json"
        if not summ.is_file():
            raise MonitorError(f"{train}: no train_summary.json in {runs_dir}")
        ckpts = json.loads(summ.read_text(encoding="utf-8"))["checkpoints"]
        steps = sorted(int(c.split("-")[1]) for c in ckpts)
        if mr.steps != steps:
            raise MonitorError(f"{train}: monitor steps {mr.steps} != checkpoints {steps}")
        for s in mr.steps:
            here = set(mr.outputs[s])
            if cases is None:
                cases = here
            elif here != cases:
                raise MonitorError(f"{mr.gen_runs[s]}: case set differs from the other runs")
    assert cases is not None
    return sorted(cases, key=int)


def monitor_map(found: Mapping[str, MonitorRun]) -> dict[str, dict[str, str]]:
    """train run -> {step: gen run}, the record every stage writes and the next one checks."""
    return {t: {str(s): found[t].gen_runs[s] for s in found[t].steps} for t in sorted(found)}


def references(cfg: Any, root: Path) -> tuple[dict[str, dict[str, Any]], Path]:
    """The frozen reference table (``references.jsonl``, hash-checked against the pin)."""
    folder = frozen.load_frozen(
        root / "data" / "processed",
        cfg.get("scoring.references.name"),
        int(cfg.get("scoring.references.version")),
        cfg.get("scoring.references.sha256"),
    )
    path = folder / "references.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["case_id"])] = row
    return out, path


# ----- score table (stage 2 output) -----


def write_scores(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SCORE_COLUMNS), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: (repr(float(r[k])) if k == "rougeL_f1" else r[k]) for k in SCORE_COLUMNS}
            )


def read_scores(path: Path) -> dict[tuple[str, int, str, str], float]:
    """(train run, step, case, form) -> ROUGE-L F1."""
    out: dict[tuple[str, int, str, str], float] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if tuple(rd.fieldnames or ()) != SCORE_COLUMNS:
            raise MonitorError(f"{path}: header {rd.fieldnames} != {SCORE_COLUMNS}")
        for r in rd:
            key = (r["train_run"], int(r["step"]), r["case_id"], r["form"])
            if key in out:
                raise MonitorError(f"{path}: {key} twice")
            out[key] = float(r["rougeL_f1"])
    return out


# ----- stage 1: copy measures (envs/train) -----

Tokenize = Callable[[str], list[list[str]]]


def read_findings(cfg: Any, root: Path, uids: Sequence[str]) -> dict[str, str]:
    """The cases' findings as published, from the pinned shards (hash-checked, D-143)."""
    import pyarrow.parquet as pq

    from vlsft.data import source

    local_dir = root / cfg.get("data.source.local_dir")
    shard_sha = cfg.get("data.source.shard_sha256")
    source.check_shards(local_dir, shard_sha)
    want = {int(u) for u in uids}
    out: dict[str, str] = {}
    for rel in sorted(shard_sha):
        t = pq.read_table(local_dir / rel, columns=["uid", "findings"]).to_pylist()
        for r in t:
            if int(r["uid"]) in want:
                out[str(int(r["uid"]))] = r["findings"] or ""
    missing = sorted(set(uids) - set(out), key=int)
    if missing:
        raise MonitorError(f"no findings for cases {missing}")
    return out


def copy_rows(
    found: Mapping[str, MonitorRun],
    cases: Sequence[str],
    findings: Mapping[str, str],
    refs: Mapping[str, str],
    tokenize: Tokenize,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from vlsft.copy_measures import case_measures

    out = []
    for t in sorted(found):
        for s in found[t].steps:
            for c in cases:
                m = case_measures(findings[c], found[t].outputs[s][c], tokenize)
                out.append(
                    {
                        "train_run": t,
                        "step": s,
                        "case_id": c,
                        "coverage": m.coverage,
                        "density": m.density,
                        "n_tokens": m.n_tokens,
                    }
                )
    ref = []
    for c in cases:
        m = case_measures(findings[c], refs[c], tokenize)
        ref.append(
            {"case_id": c, "coverage": m.coverage, "density": m.density, "n_tokens": m.n_tokens}
        )
    return out, ref


def _write_csv(path: Path, cols: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in cols})


def run_copy(
    cfg: Any,
    root: Path,
    *,
    phase: str,
    arm: str,
    expect_runs: int | None,
    tokenizer_factory: Callable[[], Tokenize] | None = None,
) -> str:
    """Stage 1: coverage and density of every monitor output and each reference vs findings."""
    from vlsft.copy_measures import trienes_tokenizer

    runs_dir = root / "runs"
    found, _ = find_monitor_runs(runs_dir, phase=phase, arm=arm)
    cases = check_monitor_grid(runs_dir, found, expect_runs=expect_runs)
    refs, ref_file = references(cfg, root)
    findings = read_findings(cfg, root, cases)
    tok = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else trienes_tokenizer(root / cfg.get("copy.punkt_dir"))
    )
    rows, ref_rows = copy_rows(
        found, cases, findings, {c: refs[c]["impression"] for c in cases}, tok
    )
    run_id = runs.build_run_id(
        phase=phase, stage="copy", arm=arm, seed=0, variant="monitor", cfg6=cfg.cfg6()
    )
    folder = runs.create_job_folder(runs_dir, run_id)
    try:
        inputs = {"references.jsonl": frozen.sha256_file(ref_file)}
        inputs |= dict(cfg.get("data.source.shard_sha256"))
        for t in sorted(found):
            for s in found[t].steps:
                g = found[t].gen_runs[s]
                inputs[f"gen/{g}/{GEN_FILE}"] = frozen.sha256_file(runs_dir / g / GEN_FILE)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            run_seed=None,
            inputs_sha256=inputs,
            determinism="copy measures: deterministic tokenizer, no draws",
            parent_run=",".join(sorted(found)),
        )
        runs.write_sources(folder, [g for t in sorted(found) for g in found[t].gen_runs.values()])
        _write_csv(folder / COPY_FILE, COPY_COLUMNS, rows)
        _write_csv(folder / REF_COPY_FILE, ("case_id", "coverage", "density", "n_tokens"), ref_rows)
        header = {
            "monitor_runs": monitor_map(found),
            "cases": list(cases),
            "recipe": "D-040 (Trienes tokens, XXXX stripped), D-180 (NaN at 0 tokens)",
            "source": "findings as published, pinned shards (D-143)",
        }
        (folder / COPY_HEADER).write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        runs.set_status(folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
        raise
    finally:
        manifest.finalize_manifest(folder, cfg)
    print(f"copy run done: {run_id} ({len(rows)} output rows, {len(ref_rows)} references)")
    return run_id


def read_copy(
    folder: Path,
) -> tuple[dict, dict[tuple[str, int, str], tuple[float, float, int]], dict]:
    """(header, (train, step, case) -> (coverage, density, n_tokens), case -> reference values)."""
    if runs.read_status(folder) != runs.DONE:
        raise MonitorError(f"{folder.name} is not a finished copy run")
    header = json.loads((folder / COPY_HEADER).read_text(encoding="utf-8"))
    out = {}
    with (folder / COPY_FILE).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["train_run"], int(r["step"]), r["case_id"])] = (
                float(r["coverage"]),
                float(r["density"]),
                int(r["n_tokens"]),
            )
    ref = {}
    with (folder / REF_COPY_FILE).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            ref[r["case_id"]] = (float(r["coverage"]), float(r["density"]), int(r["n_tokens"]))
    return header, out, ref


# ----- stage 3: readouts -----


def template_flag(output: str) -> float:
    """``template_rate``'s per-case value (research v2 §1.2): the narrow normal label on the
    whitespace-normalised raw output."""
    return float(is_normal(model_input_text(output)))


def fixed_string_flag(output: str) -> float:
    return float(model_input_text(output) == FIXED_TEMPLATE)


def argmax_earliest(x: Sequence[float]) -> int:
    """Index of the highest value; ties -> the earliest (np.argmax keeps the first)."""
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise MonitorError("non-finite monitor mean")
    return int(np.argmax(arr))


def _nanmean(x: Any) -> float:
    a = np.asarray(x, dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else math.nan


def pick_stability(
    per_case: np.ndarray, groups: Sequence[str], n_resamples: int, rng: np.random.Generator
) -> list[float]:
    """Share of duplicate-group resamples in which each checkpoint has the highest mean
    (checkpoints x cases input; ties -> the earliest, as the pick)."""
    from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

    sums = cluster_sums(per_case.T, None, np.asarray(groups))
    d = bootstrap_draws(sums, draw_indices(rng, sums.n_clusters, n_resamples))
    wins = np.argmax(d.rstar, axis=1)
    return [float(np.mean(wins == i)) for i in range(per_case.shape[0])]


@dataclass
class Stratum:
    name: str
    idx: list[int]  # positions in the monitor case list
    groups: list[str]

    @property
    def n_groups(self) -> int:
        return len(set(self.groups))


def strata(cases: Sequence[str], refs: Mapping[str, str], groups: Sequence[str]) -> list[Stratum]:
    """Pooled and per reference label; within a stratum each group's in-stratum members are one
    unit (research v2 §4)."""
    lab = [is_normal(model_input_text(refs[c])) for c in cases]
    out = []
    for name, keep in (("all", None), ("normal", True), ("abnormal", False)):
        idx = [i for i, x in enumerate(lab) if keep is None or x is keep]
        out.append(Stratum(name, idx, [groups[i] for i in idx]))
    return out


def mixed_groups(cases: Sequence[str], refs: Mapping[str, str], groups: Sequence[str]) -> int:
    labels: dict[str, set[bool]] = {}
    for c, g in zip(cases, groups, strict=True):
        labels.setdefault(g, set()).add(is_normal(model_input_text(refs[c])))
    return sum(len(v) > 1 for v in labels.values())


@dataclass
class RunReadout:
    train: str
    label: str
    epochs: list[float]
    val_loss: list[float]
    rouge: dict[str, list[float]]  # form -> mean ROUGE-L per checkpoint
    loss_pick: int
    rouge_pick: dict[str, int]  # form -> index
    stability: list[float]
    shadow: dict[str, Any]
    shadow_metrics: list[str]
    cells: dict[str, Any]
    extras: dict[str, Any]
    empties: dict[str, Any]
    top_outputs: dict[str, list[tuple[str, int]]]


def run_label(meta: Mapping[str, Any]) -> str:
    return f"{meta['arm']} {meta['sched']} s{meta['seed']} lr={float(meta['lr']):.0e}"


def _iv(point: float, low: float, high: float) -> dict[str, float]:
    return {"point": float(point), "low": float(low), "high": float(high)}


def readout_one(
    cfg: Any,
    curves: Curves,
    mr: MonitorRun,
    scores: Mapping[tuple[str, int, str, str], float],
    *,
    monitor_cases: Sequence[str],
    monitor_groups: Sequence[str],
    v_groups: Sequence[str],
    v_uids: Sequence[int],
    forms: Sequence[str],
    refs: Mapping[str, str],
    copy: Mapping[tuple[str, int, str], tuple[float, float, int]] | None,
    rng_extra: np.random.Generator,
) -> RunReadout:
    from vlsft.stats.contrast import paired_intervals
    from vlsft.stats.params import shadow_check

    steps = mr.steps
    if [round(e * int(curves.meta["steps_per_epoch"])) for e in curves.epochs] != steps:
        raise MonitorError(f"{mr.train}: F5 checkpoints {curves.epochs} differ from monitor steps")
    epochs = list(curves.epochs)
    per_case = {
        f: np.array(
            [[scores[(mr.train, s, c, f)] for c in monitor_cases] for s in steps], dtype=float
        )
        for f in forms
    }
    rouge = {f: [float(v) for v in per_case[f].mean(axis=1)] for f in forms}
    loss = [float(v) for v in curves.loss()]
    tmpl = np.array([[template_flag(mr.outputs[s][c]) for c in monitor_cases] for s in steps])
    cov = dens = ntok = None
    if copy is not None:
        cov = np.array([[copy[(mr.train, s, c)][0] for c in monitor_cases] for s in steps])
        dens = np.array([[copy[(mr.train, s, c)][1] for c in monitor_cases] for s in steps])
        ntok = np.array([[copy[(mr.train, s, c)][2] for c in monitor_cases] for s in steps])

    # D-031 shadow: copy_rate only when the copy stage ran
    wanted = list(cfg.get("shadow.monitor_metrics"))
    values = {"rougeL_f1": per_case[PRIMARY_FORM], "template_rate": tmpl}
    if cov is not None:
        values["copy_rate"] = cov
    unknown = set(wanted) - {"rougeL_f1", "template_rate", "copy_rate"}
    if unknown:
        raise MonitorError(f"no per-case definition for monitor metrics {sorted(unknown)}")
    metrics = [m for m in wanted if m in values]
    monitor = {i: {m: values[m][i] for m in metrics} for i in range(len(steps))}
    val = {i: (curves.nll[i], curves.tok) for i in range(len(steps))}
    sh = shadow_check(
        cfg,
        curve=loss,
        monitor=monitor,
        val_losses=val,
        group_ids=list(v_groups),
        case_ids=list(v_uids),
        monitor_group_ids=list(monitor_groups),
        metrics=metrics,
    )

    st = strata(monitor_cases, refs, monitor_groups)
    lp = curves.best()
    level = float(cfg.get("shadow.ci_level"))
    n_res = int(cfg.get("shadow.monitor_resamples"))
    stability = pick_stability(per_case[PRIMARY_FORM], monitor_groups, n_res, rng_extra)

    # descriptive cells per checkpoint
    def cell_means(x: np.ndarray | None) -> dict[str, list[float]]:
        if x is None:
            return {}
        return {s.name: [_nanmean(x[i][s.idx]) for i in range(len(steps))] for s in st}

    cells = {
        "template_rate": cell_means(tmpl),
        "rougeL_f1": cell_means(per_case[PRIMARY_FORM]),
        "coverage": cell_means(cov),
        "density": cell_means(dens),
        "fixed_string_rate": [
            float(np.mean([fixed_string_flag(mr.outputs[s][c]) for c in monitor_cases]))
            for s in steps
        ],
        "top1_share": [_top1(mr.outputs[s], monitor_cases) for s in steps],
    }

    # extras: e5 - loss pick and late - loss pick, ROUGE-L stripped, per stratum (exploratory)
    ext: dict[str, Any] = {}
    if FINAL_EPOCH in epochs and all(e in epochs for e in LATE_EPOCHS):
        i5 = epochs.index(FINAL_EPOCH)
        late = [epochs.index(e) for e in LATE_EPOCHS]
        r = per_case[PRIMARY_FORM]
        for s in st:
            if not s.idx:
                continue
            a = {"e5": r[i5][s.idx], "late": r[late][:, s.idx].mean(axis=0)}
            b = {"e5": r[lp][s.idx], "late": r[lp][s.idx]}
            res = paired_intervals(
                a, b, clusters=s.groups, n_resamples=n_res, level=level, rng=rng_extra
            )
            ext[s.name] = {
                "e5_minus_loss_pick": _iv(res["e5"].mean_delta, res["e5"].low, res["e5"].high),
                "late_minus_loss_pick": _iv(
                    res["late"].mean_delta, res["late"].low, res["late"].high
                ),
                "n_cases": len(s.idx),
                "n_groups": s.n_groups,
                "few_groups": s.n_groups < FEW_GROUPS,
            }

    # empties (D-180 item 5): raw "", empty after normalising, 0 copy tokens
    empties = {
        "raw_empty": int(sum(mr.outputs[s][c] == "" for s in steps for c in monitor_cases)),
        "empty_after_normalize": int(
            sum(model_input_text(mr.outputs[s][c]) == "" for s in steps for c in monitor_cases)
        ),
        "zero_copy_tokens": None if ntok is None else int((ntok == 0).sum()),
    }
    if cov is not None and empties["zero_copy_tokens"]:
        empties["coverage_bounds_by_checkpoint"] = [
            [float(np.nan_to_num(cov[i], nan=v).mean()) for v in (0.0, 1.0)]
            for i in range(len(steps))
        ]
    top = {}
    for i, s in enumerate(steps):
        cnt = Counter(distinct_output_key(mr.outputs[s][c]) for c in monitor_cases)
        top[f"{epochs[i]:g}"] = cnt.most_common(5)
    return RunReadout(
        train=mr.train,
        label=run_label(curves.meta),
        epochs=epochs,
        val_loss=loss,
        rouge=rouge,
        loss_pick=lp,
        rouge_pick={f: argmax_earliest(rouge[f]) for f in forms},
        stability=stability,
        shadow=sh,
        shadow_metrics=metrics,
        cells=cells,
        extras=ext,
        empties=empties,
        top_outputs=top,
    )


def _top1(outputs: Mapping[str, str], cases: Sequence[str]) -> float:
    cnt = Counter(distinct_output_key(outputs[c]) for c in cases)
    return cnt.most_common(1)[0][1] / len(cases)


def _shadow_json(r: RunReadout) -> dict[str, Any]:
    sh = r.shadow
    rep = sh["replay"]
    out: dict[str, Any] = {
        "metrics": r.shadow_metrics,
        "rule_pick_epoch": r.epochs[rep.rule],
        "replays": {
            str(p): {
                "pick_epoch": r.epochs[x.pick],
                "stop_epoch": None if x.stop_index is None else r.epochs[x.stop_index],
                "differs": bool(rep.differs[p]),
            }
            for p, x in rep.replays.items()
        },
        "comparisons": {},
    }
    for p, comp in sh["comparisons"].items():
        out["comparisons"][str(p)] = {
            "replay_pick_epoch": r.epochs[rep.replays[p].pick],
            "rule_pick_epoch": r.epochs[rep.rule],
            "monitor_replay_minus_rule": {
                m: {"point": iv.mean_delta, "low": iv.low, "high": iv.high, "n": iv.n_complete}
                for m, iv in comp["monitor"].items()
            },
            "val_loss_gap_replay_minus_rule": {
                unit: {"point": d.point, "low": d.low, "high": d.high}
                for unit, d in comp["val_loss_gap"].items()
            },
        }
    return out


def readout_json(r: RunReadout) -> dict[str, Any]:
    lp, rp = r.loss_pick, r.rouge_pick[PRIMARY_FORM]
    return {
        "train_run": r.train,
        "label": r.label,
        "epochs": r.epochs,
        "val_loss": r.val_loss,
        "rougeL_mean": r.rouge,
        "guide_2_6": {
            "loss_pick_epoch": r.epochs[lp],
            "rouge_pick_epoch": r.epochs[rp],
            "rouge_pick_epoch_by_form": {f: r.epochs[i] for f, i in r.rouge_pick.items()},
            "differ": lp != rp,
            "at_loss_pick": {"val_loss": r.val_loss[lp], "rougeL": r.rouge[PRIMARY_FORM][lp]},
            "at_rouge_pick": {"val_loss": r.val_loss[rp], "rougeL": r.rouge[PRIMARY_FORM][rp]},
            "pick_stability": {f"{e:g}": w for e, w in zip(r.epochs, r.stability, strict=True)},
            "rule": "report both and keep the loss rule (guide §2.6 l.275)",
        },
        "d031_shadow": _shadow_json(r),
        "cells": r.cells,
        "extras_exploratory": r.extras,
        "empties": r.empties,
        "top_outputs": r.top_outputs,
    }


def _fmt(d: Mapping[str, float]) -> str:
    return f"{d['point']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"


def _cells_line(vals: Mapping[str, Sequence[float]], epochs: Sequence[float]) -> str:
    return "; ".join(
        f"{k}: " + " ".join(f"e{e:g}:{v:.2f}" for e, v in zip(epochs, xs, strict=True))
        for k, xs in vals.items()
    )


def report_md(res: Mapping[str, Any]) -> str:
    """The report, one section per reading (rule 11)."""
    ss = res["shadow_settings"]
    L = [
        "# P7 monitor readouts, official (guide §2.6; D-031 shadow, D-210)",
        "",
        "**Contains P7 outcomes. Never send to the `ask2-lr-rules` chat.**",
        "",
        f"- Analysis `{res['analysis_id']}`; score run `{res['score_run']}`; copy run "
        f"`{res.get('copy_run') or 'none'}`; code `{res.get('code', '?')}`.",
        f"- {res['n_runs']} training runs x {res['n_checkpoints']} checkpoints x "
        f"{res['n_monitor_cases']} monitor cases; groups: {res['groups']}.",
        f"- ROUGE-L: RadEval `{res['radeval']}` `rougeL` F1; form `{PRIMARY_FORM}` primary "
        "(D-091), `raw` beside it.",
        f"- Rate definitions: {DEFINITIONS} (`template_rate` = `is_normal(output)`; "
        "`copy_rate` = Grusky coverage vs findings, density beside).",
        f"- Shadow: patience {ss['patience']}, threshold {ss['threshold']}, "
        f"{ss['monitor_resamples']} / {ss['loss_gap_resamples']} resamples, "
        f"{ss['ci_level']:.0%} percentile, monitor unit {ss['monitor_unit']}.",
    ]
    if not res.get("copy_run"):
        L.append(
            "- **copy_rate pending: no copy run. The D-031 shadow comparison ran on the other "
            "metrics only.**"
        )
    L += [
        "",
        "## Guide §2.6: loss pick vs ROUGE-L pick (report both, keep the loss rule)",
        "",
        "| run | loss pick | val loss | ROUGE-L | ROUGE-L pick | val loss | ROUGE-L | differ | "
        "raw-form pick | pick stability (share of resamples) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["runs"]:
        g = r["guide_2_6"]
        stab = ", ".join(f"e{e}:{w:.2f}" for e, w in g["pick_stability"].items() if w >= 0.05)
        L.append(
            f"| {r['label']} | e{g['loss_pick_epoch']:g} | {g['at_loss_pick']['val_loss']:.4f} | "
            f"{g['at_loss_pick']['rougeL']:.4f} | e{g['rouge_pick_epoch']:g} | "
            f"{g['at_rouge_pick']['val_loss']:.4f} | {g['at_rouge_pick']['rougeL']:.4f} | "
            f"{'**yes**' if g['differ'] else 'no'} | "
            f"e{g['rouge_pick_epoch_by_form'].get('raw', float('nan')):g} | {stab} |"
        )
    L += ["", "### Curves (val loss / mean ROUGE-L stripped)", ""]
    for r in res["runs"]:
        cells = " ".join(
            f"e{e:g}:{v:.3f}/{q:.3f}"
            for e, v, q in zip(
                r["epochs"], r["val_loss"], r["rougeL_mean"][PRIMARY_FORM], strict=True
            )
        )
        L.append(f"- {r['label']}: {cells}")
    L += ["", "## D-031 shadow check", ""]
    n_diff = 0
    for r in res["runs"]:
        sh = r["d031_shadow"]
        reps = "; ".join(
            f"p{p}: e{x['pick_epoch']:g}"
            + (f" (stop e{x['stop_epoch']:g})" if x["stop_epoch"] is not None else " (no stop)")
            + (" **differs**" if x["differs"] else "")
            for p, x in sh["replays"].items()
        )
        n_diff += sum(x["differs"] for x in sh["replays"].values())
        L.append(f"- {r['label']}: rule pick e{sh['rule_pick_epoch']:g}; {reps}")
        for p, c in sh["comparisons"].items():
            mon = "; ".join(f"{m} {_fmt(v)}" for m, v in c["monitor_replay_minus_rule"].items())
            gap = "; ".join(
                f"{u} {_fmt(v)}" for u, v in c["val_loss_gap_replay_minus_rule"].items()
            )
            L.append(
                f"  - p{p}: e{c['replay_pick_epoch']:g} - e{c['rule_pick_epoch']:g}: monitor "
                f"{mon}; val-loss gap {gap}"
            )
    L += [
        "",
        f"Replayed picks that differ from the rule pick: {n_diff} of "
        f"{sum(len(r['d031_shadow']['replays']) for r in res['runs'])}. An interval that "
        'includes 0 reads "no evidence either way" (D-031). The checkpoint rule is unchanged.',
        "",
        "## Template rate (three cells), top-1 share, copy measures (descriptive)",
        "",
        f"Reference values: template {res['reference']['template']}; coverage/density "
        f"{res['reference'].get('copy', 'n/a')}.",
        "",
    ]
    for r in res["runs"]:
        c = r["cells"]
        L.append(f"- {r['label']}")
        L.append(f"  - template_rate: {_cells_line(c['template_rate'], r['epochs'])}")
        L.append(
            "  - top-1 share: "
            + " ".join(f"e{e:g}:{v:.2f}" for e, v in zip(r["epochs"], c["top1_share"], strict=True))
            + "; fixed-string bridge: "
            + " ".join(
                f"e{e:g}:{v:.2f}" for e, v in zip(r["epochs"], c["fixed_string_rate"], strict=True)
            )
        )
        if c["coverage"]:
            L.append(f"  - coverage: {_cells_line(c['coverage'], r['epochs'])}")
            L.append(f"  - density: {_cells_line(c['density'], r['epochs'])}")
        L.append(f"  - empties (D-180): {r['empties']}")
    L += [
        "",
        "## Exploratory extras (N11's ROUGE-L sibling; same outputs as the unofficial preview: "
        "a re-scoring, not a replication; read each run alone, never as a count of runs)",
        "",
        "| run | cell | cases / groups | e5 - loss pick | late (e3.5-e5) - loss pick |",
        "|---|---|---|---|---|",
    ]
    for r in res["runs"]:
        for cell, x in r["extras_exploratory"].items():
            flag = " (few groups)" if x["few_groups"] else ""
            L.append(
                f"| {r['label']} | {cell} | {x['n_cases']} / {x['n_groups']}{flag} | "
                f"{_fmt(x['e5_minus_loss_pick'])} | {_fmt(x['late_minus_loss_pick'])} |"
            )
    L.append("")
    return "\n".join(L)


def v_cases(refs: Mapping[str, Mapping[str, Any]]) -> tuple[list[int], list[str]]:
    """V uids (as integers, sorted) and their D-037 group IDs, from ``references.jsonl``."""
    v = sorted((int(c), str(r["group_id"])) for c, r in refs.items() if r["slice"] == "V")
    return [u for u, _ in v], [g for _, g in v]


def load_curves(runs_dir: Path, train: str, uids: Sequence[int]) -> Curves:
    meta = json.loads((runs_dir / train / "train_meta.json").read_text(encoding="utf-8"))
    try:
        return load_run(
            runs_dir,
            train,
            list(uids),
            want_noimg=False,
            expect={"arm": meta["arm"], "phase": meta["phase"]},
        )
    except ReadoutError as e:
        raise MonitorError(str(e)) from e


# ----- copy-stage entry (envs/train) -----


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.p7monitor", description=__doc__.splitlines()[0]
    )
    p.add_argument("mode", choices=["copy"])
    p.add_argument("--base", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--arm", type=Path, default=REPO / "configs" / "arms" / "Bt.yaml")
    p.add_argument("--stage", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--phase", help="run-ID phase (default: the stage)")
    p.add_argument("--root", type=Path, help="server root (default: paths.server_root)")
    p.add_argument("--gen-arm", default="Bt")
    p.add_argument("--expect-runs", type=int, default=None)
    p.add_argument("--out-file", type=Path, help="write the copy run ID here")
    a = p.parse_args(argv)
    from vlsft.config import load_config
    from vlsft.copy_measures import CopyMeasureError

    cfg = load_config(a.base, a.arm, stage=a.stage, pilot=a.pilot)
    root = a.root or Path(cfg.get("paths.server_root"))
    try:
        run_id = run_copy(
            cfg, root, phase=a.phase or a.stage, arm=a.gen_arm, expect_runs=a.expect_runs
        )
    except (MonitorError, CopyMeasureError) as e:
        print(f"P7 MONITOR COPY STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    if a.out_file:
        a.out_file.write_text(run_id + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
