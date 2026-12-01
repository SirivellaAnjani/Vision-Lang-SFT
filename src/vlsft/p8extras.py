"""P8's extra passes and readouts on V, a job of its own (rule 27): descriptive, pilot only.

1. **Medoid triad** (D-149, D-185 item 6, plan §14): A1's real / no-image / medoid passes per
   pilot seed, on one case set from which the medoid's whole D-037 group is dropped
   (``medoid.json``'s ``readout_excluded_group_ids``) in all three conditions. Per seed: each
   condition's mean of the three primaries and the paired differences real - medoid,
   medoid - no-image and real - no-image with 95% duplicate-group percentile intervals. Read as
   D-240 words it ("suggests", never settles presence vs content); no test.
2. **D-086's 1.05 comparison:** each primary pass again at repetition penalty 1.05. Per pass:
   outputs changed (exact string), copy measures at 1.0 and 1.05 (D-040); per seed, the change in
   the mean per-case type (i) difference (A1 real - no-image; D-145) and, where Bt's seed-9000
   pass exists, in A1 real - Bt (type (ii)), with 95% duplicate-group intervals. 1.0 stays primary
   whatever this shows (D-086). The three readings of ``research/decoding_and_seeds_choice.md``
   §1.4 are printed beside it.

The job runs after a done P8 on P8's models (its ``p8_record.json``): it generates the A1 medoid
pass and every primary pass again at 1.05 (``vlsft.generate``, one seed per GPU), scores them in
one M5 job and Bt's 1.0 pass in another (P8 never scores Bt), then reads the stripped (primary)
form of those and P8's own scoring job. A failure here never touches P8's folders (rule 27).
Every step runs under ``vlsft.watchdog`` (rule 36, warn only). Bootstrap: 10,000
duplicate-group resamples (D-100's unit), stream ``bootstrap/p8_extras``.
Cost: 7 extra V passes (per pilot seed, A1 medoid and A1 1.05 real + no-image; plus Bt 1.05 at
seed 9000) of ≈ 320 cases at batch 1, their GREEN scoring, and the scoring of Bt's 1.0 pass.

    python -m vlsft.p8extras --p8 <P8 analysis ID> --gpus 0 1

Resume (rule 27): a failed run's record (``p8extras_record.json``) names the passes and scoring
jobs that finished; pass them back so nothing done is redone:

    python -m vlsft.p8extras --p8 <ID> --gens <extra gen IDs ...> [--scores <score IDs ...>]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vlsft import manifest, runs, seeds

REPO = Path(__file__).resolve().parents[2]
PRIMARIES = ("rougeL_f1", "radgraph_partial", "green_sig_count")  # D-146
TRIAD = ("real", "no_image", "medoid")
TRIAD_DIFFS = (("real", "medoid"), ("medoid", "no_image"), ("real", "no_image"))
COPY = ("novel_1", "novel_2", "coverage", "density")  # D-040 headline measures
RESAMPLES = 10_000
LEVEL = 0.95
MOOT_CHANGED = 0.01  # D-086 reading 1: under 1% changed in every arm
log = logging.getLogger("p8extras")


class P8ExtrasError(RuntimeError):
    """The inputs of the triad or the 1.05 comparison are not what P8 should have produced."""


# ----- the medoid triad's case set (D-185 item 6) -----


def triad_case_set(
    case_sets: Mapping[str, Iterable[str]],
    excluded_group_ids: Iterable[int],
    group_of: Mapping[str, int],
) -> list[str]:
    """D-185 item 6: the one case set of the pilot V triad. The three conditions must cover the
    same cases; the medoid's D-037 group(s) leave all three. Raises if the sets differ, a case
    has no group, or no case is dropped (the excluded group is a V group: the medoid is a V
    frontal, so at least the medoid's own case must leave)."""
    if set(case_sets) != set(TRIAD):
        raise P8ExtrasError(f"triad conditions {sorted(case_sets)}, need {sorted(TRIAD)}")
    sets = {k: {str(c) for c in v} for k, v in case_sets.items()}
    first = sets["real"]
    for k, v in sets.items():
        if v != first:
            raise P8ExtrasError(
                f"triad case sets differ: {k} has {len(v)}, real has {len(first)} "
                f"({len(v ^ first)} differ)"
            )
    excl = {int(g) for g in excluded_group_ids}
    if not excl:
        raise P8ExtrasError("medoid.json lists no readout_excluded_group_ids")
    nogroup = sorted(c for c in first if c not in group_of)
    if nogroup:
        raise P8ExtrasError(f"cases without a D-037 group: {nogroup[:5]}")
    keep = sorted((c for c in first if int(group_of[c]) not in excl), key=int)
    if len(keep) == len(first):
        raise P8ExtrasError(f"no triad case is in the excluded group(s) {sorted(excl)}")
    return keep


def restrict(
    cells: Mapping[str, Mapping[str, Any]], keep: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Each condition's case -> row map cut to ``keep``; every condition must hold every case."""
    out = {}
    for cond, cell in cells.items():
        missing = [c for c in keep if c not in cell]
        if missing:
            raise P8ExtrasError(f"{cond}: {len(missing)} triad cases unscored, e.g. {missing[:3]}")
        out[cond] = {c: cell[c] for c in keep}
    if len({tuple(v) for v in out.values()}) != 1:
        raise P8ExtrasError("conditions do not share one case set after the drop")
    return out


# ----- shared pieces -----


def interval(
    diffs: np.ndarray, groups: Sequence[int], rng: np.random.Generator
) -> list[dict[str, float]]:
    """Mean per-case difference per column (NaN = that case missing for that column) and its
    95% duplicate-group percentile interval (D-100's unit)."""
    from vlsft.stats.intervals import percentile_interval
    from vlsft.stats.resample import bootstrap_draws, cluster_sums, draw_indices

    sums = cluster_sums(diffs, None, np.asarray(groups))
    d = bootstrap_draws(sums, draw_indices(rng, sums.n_clusters, RESAMPLES))
    out = []
    for j in range(diffs.shape[1]):
        lo, hi = percentile_interval(d.rstar[:, j], LEVEL)
        out.append(
            {
                "point": float(d.m_hat[j]),
                "low": lo,
                "high": hi,
                "n": int(sums.n_complete[j]),
                "degenerate": bool(d.degenerate[j]),
            }
        )
    return out


def _val(row: Mapping[str, Any] | None, metric: str) -> float:
    if row is None:
        return math.nan
    v = row.get(metric)
    return math.nan if v is None else float(v)


def score_cells(
    rows: Iterable[Mapping[str, Any]], rp_of: Mapping[str, float], form: str
) -> dict[tuple[str, int, str, float], dict[str, Mapping[str, Any]]]:
    """(arm, seed, condition, penalty) -> case_id -> score row, primary form only."""
    cells: dict[tuple[str, int, str, float], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        if r.get("form") != form:
            continue
        if r["run_id"] not in rp_of:
            raise P8ExtrasError(f"score row of unknown generation run {r['run_id']}")
        key = (str(r["arm"]), int(r["seed"]), str(r["input_condition"]), rp_of[r["run_id"]])
        cell = cells.setdefault(key, {})
        if str(r["case_id"]) in cell:
            raise P8ExtrasError(f"case {r['case_id']} twice in {key}")
        cell[str(r["case_id"])] = r
    return cells


# ----- readouts -----


def triad_readout(
    cells: Mapping[tuple[str, int, str, float], Mapping[str, Mapping[str, Any]]],
    medoid: Mapping[str, Any],
    group_of: Mapping[str, int],
    rng: np.random.Generator,
    primary_rp: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {"medoid_uid": medoid["medoid_uid"], "seeds": {}}
    seeds_ = sorted({s for a, s, c, rp in cells if a == "A1" and c == "medoid"}, reverse=True)
    if not seeds_:
        raise P8ExtrasError("no A1 medoid pass scored")
    for s in seeds_:
        cond_cells = {c: cells.get(("A1", s, c, primary_rp), {}) for c in TRIAD}
        keep = triad_case_set(
            {c: v.keys() for c, v in cond_cells.items()},
            medoid["readout_excluded_group_ids"],
            group_of,
        )
        cut = restrict(cond_cells, keep)
        groups = [int(group_of[c]) for c in keep]
        means = {
            c: {m: float(np.nanmean([_val(cut[c][k], m) for k in keep])) for m in PRIMARIES}
            for c in TRIAD
        }
        diffs = {}
        for a, b in TRIAD_DIFFS:
            mat = np.array(
                [[_val(cut[a][k], m) - _val(cut[b][k], m) for m in PRIMARIES] for k in keep]
            )
            diffs[f"{a} - {b}"] = dict(zip(PRIMARIES, interval(mat, groups, rng), strict=True))
        out["seeds"][str(s)] = {
            "n_cases": len(keep),
            "n_dropped": len(cond_cells["real"]) - len(keep),
            "dropped_groups": sorted(int(g) for g in medoid["readout_excluded_group_ids"]),
            "means": means,
            "differences": diffs,
        }
    return out


def changed_outputs(a: Mapping[str, str], b: Mapping[str, str]) -> dict[str, Any]:
    if set(a) != set(b):
        raise P8ExtrasError("the 1.0 and 1.05 passes cover different cases")
    n = sum(a[c] != b[c] for c in a)
    return {"changed": n, "n": len(a), "rate": n / len(a) if a else math.nan}


def copy_means(
    outputs: Mapping[str, str], findings: Mapping[str, str], measure: Callable[[str, str], Any]
) -> dict[str, dict[str, float]]:
    """Per-case copy measures (D-040) -> mean per measure (NaN-skipping) and its NaN count."""
    vals = {k: [] for k in COPY}
    for c, out in outputs.items():
        m = measure(findings[c], out)
        for k in COPY:
            vals[k].append(float(getattr(m, k)))
    return {
        k: {"mean": float(np.nanmean(v)) if np.isfinite(v).any() else math.nan,
            "nan": int(np.isnan(v).sum())}
        for k, v in vals.items()
    }  # fmt: skip


def rp_readout(
    cells: Mapping[tuple[str, int, str, float], Mapping[str, Mapping[str, Any]]],
    outputs: Mapping[tuple[str, int, str, float], Mapping[str, str]],
    group_of: Mapping[str, int],
    rng: np.random.Generator,
    primary_rp: float,
    rp: float,
    copy_of: Callable[[Mapping[str, str]], dict[str, dict[str, float]]] | None,
) -> dict[str, Any]:
    """D-086: changed outputs and copy measures per pass pair; change in the mean per-case Δ."""
    pairs = sorted(
        {(a, s, c) for a, s, c, r in outputs if r == rp},
        key=lambda t: (t[0], -t[1], t[2]),
    )
    if not pairs:
        raise P8ExtrasError(f"no pass at repetition penalty {rp}")
    out: dict[str, Any] = {"penalty": rp, "passes": {}, "delta_change": {}, "not_computed": {}}
    for a, s, c in pairs:
        lo, hi = outputs.get((a, s, c, primary_rp)), outputs[(a, s, c, rp)]
        if lo is None:
            raise P8ExtrasError(f"{a} s{s} {c}: no {primary_rp} pass to compare")
        rec: dict[str, Any] = changed_outputs(lo, hi)
        if copy_of is not None:
            rec["copy_primary"], rec["copy_rp"] = copy_of(lo), copy_of(hi)
        out["passes"][f"{a} s{s} {c}"] = rec

    def change(x: tuple, y: tuple, label: str) -> None:
        need = [(*x, primary_rp), (*y, primary_rp), (*x, rp), (*y, rp)]
        missing = [k for k in need if k not in cells]
        if missing:  # said in the report, never skipped silently (review M2)
            out["not_computed"][label] = f"unscored: {missing}"
            return
        ids = sorted(set.intersection(*(set(cells[k]) for k in need)), key=int)
        mat = np.array(
            [
                [
                    (_val(cells[need[2]][i], m) - _val(cells[need[3]][i], m))
                    - (_val(cells[need[0]][i], m) - _val(cells[need[1]][i], m))
                    for m in PRIMARIES
                ]
                for i in ids
            ]
        )
        groups = [int(group_of[i]) for i in ids]
        out["delta_change"][label] = dict(zip(PRIMARIES, interval(mat, groups, rng), strict=True))

    bt_seeds = {s for a, s, _ in pairs if a == "Bt"}  # P8 runs Bt at seed 9000 only (D-113)
    if not bt_seeds:
        out["not_computed"]["type (ii): A1 real - Bt"] = "no Bt pass (P8 ran without --bt-p7)"
    for s in sorted({s for a, s, _ in pairs if a == "A1"}, reverse=True):
        change(("A1", s, "real"), ("A1", s, "no_image"), f"type (i) A1 s{s}: real - no_image")
        if s in bt_seeds:
            change(("A1", s, "real"), ("Bt", s, "no_image"), f"type (ii) s{s}: A1 real - Bt")
    rates = [p["rate"] for p in out["passes"].values()]
    moves = [
        m
        for lab, per in out["delta_change"].items()
        for m, iv in per.items()
        if not (iv["low"] <= 0.0 <= iv["high"])
    ]
    if all(r < MOOT_CHANGED for r in rates):
        out["reading"] = "under 1% of outputs changed in every pass: the penalty question was moot"
    elif not moves:
        out["reading"] = (
            "more than 1% changed somewhere, but every Δ-change interval includes 0: 1.05 shifts "
            "absolute outputs, not the image effect"
        )
    else:
        out["reading"] = (
            f"the Δ moves (interval excludes 0) for {len(moves)} metric x contrast cell(s): "
            "report as a finding; the Qwen default would have changed the comparison"
        )
    out["reading"] += " (1.0 stays primary whatever this shows, D-086)"
    return out


def _iv(iv: Mapping[str, float]) -> str:
    return f"{iv['point']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}] (n {iv['n']})"


def report(res: Mapping[str, Any]) -> str:
    lines = ["# P8 extras: medoid triad and the 1.05 comparison (V, pilot, descriptive)", ""]
    t = res["triad"]
    lines += [f"## Medoid triad (medoid uid {t['medoid_uid']}; D-149, D-185, D-240)", ""]
    if t.get("off"):
        lines.append(f"- not run: `{t['off']}` is false for this arm")
    for s, r in t["seeds"].items():
        lines.append(
            f"- seed {s}: {r['n_cases']} cases; {r['n_dropped']} dropped (D-037 group(s) "
            f"{r['dropped_groups']}) from all three conditions"
        )
        for c in TRIAD:
            lines.append(f"  - {c}: " + ", ".join(f"{m} {r['means'][c][m]:.4f}" for m in PRIMARIES))
        for lab, per in r["differences"].items():
            lines.append(f"  - {lab}: " + "; ".join(f"{m} {_iv(iv)}" for m, iv in per.items()))
    lines += [
        "",
        "Readings (descriptive, D-240): no-image ≈ medoid ≈ real → no sign of an input-shift "
        "issue; no-image ≪ medoid ≈ real → suggests dependence on image presence; medoid ≪ "
        "real → suggests content matters. One fixed medoid, not content-free (D-185 item 8).",
        "",
    ]
    r = res["rp"]
    lines += [f"## Repetition penalty {r['penalty']:g} vs 1.0 (D-086)", ""]
    for k, p in r["passes"].items():
        line = f"- {k}: {p['changed']}/{p['n']} outputs changed ({100 * p['rate']:.1f}%)"
        if "copy_primary" in p:
            line += "; copy " + ", ".join(
                f"{m} {p['copy_primary'][m]['mean']:.2f}→{p['copy_rp'][m]['mean']:.2f}"
                for m in COPY
            )
        lines.append(line)
    for lab, per in r["delta_change"].items():
        lines.append(f"- Δ change, {lab}: " + "; ".join(f"{m} {_iv(iv)}" for m, iv in per.items()))
    for lab, why in r.get("not_computed", {}).items():
        lines.append(f"- Δ change, {lab}: NOT COMPUTED ({why})")
    lines += ["", f"**Reading:** {r['reading']}"]
    return "\n".join(lines) + "\n"


# ----- the job -----


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def extra_cmds(
    rec: Mapping[str, Any], root: Path, *, medoid: bool
) -> list[tuple[int, list[str], str]]:
    """The passes this job generates on P8's models: the A1 medoid pass (when ``passes.medoid``)
    and every primary pass again at D-086's 1.05; never a primary pass (P8 has those)."""
    from vlsft import p8

    models = [*rec["models"], *rec.get("bt_models", [])]
    primary = {w for _, _, w in p8.gen_cmds(models, root)}
    every = p8.gen_cmds(models, root, medoid=medoid, rp_compare=p8.RP_COMPARE)
    return [c for c in every if c[2] not in primary]


def head_label(h: Mapping[str, Any], primary_rp: float) -> str:
    """A generation head as ``gen_cmds`` labels its command (``gen A1 s9000 real rp1.05``)."""
    rp = h["repetition_penalty"]
    tail = f" rp{rp:g}" if rp != primary_rp else ""
    return f"gen {h['arm']} s{h['seed']} {h['condition']}{tail}"


def plan_gens(
    cmds: Sequence[tuple[int, list[str], str]],
    reused: Sequence[Mapping[str, Any]],
    train_runs: Iterable[str],
    primary_rp: float,
    *,
    checkpoints: Mapping[str, str] | None = None,
    expected_n: int | None = None,
) -> list[tuple[int, list[str], str]]:
    """Resume (rule 27): the extra commands still to run, given finished passes (heads) passed
    back with ``--gens``. A reused pass must be one of this P8's extras, on one of its models,
    at the expected checkpoint/split/row-count, not a ``-r<N>`` repeat, and appear once."""
    import re

    wanted = {w for _, _, w in cmds}
    models = set(train_runs)
    have: set[str] = set()
    for h in reused:
        lab = head_label(h, primary_rp)
        if lab not in wanted:
            raise P8ExtrasError(f"--gens {h['gen']} ({lab}) is not one of this P8's extra passes")
        if h["parent_run"] not in models:
            raise P8ExtrasError(f"--gens {h['gen']}: trained by {h['parent_run']}, not this P8")
        if re.search(r"-r\d+-\d{8}-\d{6}-", str(h["gen"])):
            raise P8ExtrasError(f"--gens {h['gen']}: repeat pass (-rN) is not a P8 extra pass")
        if checkpoints is not None and h.get("checkpoint") is not None:
            want_ckpt = checkpoints.get(h["parent_run"])
            if want_ckpt is not None and h["checkpoint"] != want_ckpt:
                raise P8ExtrasError(
                    f"--gens {h['gen']}: checkpoint {h['checkpoint']}, expected {want_ckpt}"
                )
        if h.get("split") is not None and h["split"] != "V":
            raise P8ExtrasError(f"--gens {h['gen']}: split {h['split']}, expected V")
        if expected_n is not None and h.get("n") is not None and int(h["n"]) != expected_n:
            raise P8ExtrasError(f"--gens {h['gen']}: n={h['n']}, expected {expected_n}")
        if lab in have:
            raise P8ExtrasError(f"--gens: two passes for {lab}")
        have.add(lab)
    return [c for c in cmds if c[2] not in have]


def plan_scores(
    groups: Sequence[tuple[str, list[str]]], reused: Mapping[str, set[str]]
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Resume: which scoring groups a finished score job (``--scores``; its scored generation
    run IDs) already covers exactly, and which still have to run."""
    done: list[str] = []
    todo: list[tuple[str, list[str]]] = []
    left = dict(reused)
    for what, ids in groups:
        hit = [sid for sid, scored in left.items() if scored == set(ids)]
        if hit:
            done.append(hit[0])
            del left[hit[0]]
        else:
            todo.append((what, ids))
    if left:
        raise P8ExtrasError(f"--scores {sorted(left)} match no scoring group of this run")
    return done, todo


def score_groups(
    extra_heads: Sequence[Mapping[str, Any]], bt_gens: Sequence[str]
) -> list[tuple[str, list[str]]]:
    """The scoring jobs: the extra passes in one, Bt's 1.0 pass(es) in another (P8 never scores
    Bt, and the M5 scorer refuses one (arm, seed, condition) twice in a job: Bt's 1.0 and 1.05
    passes share it). Raises if a group would repeat one."""
    groups = [("score extras", [h["gen"] for h in extra_heads])]
    if bt_gens:
        groups.append(("score Bt 1.0", list(bt_gens)))
    keys = [(h["arm"], h["seed"], h["condition"]) for h in extra_heads]
    if len(keys) != len(set(keys)):
        raise P8ExtrasError(f"an extra (arm, seed, condition) repeats: {sorted(keys)}")
    return groups


def extras_job(
    cfg: Any,
    root: Path,
    p8_id: str,
    *,
    gpus: Sequence[str] = ("0",),
    push: bool = True,
    tokenizer_factory: Any = None,
    reuse_gens: Sequence[str] = (),
    reuse_scores: Sequence[str] = (),
) -> Path:
    """Generate the medoid and 1.05 passes on P8's models, score them (and Bt's 1.0 pass), read
    both readouts, write ``p8extras_report.md``. Every step under the stall watchdog (rule 36,
    warn only), each its own job folder (rule 27); P8's own folders are only read."""
    from vlsft import p8

    hb = p8.heartbeat("p8extras inputs")
    hb.__enter__()
    try:
        return _extras_job(
            cfg, root, p8_id, gpus, push, tokenizer_factory, reuse_gens, reuse_scores, hb
        )
    finally:
        hb.__exit__(None, None, None)


def _extras_job(
    cfg: Any,
    root: Path,
    p8_id: str,
    gpus: Sequence[str],
    push: bool,
    tokenizer_factory: Any,
    reuse_gens: Sequence[str],
    reuse_scores: Sequence[str],
    hb: Any,
) -> Path:
    from vlsft import frozen, p8
    from vlsft import model as M
    from vlsft.copy_measures import case_measures, trienes_tokenizer
    from vlsft.p7 import groups_of
    from vlsft.p7monitor import read_findings

    p8_folder = root / "analysis" / p8_id
    if runs.read_status(p8_folder) != runs.DONE:
        raise P8ExtrasError(f"{p8_id}: P8 is not done")
    rec = json.loads((p8_folder / "p8_record.json").read_text("utf-8"))
    primary_rp = float(cfg.get("generation.repetition_penalty"))
    form = cfg.get("scoring.forms")["primary"]
    split = groups_of(M.frozen_split(cfg, root))
    group_of = {str(u): g for u, (sl, g) in split.items() if sl == "V"}
    pin = cfg.get("frozen.medoid")
    mfolder = frozen.load_frozen(
        root / "data" / "processed", pin["name"], pin["version"], pin["sha256"]
    )
    medoid = json.loads((mfolder / "medoid.json").read_text("utf-8"))
    use_medoid = bool(cfg.get("passes.medoid"))
    cmds = extra_cmds(rec, root, medoid=use_medoid)
    # the cheap inputs load before any GPU work, so a missing file fails in seconds (review N2)
    findings = read_findings(cfg, root, sorted(group_of, key=int))
    tok = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else trienes_tokenizer(root / cfg.get("copy.punkt_dir"))
    )
    hb.__exit__(None, None, None)  # the GPU stages are watched by run_cmd

    runs.pin_code(REPO)  # every step runs the same commit
    aid = runs.build_analysis_id(phase="pilot", what="p8extras")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler = manifest.setup_job_logging(folder)
    job: dict[str, Any] = {"p8": p8_id, "extra_gens": [], "scores": []}
    res: dict[str, Any] | None = None
    try:
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"medoid/SHA256SUMS": pin["sha256"]},
            determinism="bootstrap stream bootstrap/p8_extras (D-158)",
        )
        with p8.heartbeat("p8extras resume reads"):
            for g in [*reuse_gens, *reuse_scores]:
                if runs.read_status(root / "runs" / g) != runs.DONE:
                    raise P8ExtrasError(f"reused {g}: STATUS is not done")
            reused = [p8.gen_head(root, g) for g in reuse_gens]
            scored = {
                sid: {str(r["run_id"]) for r in _rows(root / "runs" / sid / "scores.jsonl")}
                for sid in reuse_scores
            }
            expected_n = p8.gen_head(root, rec["gens"][0])["n"] if rec.get("gens") else None
        all_models = [*rec["models"], *rec.get("bt_models", [])]
        train_runs = [m["train_run"] for m in all_models]
        checkpoints = {m["train_run"]: m["checkpoint"] for m in all_models}
        todo = plan_gens(
            cmds,
            reused,
            train_runs,
            primary_rp,
            checkpoints=checkpoints,
            expected_n=expected_n,
        )
        known_for_scores = set(reuse_gens) | set(rec.get("bt_gens", []))
        for sid, s_ids in scored.items():
            if not s_ids.issubset(known_for_scores):
                missing = sorted(s_ids - known_for_scores)
                raise P8ExtrasError(
                    f"--scores {sid} covers runs not in --gens / P8 bt_gens: {missing}"
                )
        job["extra_gens"] = list(reuse_gens)
        if todo:
            p8.run_gens(todo, gpus, done=job["extra_gens"])
        extra = list(job["extra_gens"])
        heads = [p8.gen_head(root, g) for g in extra]
        if any(p8.is_primary(h, primary_rp) for h in heads):
            raise P8ExtrasError("a primary pass among the extras")
        got = sorted(head_label(h, primary_rp) for h in heads)
        if got != sorted(w for _, _, w in cmds):
            raise P8ExtrasError(f"extra passes {got}, expected {sorted(w for _, _, w in cmds)}")
        groups = score_groups(heads, rec.get("bt_gens", []))
        job["scores"], todo_scores = plan_scores(groups, scored)
        for what, ids in todo_scores:
            job["scores"].append(p8.score_runs(ids, what, gpu=gpus[0], log_dir=None))
        gens = [*rec["gens"], *rec.get("bt_gens", []), *extra]
        score_ids = [rec["score"], *job["scores"]]

        rp_of: dict[str, float] = {}
        outputs: dict[tuple[str, int, str, float], dict[str, str]] = {}
        inputs: dict[str, str] = {}
        score_rows: list[dict[str, Any]] = []
        with p8.heartbeat("p8extras reads"):
            for g in gens:
                gf = root / "runs" / g
                if runs.read_status(gf) != runs.DONE:
                    raise P8ExtrasError(f"{g}: STATUS is not done")
                rows = _rows(gf / "generations.jsonl")
                rp = float(rows[0]["decoding"]["repetition_penalty"])
                rp_of[g] = rp
                key = (rows[0]["arm"], int(rows[0]["seed"]), rows[0]["input_condition"], rp)
                if key in outputs:
                    raise P8ExtrasError(f"two passes for {key}")
                outputs[key] = {str(r["case_id"]): r["output"] for r in rows}
                inputs[f"{g}/generations.jsonl"] = frozen.sha256_file(gf / "generations.jsonl")
            for sid in score_ids:
                sf = root / "runs" / sid
                if runs.read_status(sf) != runs.DONE:
                    raise P8ExtrasError(f"{sid}: STATUS is not done")
                score_rows += _rows(sf / "scores.jsonl")
                inputs[f"{sid}/scores.jsonl"] = frozen.sha256_file(sf / "scores.jsonl")
        (folder / "inputs_read.json").write_text(json.dumps(inputs, indent=2) + "\n", "utf-8")
        cells = score_cells(score_rows, rp_of, form)

        rng = seeds.stream(cfg, "bootstrap", "p8_extras")

        def copy_of(outs: Mapping[str, str]) -> dict[str, dict[str, float]]:
            return copy_means(outs, findings, lambda f, o: case_measures(f, o, tok))

        with p8.heartbeat("p8extras readouts"):
            triad = (
                triad_readout(cells, medoid, group_of, rng, primary_rp)
                if use_medoid
                else {"medoid_uid": medoid["medoid_uid"], "seeds": {}, "off": "passes.medoid"}
            )
            rp_vals = sorted({rp for *_, rp in outputs if rp != primary_rp})
            if len(rp_vals) != 1:
                raise P8ExtrasError(f"expected one comparison penalty, got {rp_vals}")
            rpr = rp_readout(cells, outputs, group_of, rng, primary_rp, rp_vals[0], copy_of)
        res = {"p8": p8_id, "triad": triad, "rp": rpr}
        (folder / "p8extras.json").write_text(
            json.dumps(res, indent=2, sort_keys=True) + "\n", "utf-8"
        )
        (folder / "p8extras_report.md").write_text(report(res), "utf-8")
        runs.write_sources(folder, [p8_id, *gens, *score_ids])
        runs.set_status(folder, runs.DONE)
    except BaseException as e:
        job["error"] = f"{type(e).__name__}: {e}"
        runs.set_status(folder, p8.failed_status(job["error"]))
        raise
    finally:
        (folder / "p8extras_record.json").write_text(
            json.dumps(job, indent=2, default=str) + "\n", "utf-8"
        )
        manifest.finalize_manifest(folder, cfg)
        logging.getLogger().removeHandler(handler)
        handler.close()
    if push:
        script = REPO / "scripts" / "push_results.sh"
        for rid in [*job["extra_gens"], *job["scores"], aid]:
            if p8.run_cmd(["bash", str(script), rid], f"push {rid}", env=None):
                print(f"push of {rid} failed: bash scripts/push_results.sh {rid}", flush=True)
    print(report(res), flush=True)
    return folder


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.p8extras", description=__doc__.splitlines()[0]
    )
    p.add_argument("--p8", required=True, help="the P8 analysis ID (its record names the models)")
    p.add_argument("--gpus", nargs="+", default=["0"], help="GPU indices; two = one seed each")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--gens", nargs="*", default=[], help="resume: finished extra gen run IDs")
    p.add_argument("--scores", nargs="*", default=[], help="resume: finished extra score run IDs")
    p.add_argument("--server-root", type=Path, default=None)
    a = p.parse_args(argv)
    from vlsft import p8
    from vlsft.train import load_cfg

    p8.signals_raise()
    cfg = load_cfg("A1")
    root = a.server_root or Path(cfg.get("paths.server_root"))
    extras_job(
        cfg,
        root,
        a.p8,
        gpus=a.gpus,
        push=not a.no_push,
        reuse_gens=a.gens,
        reuse_scores=a.scores,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
