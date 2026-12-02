"""A26 adaptive fine-tuning: paired statistical analysis & report (D-229, D-230, D-232).

CPU-only analysis job (rule 27) reading a completed A26 test-evaluation job (``ablA26-eval-*``)
and a completed main-run stage-T evaluation job (``main-mgent-*``), plus the frozen ``split-v1``
table for D-037 duplicate groups and normal/abnormal strata.

Readouts (``planning/ablations.md`` A26; ``planning/analysis_plan.md`` §16):
- **Report-only training dynamics:** trigger epochs, resumptions, stop reason, final epoch, F5
  best epoch & val loss, final F5 val loss, and F5 trigger-replay agreement per arm x seed.
- **Primary readout (``final`` vs Main ``pick``)** and **Secondary readout (``pick`` vs Main
  ``pick``)** — plus optional comparison vs Main ``e5`` (D-238) when present in ``main_gen``:
  1. Per-arm absolute performance: ``A1 (real): AFT - Main`` and ``Bt (no_image): AFT - Main``.
  2. Within-A1 image effect (Type i): ``Delta_i,AFT``, ``Delta_i,Main``, and schedule shift
     ``S_i = Delta_i,AFT - Delta_i,Main``.
  3. Between-arm image effect (Type ii): ``Delta_ii,AFT``, ``Delta_ii,Main``, and schedule shift
     ``S_ii = Delta_ii,AFT - Delta_ii,Main``.
  4. AFT internal cool-down effect: ``AFT final - AFT pick`` (A1 real, Bt, and Delta_i).
  5. Exploratory normal vs abnormal stratum breakdown (from ``split.csv`` ``label_normal``).
  6. Forms: ``stripped`` (primary, D-091) and ``raw`` (XXXX sensitivity, D-172 R5).

Statistical methods (exploratory, outside headline Holm families; D-128, D-130, D-146, D-209):
- Exact 252-split unpaired permutation p-value over the 5 + 5 seed means (D-128) + Holm-3 across
  the 3 primaries (``rougeL_f1``, ``radgraph_partial``, ``green_sig_count``).
- Secondary paired-t 95% CI on the 5 seed-paired differences.
- Case-level D-037 cluster-bootstrap paired contrast (``vlsft.stats.contrast.paired_contrast``:
  95% percentile CI, group sign-flip p, studentized + percentile TOST vs +/- delta, D-209 guard).
- Orientation: positive ALWAYS means better (``green_sig_count`` negated in diffs/deltas; raw
  error counts are also reported for arm means).

    python -m vlsft.aft_analysis --aft-eval <ablA26-eval-...> --main-t <main-mgent-...>
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from vlsft import aft, frozen, manifest, runs, seeds
from vlsft import p2 as P2
from vlsft.aft_eval import push_aft_all
from vlsft.main_gen import heartbeat, unpushed
from vlsft.stats.contrast import paired_contrast, paired_intervals
from vlsft.stats.errors import StatsError
from vlsft.stats.multiplicity import holm
from vlsft.stats.resample import MIN_RESAMPLES

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("aft_analysis")
PHASE = aft.PHASE  # "ablA26"
PRIMARIES = ("rougeL_f1", "radgraph_partial", "green_sig_count")
LOWER_IS_BETTER = frozenset({"green_sig_count"})
FORMS = ("stripped", "raw")
TEST_SLICES = ("T20", "T10")
PERM_BATCH = 10_000
TOL_252 = 1e-12


def say(msg: str) -> None:
    log.info("%s", msg)
    print(msg, flush=True)


def _exit_on_signal(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


class AFTAnalysisError(RuntimeError):
    """An A26 analysis input is missing, unfinished, or misaligned."""


# ----- 1. Core statistical helpers (D-128, D-130, D-209) -----


def exact_252(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided exact permutation p over every split of pooled model means (D-128)."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.size < 2 or ya.size < 2 or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise StatsError("each group needs >= 2 finite model means for exact_252")
    pool = np.concatenate([xa, ya])
    obs = abs(float(xa.mean()) - float(ya.mean()))
    tol = TOL_252 * max(1.0, float(np.abs(pool).max()))
    n, k = pool.size, xa.size
    hits = total = 0
    for idx in itertools.combinations(range(n), k):
        mask = np.zeros(n, dtype=bool)
        mask[list(idx)] = True
        stat = abs(float(pool[mask].mean()) - float(pool[~mask].mean()))
        if stat >= obs - tol:
            hits += 1
        total += 1
    return hits / total


def paired_t(d: Sequence[float], level: float = 0.95) -> dict[str, float]:
    """Secondary paired-t interval on the 5 seed-paired differences (D-128)."""
    arr = np.asarray(d, dtype=float)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        raise StatsError("paired_t needs >= 2 finite differences")
    m = float(arr.mean())
    s = float(arr.std(ddof=1))
    n = int(arr.size)
    half = float(sps.t.ppf(0.5 + level / 2.0, n - 1)) * s / math.sqrt(n) if s > 0 else 0.0
    return {"mean": m, "sd": s, "low": m - half, "high": m + half, "level": level, "n_pairs": n}


def orient(arr: np.ndarray, metric: str) -> np.ndarray:
    """Orient scores so positive = better (negates lower-is-better counts like green_sig_count)."""
    return -arr if metric in LOWER_IS_BETTER else arr


def _complete_mask(*arrays: np.ndarray) -> np.ndarray:
    ok = np.ones(arrays[0].shape[0], dtype=bool)
    for arr in arrays:
        ok &= np.all(np.isfinite(arr), axis=1)
    return ok


def _parse_bool(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise AFTAnalysisError(f"cannot parse boolean value {val!r} in split.csv")


@dataclass(frozen=True)
class CaseTable:
    case_ids: tuple[str, ...]
    groups: np.ndarray  # (n,) int64 D-037 duplicate group IDs
    is_normal: np.ndarray  # (n,) bool from split.csv label_normal


def load_test_cases(split_csv: Path) -> CaseTable:
    """Load test cases (T20 + T10), sorted by integer uid, with D-037 groups and normal labels."""
    rows: list[tuple[int, int, bool]] = []
    with split_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["slice"] in TEST_SLICES:
                rows.append((int(r["uid"]), int(r["group_id"]), _parse_bool(r["label_normal"])))
    if not rows:
        raise AFTAnalysisError(f"no {TEST_SLICES} rows in {split_csv}")
    rows.sort(key=lambda t: t[0])
    return CaseTable(
        case_ids=tuple(str(r[0]) for r in rows),
        groups=np.array([r[1] for r in rows], dtype=np.int64),
        is_normal=np.array([r[2] for r in rows], dtype=bool),
    )


def _load_score_files(
    runs_dir: Path,
    score_ids: Sequence[str],
    form: str,
    case_index: Mapping[str, int],
    *,
    arm: str,
    seed: int,
    condition: str,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Merge score runs (e.g. T20 + T10) into per-metric 1-D arrays aligned to ``case_index``."""
    n = len(case_index)
    mats = {m: np.full(n, np.nan, dtype=float) for m in PRIMARIES}
    seen: set[int] = set()
    counts = {"rows": 0, "empty": 0, "hit_cap": 0, "too_short": 0, "green_missing": 0}
    for sid in score_ids:
        sdir = runs_dir / sid
        if not (sdir / runs.STATUS_FILE).is_file() or runs.read_status(sdir) != runs.DONE:
            raise AFTAnalysisError(f"score run {sid}: missing or STATUS != done")
        spath = sdir / "scores.jsonl"
        if not spath.is_file():
            raise AFTAnalysisError(f"score run {sid}: missing scores.jsonl")
        with spath.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("form") != form:
                    continue
                if (
                    row.get("arm") != arm
                    or isinstance(row.get("seed"), bool)
                    or int(row["seed"]) != int(seed)
                    or row.get("input_condition") != condition
                    or row.get("split") != "T"
                    or row.get("donor_pass") is not None
                ):
                    raise AFTAnalysisError(
                        f"{sid}: score row metadata mismatch "
                        f"(got arm={row.get('arm')!r} seed={row.get('seed')!r} "
                        f"cond={row.get('input_condition')!r} split={row.get('split')!r} "
                        f"donor={row.get('donor_pass')!r}; expected {arm} s{seed} {condition} T)"
                    )
                cid = str(row["case_id"])
                if cid not in case_index:
                    raise AFTAnalysisError(f"{sid}: unexpected test case_id {cid!r}")
                i = case_index[cid]
                if i in seen:
                    raise AFTAnalysisError(f"{sid}: duplicate case_id {cid!r} for form {form!r}")
                seen.add(i)
                counts["rows"] += 1
                counts["empty"] += int(bool(row.get("output_empty")))
                counts["hit_cap"] += int(bool(row.get("hit_cap")))
                counts["too_short"] += int(bool(row.get("too_short")))
                for m in PRIMARIES:
                    val = row.get(m)
                    if isinstance(val, bool):
                        raise AFTAnalysisError(f"{sid}: boolean value {val!r} for metric {m}")
                    mats[m][i] = math.nan if val is None else float(val)
                if math.isnan(mats["green_sig_count"][i]):
                    counts["green_missing"] += 1
    if len(seen) != n:
        raise AFTAnalysisError(
            f"score runs {list(score_ids)} ({form}): covered {len(seen)} of {n} test cases"
        )
    return mats, counts


def _index_scores_from_record(
    rec: Mapping[str, Any],
    *,
    view: str,
    arm: str,
    condition: str,
    main_seeds: Sequence[int],
    fallback_view_for_seed: Mapping[int, str] | None = None,
) -> dict[int, list[str]]:
    """Map seed -> [score_run_id_T20, score_run_id_T10] from an eval/main_gen result JSON."""
    score_by_gen = {
        s["gen_run"]: s["score_run"]
        for s in rec.get("scores", [])
        if s.get("result") == "done" and s.get("gen_run") and s.get("score_run")
    }
    by_seed: dict[int, dict[str, str]] = {int(s): {} for s in main_seeds}
    for g in rec.get("gens", []):
        if g.get("result") != "done" or not g.get("gen_run"):
            continue
        if (
            g.get("arm") != arm
            or g.get("condition") != condition
            or g.get("repeat")
            or g.get("is_d055")
        ):
            continue
        seed = int(g["seed"])
        if seed not in by_seed:
            continue
        want_view = (fallback_view_for_seed or {}).get(seed, view)
        if g.get("view") != want_view:
            continue
        sl = str(g["slice"])
        if sl not in TEST_SLICES:
            continue
        gid = str(g["gen_run"])
        if gid not in score_by_gen:
            raise AFTAnalysisError(
                f"gen run {gid} ({arm} s{seed} {sl} {condition} {want_view}) has no done score run"
            )
        if sl in by_seed[seed]:
            raise AFTAnalysisError(f"duplicate pass for {arm} s{seed} {sl} {condition} {want_view}")
        by_seed[seed][sl] = score_by_gen[gid]
    out: dict[int, list[str]] = {}
    for seed in main_seeds:
        seed = int(seed)
        got = by_seed[seed]
        if set(got) != set(TEST_SLICES):
            raise AFTAnalysisError(
                f"{arm} s{seed} {condition} view={view}: got slices {sorted(got)}, "
                f"need {list(TEST_SLICES)}"
            )
        out[seed] = [got[sl] for sl in TEST_SLICES]
    return out


def load_cell_matrix(
    runs_dir: Path,
    rec: Mapping[str, Any],
    *,
    view: str,
    arm: str,
    condition: str,
    main_seeds: Sequence[int],
    cases: CaseTable,
    form: str,
    fallback_view_for_seed: Mapping[int, str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[int, dict[str, int]]]:
    """Return ({metric: (N_cases, S_seeds)}, {seed: quality_counts}) for one arm/cond/view cell."""
    case_index = {cid: i for i, cid in enumerate(cases.case_ids)}
    per_seed_sids = _index_scores_from_record(
        rec,
        view=view,
        arm=arm,
        condition=condition,
        main_seeds=main_seeds,
        fallback_view_for_seed=fallback_view_for_seed,
    )
    n, s = len(cases.case_ids), len(main_seeds)
    mats = {m: np.full((n, s), np.nan, dtype=float) for m in PRIMARIES}
    counts: dict[int, dict[str, int]] = {}
    for j, seed in enumerate(main_seeds):
        seed = int(seed)
        col, cnt = _load_score_files(
            runs_dir,
            per_seed_sids[seed],
            form,
            case_index,
            arm=arm,
            seed=seed,
            condition=condition,
        )
        for m in PRIMARIES:
            mats[m][:, j] = col[m]
        counts[seed] = cnt
    return mats, counts


def _aft_fallback_views(aft_rec: Mapping[str, Any], arm: str, view: str) -> dict[int, str]:
    """When both final and pick were requested and pick == final, aft_eval ran only ``final``."""
    if view != "pick" or "final" not in aft_rec.get("views", []):
        return {}
    return {
        int(m["seed"]): "final"
        for m in aft_rec.get("models", [])
        if m.get("arm") == arm and m.get("pick_equals_final")
    }


def _main_fallback_views(main_rec: Mapping[str, Any], arm: str, view: str) -> dict[int, str]:
    """When Main pick == e5 on a seed, main_gen generated only ``pick``; map ``e5`` -> ``pick``."""
    if view != "e5":
        return {}
    return {
        int(m["seed"]): "pick"
        for m in main_rec.get("models", [])
        if m.get("arm") == arm and m.get("checkpoint") == m.get("final_checkpoint")
    }


# ----- 2. Paired contrast computation -----


def _spawn(rng: np.random.Generator) -> np.random.Generator:
    return np.random.default_rng(rng.integers(0, 2**63 - 1))


def compare_matrices(
    a_mats: Mapping[str, np.ndarray],
    b_mats: Mapping[str, np.ndarray],
    cases: CaseTable,
    *,
    margins: Mapping[str, float],
    strict_margins: Mapping[str, float],
    alpha: float,
    ci_level: float,
    ci_method: str,
    tost_methods: Sequence[str],
    n_boot: int,
    n_perm: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator,
    orient_inputs: bool = True,
) -> dict[str, Any]:
    """Compare two (N, S) matrices ``a`` vs ``b`` (positive = ``a`` better / higher).

    Returns per-metric: raw means (a, b), oriented diff (a - b), 5 per-seed means & diffs,
    D-128 exact 252-split p + Holm-3, paired-t 95% CI, and M2 ``paired_contrast`` (D-037 cluster
    95% CI, group sign-flip p + Holm-3, studentized + percentile TOST vs +/- delta, D-209 guard).
    """
    a_avg: dict[str, np.ndarray] = {}
    b_avg: dict[str, np.ndarray] = {}
    per_metric: dict[str, dict[str, Any]] = {}
    assessable: list[str] = []

    for m in PRIMARIES:
        a_raw, b_raw = a_mats[m], b_mats[m]
        ok = _complete_mask(a_raw, b_raw)
        n_ok = int(ok.sum())
        if n_ok < 2:
            per_metric[m] = {
                "assessed": False,
                "n_complete": n_ok,
                "note": "fewer than 2 complete cases",
            }
            continue
        assessable.append(m)
        a_use = orient(a_raw, m) if orient_inputs else a_raw
        b_use = orient(b_raw, m) if orient_inputs else b_raw
        a_ok, b_ok = a_use[ok], b_use[ok]
        ma, mb = a_ok.mean(axis=0), b_ok.mean(axis=0)
        d_seed = ma - mb
        a_raw_ok, b_raw_ok = a_raw[ok], b_raw[ok]
        a_col = np.full(len(cases.case_ids), np.nan, dtype=float)
        b_col = np.full(len(cases.case_ids), np.nan, dtype=float)
        a_col[ok] = a_ok.mean(axis=1)
        b_col[ok] = b_ok.mean(axis=1)
        a_avg[m] = a_col
        b_avg[m] = b_col
        per_metric[m] = {
            "assessed": True,
            "n_complete": n_ok,
            "n_total": len(cases.case_ids),
            "mean_a_raw": float(a_raw_ok.mean()),
            "mean_b_raw": float(b_raw_ok.mean()),
            "mean_diff": float(d_seed.mean()),
            "seed_means_a_raw": [float(v) for v in a_raw_ok.mean(axis=0)],
            "seed_means_b_raw": [float(v) for v in b_raw_ok.mean(axis=0)],
            "seed_diffs": [float(v) for v in d_seed],
            "seed_sd_a": float(ma.std(ddof=1)),
            "seed_sd_b": float(mb.std(ddof=1)),
            "p_252": exact_252(ma, mb),
            "paired_t": paired_t(d_seed, ci_level),
            "margin": float(margins[m]),
            "strict_margin": float(strict_margins[m]),
        }

    if assessable:
        # Preserve Holm family size = 3 (SAP §8): unassessable metrics stay trusted=False (p := 1)
        assess_set = set(assessable)
        p252_all = [per_metric[m]["p_252"] if m in assess_set else 1.0 for m in PRIMARIES]
        h252 = holm(p252_all, alpha, method="holm", trusted=[m in assess_set for m in PRIMARIES])
        for j, m in enumerate(PRIMARIES):
            if m in assess_set:
                per_metric[m]["p_252_holm"] = float(h252.adjusted[j])
                per_metric[m]["p_252_rejected"] = bool(h252.rejected[j])

        # Case-level paired_contrast (D-130, D-163, D-209) on 5-seed case averages (Holm-3)
        pbatch = min(PERM_BATCH, n_perm)
        while n_perm % pbatch != 0:
            pbatch -= 1
        zeros = np.zeros(len(cases.case_ids), dtype=float)
        res = paired_contrast(
            {m: a_avg[m] if m in assess_set else zeros for m in PRIMARIES},
            {m: b_avg[m] if m in assess_set else zeros for m in PRIMARIES},
            clusters=cases.groups,
            margins={m: float(margins[m]) for m in PRIMARIES},
            alpha=alpha,
            ci_level=ci_level,
            ci_method=ci_method,
            tost_methods=tost_methods,
            n_boot=n_boot,
            n_perm=n_perm,
            perm_batch=pbatch,
            rng_boot=_spawn(rng_boot),
            rng_perm=_spawn(rng_perm),
            trusted={m: (m in assess_set) for m in PRIMARIES},
        )
        for m in assessable:
            row = asdict(res.rows[m])
            lo, hi = row["ci"]
            per_metric[m]["cluster_ci"] = [float(lo), float(hi)]
            per_metric[m]["case_contrast"] = row
            tost_ints = row["tost_interval"]
            reach = max(max(abs(float(v[0])), abs(float(v[1]))) for v in tost_ints.values())
            per_metric[m]["strict_within"] = (
                row["tost_verdict"] == "equivalent"
                and not row["degenerate"]
                and reach < float(strict_margins[m])
            )
            per_metric[m]["delta_star"] = None if row["degenerate"] else reach

    return {"metrics": per_metric}


def stratum_breakdown(
    a_mats: Mapping[str, np.ndarray],
    b_mats: Mapping[str, np.ndarray],
    cases: CaseTable,
    *,
    ci_level: float,
    n_boot: int,
    rng_boot: np.random.Generator,
    orient_inputs: bool = True,
) -> dict[str, Any]:
    """Exploratory normal vs abnormal stratum differences with D-037 cluster 95% CIs."""
    out: dict[str, Any] = {}
    for name, mask in (("normal", cases.is_normal), ("abnormal", ~cases.is_normal)):
        sub_g = cases.groups[mask]
        a_sub: dict[str, np.ndarray] = {}
        b_sub: dict[str, np.ndarray] = {}
        ok_metrics: list[str] = []
        raw_means: dict[str, tuple[float, float]] = {}
        for m in PRIMARIES:
            ar, br = a_mats[m][mask], b_mats[m][mask]
            ok = _complete_mask(ar, br)
            if int(ok.sum()) < 2:
                continue
            ok_metrics.append(m)
            au = orient(ar, m) if orient_inputs else ar
            bu = orient(br, m) if orient_inputs else br
            ac = np.full(ar.shape[0], np.nan, dtype=float)
            bc = np.full(br.shape[0], np.nan, dtype=float)
            ac[ok] = au[ok].mean(axis=1)
            bc[ok] = bu[ok].mean(axis=1)
            a_sub[m] = ac
            b_sub[m] = bc
            raw_means[m] = (float(ar[ok].mean()), float(br[ok].mean()))
        if not ok_metrics:
            out[name] = {"n_cases": int(mask.sum()), "metrics": {}}
            continue
        ints = paired_intervals(
            a_sub,
            b_sub,
            clusters=sub_g,
            n_resamples=n_boot,
            level=ci_level,
            rng=_spawn(rng_boot),
        )
        out[name] = {
            "n_cases": int(mask.sum()),
            "n_groups": len(np.unique(sub_g)),
            "metrics": {
                m: {
                    "n_complete": ints[m].n_complete,
                    "mean_a_raw": raw_means[m][0],
                    "mean_b_raw": raw_means[m][1],
                    "mean_diff": ints[m].mean_delta,
                    "ci": [ints[m].low, ints[m].high],
                }
                for m in ok_metrics
            },
        }
    return out


def _delta_mats(
    pos_mats: Mapping[str, np.ndarray], neg_mats: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Per-case per-seed oriented delta = orient(pos) - orient(neg) (positive = pos better)."""
    return {m: orient(pos_mats[m], m) - orient(neg_mats[m], m) for m in PRIMARIES}


# ----- 3. Full A26 analysis orchestration -----


def run_aft_analysis(
    aft_rec: Mapping[str, Any],
    main_rec: Mapping[str, Any],
    *,
    runs_dir: Path,
    cases: CaseTable,
    cfg: Any,
    n_boot: int | None = None,
    n_perm: int | None = None,
) -> dict[str, Any]:
    """Compute all A26 readouts across both forms (stripped, raw) and available views."""
    main_seeds = [int(s) for s in cfg.get("seeds.main")]
    margins = cfg.get("analysis.margins.primary")
    strict_margins = cfg.get("analysis.margins.strict_tier")
    alpha = float(cfg.get("analysis.alpha"))
    ci_level = float(cfg.get("stats.ci_level"))
    ci_method = str(cfg.get("stats.ci_method"))
    tost_methods = list(cfg.get("stats.tost_methods"))
    nb = int(n_boot if n_boot is not None else cfg.get("stats.bootstrap_resamples"))
    np_ = int(n_perm if n_perm is not None else cfg.get("stats.permutation_resamples"))
    if nb < MIN_RESAMPLES:
        raise StatsError(f"n_boot must be >= {MIN_RESAMPLES}, got {nb}")
    if np_ < 1:
        raise StatsError(f"n_perm must be >= 1, got {np_}")

    rng_boot = seeds.stream(cfg, "bootstrap", "a26_ablation")
    rng_perm = seeds.stream(cfg, "permutation", "a26_ablation")

    aft_views = list(aft_rec.get("views", ["final"]))
    has_main_e5 = any(
        g.get("view") == "e5" and g.get("result") == "done" for g in main_rec.get("gens", [])
    ) or (
        bool(main_rec.get("models"))
        and all(
            m.get("checkpoint") and m.get("checkpoint") == m.get("final_checkpoint")
            for m in main_rec.get("models", [])
        )
    )

    cmp_kw = {
        "margins": margins,
        "strict_margins": strict_margins,
        "alpha": alpha,
        "ci_level": ci_level,
        "ci_method": ci_method,
        "tost_methods": tost_methods,
        "n_boot": nb,
        "n_perm": np_,
        "rng_boot": rng_boot,
        "rng_perm": rng_perm,
    }

    by_form: dict[str, Any] = {}
    for form in FORMS:
        # Load main-run pick cells
        m_a1_real, m_a1_real_cnt = load_cell_matrix(
            runs_dir,
            main_rec,
            view="pick",
            arm="A1",
            condition="real",
            main_seeds=main_seeds,
            cases=cases,
            form=form,
        )
        m_a1_noimg, m_a1_noimg_cnt = load_cell_matrix(
            runs_dir,
            main_rec,
            view="pick",
            arm="A1",
            condition="no_image",
            main_seeds=main_seeds,
            cases=cases,
            form=form,
        )
        m_bt, m_bt_cnt = load_cell_matrix(
            runs_dir,
            main_rec,
            view="pick",
            arm="Bt",
            condition="no_image",
            main_seeds=main_seeds,
            cases=cases,
            form=form,
        )
        main_delta_i = _delta_mats(m_a1_real, m_a1_noimg)
        main_delta_ii = _delta_mats(m_a1_real, m_bt)

        form_out: dict[str, Any] = {
            "quality_counts": {
                "main_pick_A1_real": m_a1_real_cnt,
                "main_pick_A1_no_image": m_a1_noimg_cnt,
                "main_pick_Bt_no_image": m_bt_cnt,
            },
            "main_pick_type_i": compare_matrices(m_a1_real, m_a1_noimg, cases, **cmp_kw),
            "main_pick_type_ii": compare_matrices(m_a1_real, m_bt, cases, **cmp_kw),
            "views": {},
        }

        aft_cells: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for view in aft_views:
            a_a1_real, cnt_r = load_cell_matrix(
                runs_dir,
                aft_rec,
                view=view,
                arm="A1",
                condition="real",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_aft_fallback_views(aft_rec, "A1", view),
            )
            a_a1_noimg, cnt_n = load_cell_matrix(
                runs_dir,
                aft_rec,
                view=view,
                arm="A1",
                condition="no_image",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_aft_fallback_views(aft_rec, "A1", view),
            )
            a_bt, cnt_b = load_cell_matrix(
                runs_dir,
                aft_rec,
                view=view,
                arm="Bt",
                condition="no_image",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_aft_fallback_views(aft_rec, "Bt", view),
            )
            aft_cells[view] = {"A1_real": a_a1_real, "A1_noimg": a_a1_noimg, "Bt": a_bt}
            form_out["quality_counts"][f"aft_{view}_A1_real"] = cnt_r
            form_out["quality_counts"][f"aft_{view}_A1_no_image"] = cnt_n
            form_out["quality_counts"][f"aft_{view}_Bt_no_image"] = cnt_b

            aft_delta_i = _delta_mats(a_a1_real, a_a1_noimg)
            aft_delta_ii = _delta_mats(a_a1_real, a_bt)

            view_res: dict[str, Any] = {
                "a1_real_vs_main_pick": compare_matrices(a_a1_real, m_a1_real, cases, **cmp_kw),
                "bt_vs_main_pick": compare_matrices(a_bt, m_bt, cases, **cmp_kw),
                "aft_type_i": compare_matrices(a_a1_real, a_a1_noimg, cases, **cmp_kw),
                "aft_type_ii": compare_matrices(a_a1_real, a_bt, cases, **cmp_kw),
                "shift_type_i_vs_main_pick": compare_matrices(
                    aft_delta_i, main_delta_i, cases, orient_inputs=False, **cmp_kw
                ),
                "shift_type_ii_vs_main_pick": compare_matrices(
                    aft_delta_ii, main_delta_ii, cases, orient_inputs=False, **cmp_kw
                ),
                "strata_a1_real_vs_main_pick": stratum_breakdown(
                    a_a1_real, m_a1_real, cases, ci_level=ci_level, n_boot=nb, rng_boot=rng_boot
                ),
                "strata_bt_vs_main_pick": stratum_breakdown(
                    a_bt, m_bt, cases, ci_level=ci_level, n_boot=nb, rng_boot=rng_boot
                ),
                "strata_shift_type_i": stratum_breakdown(
                    aft_delta_i,
                    main_delta_i,
                    cases,
                    ci_level=ci_level,
                    n_boot=nb,
                    rng_boot=rng_boot,
                    orient_inputs=False,
                ),
            }
            form_out["views"][view] = view_res

        # Internal cool-down readout: AFT final - AFT pick (when both views were evaluated)
        if "final" in aft_cells and "pick" in aft_cells:
            f_di = _delta_mats(aft_cells["final"]["A1_real"], aft_cells["final"]["A1_noimg"])
            p_di = _delta_mats(aft_cells["pick"]["A1_real"], aft_cells["pick"]["A1_noimg"])
            form_out["aft_final_vs_aft_pick"] = {
                "a1_real": compare_matrices(
                    aft_cells["final"]["A1_real"], aft_cells["pick"]["A1_real"], cases, **cmp_kw
                ),
                "bt": compare_matrices(
                    aft_cells["final"]["Bt"], aft_cells["pick"]["Bt"], cases, **cmp_kw
                ),
                "shift_type_i": compare_matrices(f_di, p_di, cases, orient_inputs=False, **cmp_kw),
            }

        # Optional comparison vs Main e5 (D-238) when present in main_gen_result.json
        if has_main_e5 and "final" in aft_cells:
            e5_a1_real, _ = load_cell_matrix(
                runs_dir,
                main_rec,
                view="e5",
                arm="A1",
                condition="real",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_main_fallback_views(main_rec, "A1", "e5"),
            )
            e5_a1_noimg, _ = load_cell_matrix(
                runs_dir,
                main_rec,
                view="e5",
                arm="A1",
                condition="no_image",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_main_fallback_views(main_rec, "A1", "e5"),
            )
            e5_bt, _ = load_cell_matrix(
                runs_dir,
                main_rec,
                view="e5",
                arm="Bt",
                condition="no_image",
                main_seeds=main_seeds,
                cases=cases,
                form=form,
                fallback_view_for_seed=_main_fallback_views(main_rec, "Bt", "e5"),
            )
            e5_di = _delta_mats(e5_a1_real, e5_a1_noimg)
            f_di = _delta_mats(aft_cells["final"]["A1_real"], aft_cells["final"]["A1_noimg"])
            form_out["aft_final_vs_main_e5"] = {
                "a1_real": compare_matrices(
                    aft_cells["final"]["A1_real"], e5_a1_real, cases, **cmp_kw
                ),
                "bt": compare_matrices(aft_cells["final"]["Bt"], e5_bt, cases, **cmp_kw),
                "shift_type_i": compare_matrices(f_di, e5_di, cases, orient_inputs=False, **cmp_kw),
            }

        by_form[form] = form_out

    return {
        "phase": PHASE,
        "status_framing": (
            "Exploratory ablation (D-229, D-230, D-232; analysis_plan.md §16), outside headline "
            "Holm families; never swaps into the headline result (D-094)."
        ),
        "n_test_cases": len(cases.case_ids),
        "n_test_groups": len(np.unique(cases.groups)),
        "n_normal": int(cases.is_normal.sum()),
        "n_abnormal": int((~cases.is_normal).sum()),
        "seeds": main_seeds,
        "views": aft_views,
        "f6_tag": aft_rec.get("f6_tag") or main_rec.get("f6_tag"),
        "aft_models": aft_rec.get("models", []),
        "main_models": main_rec.get("models", []),
        "settings": {"alpha": alpha, "ci_level": ci_level, "n_boot": nb, "n_perm": np_},
        "forms": by_form,
    }


# ----- 4. Markdown report formatting -----


def _fmt_row(label: str, r: Mapping[str, Any]) -> str:
    if not r.get("assessed"):
        return f"| {label} | — | — | — | — | — | — | — | not assessed ({r.get('note', '')}) |"
    ci = r["cluster_ci"]
    pt = r["paired_t"]
    cc = r["case_contrast"]
    return (
        f"| {label} | {r['n_complete']} | {r['mean_a_raw']:.4f} | {r['mean_b_raw']:.4f} | "
        f"{r['mean_diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
        f"[{pt['low']:+.4f}, {pt['high']:+.4f}] | "
        f"{r['p_252']:.4f} ({r['p_252_holm']:.4f}) | "
        f"{cc['p_perm']:.4f} ({cc['p_holm_adjusted']:.4f}) | {cc['tost_verdict']} |"
    )


def _contrast_table(
    title: str,
    block: Mapping[str, Any],
    *,
    col_labels: tuple[str, str] = ("A mean (raw)", "B mean (raw)"),
) -> list[str]:
    a_lbl, b_lbl = col_labels
    lines = [
        f"### {title}",
        f"| metric | n | {a_lbl} | {b_lbl} | diff (A-B, + = A better) [95% cluster CI] | "
        "5-seed paired-t 95% CI | p_252 (Holm-3) | p_perm (Holm-3) | case TOST (un-gated) |",
        "|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for m in PRIMARIES:
        lines.append(_fmt_row(m, block["metrics"][m]))
    lines.append("")
    return lines


def _quality_table(quality_counts: Mapping[str, Mapping[Any, Mapping[str, int]]]) -> list[str]:
    lines = [
        "### Quality & Missingness Summary (D-080 / D-240)",
        "| cell | total rows (5 seeds) | empty | hit_cap | too_short | green_missing |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cell, by_seed in quality_counts.items():
        rows = sum(v["rows"] for v in by_seed.values())
        empty = sum(v["empty"] for v in by_seed.values())
        cap = sum(v["hit_cap"] for v in by_seed.values())
        short = sum(v["too_short"] for v in by_seed.values())
        gmiss = sum(v["green_missing"] for v in by_seed.values())
        lines.append(f"| {cell} | {rows} | {empty} | {cap} | {short} | {gmiss} |")
    lines.append("")
    return lines


def format_report(res: Mapping[str, Any]) -> str:
    lines = [
        "# Ablation A26: Adaptive Fine-Tuning (Stollenwerk 2022) — Paired Statistical Analysis",
        "",
        f"- **Framing:** {res['status_framing']}",
        f"- **Test set:** {res['n_test_cases']} cases ({res['n_test_groups']} D-037 groups; "
        f"{res['n_normal']} normal, {res['n_abnormal']} abnormal); seeds `{res['seeds']}`",
        f"- **F6 tag:** `{res.get('f6_tag', '?')}` · **Views:** `{', '.join(res['views'])}`",
        "- **Orientation:** positive diffs always mean **better** (`green_sig_count` negated in "
        "diffs/deltas; raw arm means show actual error counts; shift tables show oriented Δ).",
        "",
        "## 1. A26 Training Dynamics & F5 Trigger Replay (report-only)",
        "| arm | seed | lr | stop | trigger ep | resumes | final ep | pick ep (F5) | "
        "F5 pick loss | F5 final loss | F5 replay |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in res.get("aft_models", []):
        trig = ",".join(str(e) for e in m.get("trigger_epochs", [])) or "none"
        rep = m.get("f5_replay", {})
        rep_txt = "match" if rep.get("in_run_matches_f5") else f"DIFF ({rep.get('f5_stop_reason')})"
        lines.append(
            f"| {m['arm']} | {m['seed']} | {m['lr']:g} | {m['stop_reason']} | {trig} | "
            f"{m['n_resumptions']} | {m['final_epoch']:g} | {m['pick_epoch']:g} | "
            f"{m['pick_f5_loss']:.4f} | {m['final_f5_loss']:.4f} | {rep_txt} |"
        )
    lines.append("")

    for form in FORMS:
        fblk = res["forms"][form]
        heading = (
            "Primary Form (`stripped`, D-091)"
            if form == "stripped"
            else ("XXXX Sensitivity Form (`raw`, D-172 R5)")
        )
        lines += [f"## {heading}", ""]
        lines += _quality_table(fblk["quality_counts"])
        lines += _contrast_table(
            "Main pick reference: Type (i) Image Effect (A1 real - A1 no_image)",
            fblk["main_pick_type_i"],
        )
        lines += _contrast_table(
            "Main pick reference: Type (ii) Between-Arm Effect (A1 real - Bt)",
            fblk["main_pick_type_ii"],
        )
        for view in res["views"]:
            vblk = fblk["views"][view]
            vlabel = (
                "PRIMARY — AFT `final`" if view == "final" else "SECONDARY — AFT `pick` (F5 best)"
            )
            lines += [f"### View: {vlabel} vs Main `pick`", ""]
            lines += _contrast_table(
                f"A1 (real): AFT {view} - Main pick", vblk["a1_real_vs_main_pick"]
            )
            lines += _contrast_table(
                f"Bt (no_image): AFT {view} - Main pick", vblk["bt_vs_main_pick"]
            )
            lines += _contrast_table(
                f"AFT {view} Type (i) Image Effect (A1 real - A1 no_image)",
                vblk["aft_type_i"],
            )
            lines += _contrast_table(
                f"AFT {view} Type (ii) Between-Arm Effect (A1 real - Bt)",
                vblk["aft_type_ii"],
            )
            lines += _contrast_table(
                f"Type (i) Image Effect Shift (Δ_i,AFT[{view}] - Δ_i,Main[pick])",
                vblk["shift_type_i_vs_main_pick"],
                col_labels=("Δ_i,AFT", "Δ_i,Main"),
            )
            lines += _contrast_table(
                f"Type (ii) Between-Arm Shift (Δ_ii,AFT[{view}] - Δ_ii,Main[pick])",
                vblk["shift_type_ii_vs_main_pick"],
                col_labels=("Δ_ii,AFT", "Δ_ii,Main"),
            )
            lines += [
                f"#### Exploratory Normal / Abnormal Strata (AFT {view} - Main pick, A1 & Bt)",
                "| arm | stratum | n | metric | AFT raw | Main raw | diff [95% cluster CI] |",
                "|---|---|---:|---|---:|---:|---|",
            ]
            strata_keys = (
                ("A1 real", "strata_a1_real_vs_main_pick"),
                ("Bt", "strata_bt_vs_main_pick"),
            )
            for arm_label, key in strata_keys:
                for st in ("normal", "abnormal"):
                    sb = vblk[key][st]
                    for m, mv in sb["metrics"].items():
                        ci = mv["ci"]
                        lines.append(
                            f"| {arm_label} | {st} | {mv['n_complete']} | {m} | "
                            f"{mv['mean_a_raw']:.4f} | {mv['mean_b_raw']:.4f} | "
                            f"{mv['mean_diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |"
                        )
            lines.append("")

        if "aft_final_vs_aft_pick" in fblk:
            cd = fblk["aft_final_vs_aft_pick"]
            lines += ["### Internal Cool-Down Readout: AFT `final` - AFT `pick`", ""]
            lines += _contrast_table("A1 (real): AFT final - AFT pick", cd["a1_real"])
            lines += _contrast_table("Bt (no_image): AFT final - AFT pick", cd["bt"])
            lines += _contrast_table(
                "Type (i) Δ_i: AFT final - AFT pick",
                cd["shift_type_i"],
                col_labels=("Δ_i,final", "Δ_i,pick"),
            )

        if "aft_final_vs_main_e5" in fblk:
            me5 = fblk["aft_final_vs_main_e5"]
            lines += ["### Supplementary Comparison: AFT `final` - Main `e5` (D-238)", ""]
            lines += _contrast_table("A1 (real): AFT final - Main e5", me5["a1_real"])
            lines += _contrast_table("Bt (no_image): AFT final - Main e5", me5["bt"])
            lines += _contrast_table(
                "Type (i) Δ_i: AFT final - Main e5",
                me5["shift_type_i"],
                col_labels=("Δ_i,AFT", "Δ_i,Main_e5"),
            )

    lines += [
        "## Caveats & Interpretation Rules",
        "- Exploratory ablation outside headline Holm families (`analysis_plan.md` §16); never "
        "swaps into the main headline result (D-094).",
        "- `case TOST (un-gated)` is **case-level** ('these 5 models', D-130) and **un-gated**: "
        "unlike the confirmatory main-run pipeline, `aft_analysis` runs no D-147 positive-control "
        "gate, no D-130 method-of-moments procedure leg, no D-279 GREEN worst-case agreement "
        "check, and no D-242 RadGraph zero-entity conditional check.",
        "- A1 uses its cosine-tuned LoRA LR unless A23 ran; constant-schedule optimal LR can "
        "differ (O'Neill et al. 2026).",
        "- AFT changes schedule (constant + 7-epoch linear cool-down), training length (~10 vs 5 "
        "epochs), and checkpoint rule (final weights vs F5 best) together; compare "
        "`AFT final - AFT pick` and `AFT final - Main e5` to separate cool-down/length from "
        "constant LR.",
    ]
    return "\n".join(lines) + "\n"


# ----- 5. CLI & job folder writer -----


def _resolve_json(root: Path, arg: str, filename: str) -> tuple[Path, dict[str, Any]]:
    p = Path(arg)
    by_id = not p.is_file()
    if by_id:
        p = root / "analysis" / arg / filename
        if not p.is_file():
            raise AFTAnalysisError(f"cannot find {p} (or file {arg})")
    folder = p.parent
    status_file = folder / runs.STATUS_FILE
    if by_id and not status_file.is_file():
        raise AFTAnalysisError(f"{folder.name}: missing STATUS file (need 'done')")
    if status_file.is_file() and runs.read_status(folder) != runs.DONE:
        raise AFTAnalysisError(
            f"{folder.name}: STATUS is {runs.read_status(folder)!r}, need 'done'"
        )
    return p, json.loads(p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.aft_analysis", description=__doc__.splitlines()[0]
    )
    p.add_argument("--aft-eval", required=True, help="ablA26-eval analysis ID or result JSON path")
    p.add_argument("--main-t", required=True, help="main-mgent analysis ID or result JSON path")
    p.add_argument("--root", type=Path, default=None, help="server or results root")
    p.add_argument("--split-csv", type=Path, default=None, help="override split-v1/split.csv path")
    p.add_argument("--n-boot", type=int, default=None, help="override bootstrap resamples")
    p.add_argument("--n-perm", type=int, default=None, help="override sign-flip resamples")
    p.add_argument("--no-push", action="store_true")
    a = p.parse_args(argv)

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)

    from vlsft import model as M
    from vlsft.train import load_cfg

    cfg = load_cfg("A1", "ablation", False)
    root = a.root or Path(cfg.get("paths.server_root"))
    aft_path, aft_rec = _resolve_json(root, a.aft_eval, "aft_eval_result.json")
    main_path, main_rec = _resolve_json(root, a.main_t, "main_gen_result.json")
    if aft_rec.get("phase") != PHASE:
        raise AFTAnalysisError(
            f"--aft-eval {a.aft_eval}: phase is {aft_rec.get('phase')!r}, need {PHASE!r}"
        )
    if main_rec.get("stage") != "T":
        raise AFTAnalysisError(f"--main-t {a.main_t}: stage is {main_rec.get('stage')!r}, need 'T'")
    if aft_rec.get("f6_tag") and main_rec.get("f6_tag") and aft_rec["f6_tag"] != main_rec["f6_tag"]:
        raise AFTAnalysisError(
            f"F6 tag mismatch: aft_eval={aft_rec['f6_tag']!r} != main_t={main_rec['f6_tag']!r}"
        )
    split_csv = a.split_csv or (M.frozen_split(cfg, root) / "split.csv")
    cases = load_test_cases(split_csv)

    aid = runs.build_analysis_id(phase=PHASE, what="analysis")
    folder = runs.create_job_folder(root / "analysis", aid)
    handler: logging.Handler | None = None
    code = 1
    err_msg: str | None = None
    try:
        handler = manifest.setup_job_logging(folder)
        manifest.write_manifest(
            folder,
            cfg,
            run_id=aid,
            repo=REPO,
            run_seed=None,
            inputs_sha256={"split.csv": frozen.sha256_file(split_csv)},
            determinism="seeded bootstrap/permutation (D-158)",
        )
        with heartbeat("A26 paired statistical analysis", say_=say):
            res = run_aft_analysis(
                aft_rec,
                main_rec,
                runs_dir=root / "runs",
                cases=cases,
                cfg=cfg,
                n_boot=a.n_boot,
                n_perm=a.n_perm,
            )
        res["aft_eval_source"] = aft_path.parent.name
        res["main_t_source"] = main_path.parent.name
        md = format_report(res)
        (folder / "aft_analysis_result.json").write_text(
            json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (folder / "aft_analysis_report.md").write_text(md, encoding="utf-8")
        (folder / "aft_analysis_summary.txt").write_text(md, encoding="utf-8")
        src = list(
            dict.fromkeys(
                [
                    aft_path.parent.name,
                    main_path.parent.name,
                    *[s["score_run"] for s in aft_rec.get("scores", []) if s.get("score_run")],
                    *[s["score_run"] for s in main_rec.get("scores", []) if s.get("score_run")],
                ]
            )
        )
        runs.write_sources(folder, src)
        code = 0
    except BaseException as e:
        err_msg = f"failed: {type(e).__name__}: {e}".splitlines()[0][:300]
        raise
    finally:
        old = P2._ignore_stop_signals()
        try:
            runs.set_status(folder, runs.DONE if code == 0 else (err_msg or "failed: unknown"))
            manifest.finalize_manifest(folder, cfg)
        finally:
            if handler is not None:
                logging.getLogger().removeHandler(handler)
                handler.close()
            P2._restore_signals(old)

    if not a.no_push:
        push_aft_all(root, unpushed(root, [aid]), prefix="aft-analysis-push", say_=say)
    say(f"aft_analysis done: analysis/{aid}")
    return code


if __name__ == "__main__":
    sys.exit(main())
