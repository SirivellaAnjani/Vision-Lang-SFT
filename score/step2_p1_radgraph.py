"""Step 2 Phase B (GPU, envs/score): Official D-255 §7.8 RadGraph-XL (+ RadEval ROUGE-L) P1 DSP.

Runs strictly offline inside ``envs/score`` on a single GPU (~15-25 s on H100).
Uses the exact ``seeds.ir_analysis/placebo`` K=5 abnormal-reference draw order of
``vlsft.analysis.main._d255_readouts`` and RadGraph-XL (``F1RadGraph``, ``reward_level="all"``,
``model_type="radgraph-xl"``) + RadEval ROUGE-L on the primary ``stripped`` form.

Outputs ``p1_radgraph_scores.json`` (strictly case IDs and numeric scores; zero report text).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "score", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vlsft_score import models  # noqa: E402
from vlsft_score.text import scored_text  # noqa: E402

from vlsft import frozen, main_gen, paths, seeds  # noqa: E402
from vlsft.analysis import labels as L  # noqa: E402
from vlsft.analysis import mismatch as MM  # noqa: E402
from vlsft.analysis import table as T  # noqa: E402
from vlsft.config import Config, load_config  # noqa: E402

K_PLACEBOS = 5
METRICS = ("radgraph_partial", "radgraph_simple", "radgraph_complete", "rougeL_f1")


def draw_placebos(
    cases: T.Cases,
    don_opp: Sequence[Any],
    refs: Mapping[str, str],
    rng_placebo: Any,
    *,
    k: int = K_PLACEBOS,
) -> dict[str, list[str]]:
    """Exact D-255 §7.8 K=5 abnormal placebo draw per normal recipient (matches main.py)."""
    norm_mask = cases.label_normal
    n_cases = cases.n
    abn_indices = [i for i in range(n_cases) if not norm_mask[i]]
    grp_by_cid = {cases.ids[i]: int(cases.group_id[i]) for i in range(n_cases)}
    chosen_map: dict[str, list[str]] = {}
    for i in range(n_cases):
        if not norm_mask[i]:
            continue
        cid = cases.ids[i]
        d_cid = str(don_opp[i])
        d_ref = refs.get(d_cid, "")
        d_ref_norm = L.normalize_ws(d_ref)
        rec_grp = grp_by_cid[cid]
        don_grp = grp_by_cid.get(d_cid, -1)
        pool = [
            cases.ids[m]
            for m in abn_indices
            if cases.ids[m] != d_cid
            and cases.ids[m] != cid
            and grp_by_cid[cases.ids[m]] not in (rec_grp, don_grp)
            and L.normalize_ws(refs.get(cases.ids[m], "")) != d_ref_norm
        ]
        chosen_map[cid] = [
            pool[idx] for idx in rng_placebo.choice(len(pool), size=k, replace=False)
        ]
    return chosen_map


def compute_p1_scores(
    table_pick: T.Table,
    refs: Mapping[str, str],
    rng_placebo: Any,
    *,
    score_pairs_fn: Callable[[Sequence[str], Sequence[str]], Mapping[str, Sequence[float]]],
    form: str = "stripped",
) -> dict[str, Any]:
    """Compute per-(case, seed) DP, placebo diffs, and DSP via ``score_pairs_fn(refs, hyps)``."""
    cases = table_pick.cases
    norm_mask = cases.label_normal
    n_cases = cases.n
    seed_list = list(table_pick.seeds)
    n_seeds = len(seed_list)

    out_real = table_pick.outputs(T.IMAGE)
    out_opp = table_pick.outputs(T.DONOR_OPP)
    don_opp = MM.donor_clusters(table_pick, T.DONOR_OPP)
    chosen_map = draw_placebos(cases, don_opp, refs, rng_placebo, k=K_PLACEBOS)

    # Collect unique (scored_ref, scored_hyp) pairs across all changed normal & abnormal pairs
    pair_to_idx: dict[tuple[str, str], int] = {}
    unique_refs: list[str] = []
    unique_hyps: list[str] = []

    def _reg(ref_raw: str, hyp_raw: str) -> int:
        key = (scored_text(ref_raw, form), scored_text(hyp_raw, form))
        idx = pair_to_idx.get(key)
        if idx is None:
            idx = len(unique_refs)
            pair_to_idx[key] = idx
            unique_refs.append(key[0])
            unique_hyps.append(key[1])
        return idx

    normal_changed_pairs = 0
    normal_changed_cases = 0
    abnormal_changed_pairs = 0
    abnormal_changed_cases = 0

    norm_plan: list[
        tuple[int, str, str, list[str], list[tuple[int, int, int, list[tuple[int, int]]]]]
    ] = []
    abn_plan: list[tuple[int, str, str, list[tuple[int, int, int]]]] = []

    for i in range(n_cases):
        cid = cases.ids[i]
        d_cid = str(don_opp[i])
        d_ref = refs.get(d_cid, "")
        if norm_mask[i]:
            p_ids = chosen_map[cid]
            seed_jobs = []
            for j in range(n_seeds):
                o_r, o_o = str(out_real[i, j]), str(out_opp[i, j])
                if L.normalize_ws(o_r) == L.normalize_ws(o_o):
                    continue
                normal_changed_pairs += 1
                d_opp_idx = _reg(d_ref, o_o)
                d_real_idx = _reg(d_ref, o_r)
                p_idxs = [
                    (_reg(refs.get(pid, ""), o_o), _reg(refs.get(pid, ""), o_r)) for pid in p_ids
                ]
                seed_jobs.append((j, d_opp_idx, d_real_idx, p_idxs))
            if seed_jobs:
                normal_changed_cases += 1
            norm_plan.append((i, cid, d_cid, p_ids, seed_jobs))
        else:
            seed_jobs_a = []
            for j in range(n_seeds):
                o_r, o_o = str(out_real[i, j]), str(out_opp[i, j])
                if L.normalize_ws(o_r) == L.normalize_ws(o_o):
                    continue
                abnormal_changed_pairs += 1
                seed_jobs_a.append((j, _reg(d_ref, o_o), _reg(d_ref, o_r)))
            if seed_jobs_a:
                abnormal_changed_cases += 1
            abn_plan.append((i, cid, d_cid, seed_jobs_a))

    t0 = time.perf_counter()
    scored = score_pairs_fn(unique_refs, unique_hyps) if unique_refs else {m: [] for m in METRICS}
    dt = time.perf_counter() - t0
    for m in METRICS:
        if m not in scored or len(scored[m]) != len(unique_refs):
            raise RuntimeError(f"scorer did not return {len(unique_refs)} values for {m}")

    normal_rows: dict[str, Any] = {}
    for _i, cid, d_cid, p_ids, seed_jobs in norm_plan:
        per_metric: dict[str, Any] = {}
        changed_seeds = [seed_list[j] for j, *_ in seed_jobs]
        for m in METRICS:
            vals = scored[m]
            dp_s = [0.0] * n_seeds
            plac_s = [[0.0] * K_PLACEBOS for _ in range(n_seeds)]
            dsp_s = [0.0] * n_seeds
            for j, d_o, d_r, p_idxs in seed_jobs:
                dp = float(vals[d_o]) - float(vals[d_r])
                pdiffs = [float(vals[po]) - float(vals[pr]) for po, pr in p_idxs]
                dp_s[j] = dp
                plac_s[j] = pdiffs
                dsp_s[j] = dp - (sum(pdiffs) / len(pdiffs))
            per_metric[m] = {
                "dp_by_seed": dp_s,
                "placebo_diffs_by_seed": plac_s,
                "dsp_by_seed": dsp_s,
            }
        normal_rows[cid] = {
            "donor_case_id": d_cid,
            "placebo_case_ids": p_ids,
            "changed_seeds": changed_seeds,
            "metrics": per_metric,
        }

    abnormal_rows: dict[str, Any] = {}
    for _i, cid, d_cid, seed_jobs_a in abn_plan:
        per_metric_a: dict[str, Any] = {}
        changed_seeds = [seed_list[j] for j, *_ in seed_jobs_a]
        for m in METRICS:
            vals = scored[m]
            dp_s = [0.0] * n_seeds
            for j, d_o, d_r in seed_jobs_a:
                dp_s[j] = float(vals[d_o]) - float(vals[d_r])
            per_metric_a[m] = {"dp_by_seed": dp_s}
        abnormal_rows[cid] = {
            "donor_case_id": d_cid,
            "changed_seeds": changed_seeds,
            "metrics": per_metric_a,
        }

    return {
        "form": form,
        "k_placebos": K_PLACEBOS,
        "seeds": seed_list,
        "n_normal": len(normal_rows),
        "n_abnormal": len(abnormal_rows),
        "changed_normal_seed_pairs": normal_changed_pairs,
        "changed_normal_cases": normal_changed_cases,
        "changed_abnormal_seed_pairs": abnormal_changed_pairs,
        "changed_abnormal_cases": abnormal_changed_cases,
        "unique_pairs_scored": len(unique_refs),
        "scoring_seconds": round(dt, 3),
        "metrics": list(METRICS),
        "normal_cases": normal_rows,
        "abnormal_cases": abnormal_rows,
    }


def _radeval_score_fn(
    cfg: Config, root: Path
) -> Callable[[Sequence[str], Sequence[str]], dict[str, list[float]]]:
    from vlsft_score import radeval_run, radgraph_run

    canonical = root / cfg.get("scoring.models.scorers_dir")
    local_root = frozen.local_models_root()
    scorers_dir = (
        canonical if local_root is None else frozen.local_model_copy(canonical, local_root)
    )
    scorers_sha = canonical.parent / f"{canonical.name}.sha256"
    models.verify_before([(scorers_dir, scorers_sha)])
    os.environ.update(models.offline_env(scorers_dir))

    before = models.snapshot(scorers_dir)
    rg_scorer = radgraph_run.load(scorers_dir / "radgraph")
    rouge_eval = radeval_run.load_rouge()

    def _fn(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {m: [] for m in METRICS}
        chunk = 512
        for start in range(0, len(refs), chunk):
            r_sub = refs[start : start + chunk]
            h_sub = hyps[start : start + chunk]
            rg_rows = radgraph_run.score(r_sub, h_sub, scorer=rg_scorer)
            rl_vals = radeval_run.rouge_l(rouge_eval, r_sub, h_sub)
            out["radgraph_partial"].extend(float(r["radgraph_partial"]) for r in rg_rows)
            out["radgraph_simple"].extend(float(r["radgraph_simple"]) for r in rg_rows)
            out["radgraph_complete"].extend(float(r["radgraph_complete"]) for r in rg_rows)
            out["rougeL_f1"].extend(float(v) for v in rl_vals)
        models.check_unchanged(scorers_dir, before)
        return out

    return _fn


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="score/step2_p1_radgraph.py", description=__doc__.splitlines()[0]
    )
    p.add_argument("--root", type=Path, required=True, help="server root")
    p.add_argument("--t-from", default="main-mgent-20261211-115922")
    p.add_argument("--out", type=Path, required=True, help="output JSON path (no report text)")
    a = p.parse_args(argv)

    cfg = load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )
    root = paths.resolve_server_root(cfg, a.root)
    t_rec = json.loads(
        (root / "analysis" / a.t_from / "main_gen_result.json").read_text(encoding="utf-8")
    )
    sp = cfg.get("frozen.split")
    split_folder = frozen.load_frozen(
        root / "data" / "processed", str(sp["name"]), int(sp["version"]), str(sp["sha256"])
    )
    refs = T.read_references(split_folder)
    seed_list = [int(s) for s in cfg.get("seeds.main")]
    pick_sids = main_gen.select_score_runs(
        t_rec, view="pick", exclude_d055=True, require_complete=True
    )
    tab_pick = T.load(root / "runs", split_folder, pick_sids, seed_list, primary_form="stripped")
    rng_placebo = seeds.stream(cfg, "ir_analysis", "placebo")

    score_fn = _radeval_score_fn(cfg, root)
    res = compute_p1_scores(tab_pick, refs, rng_placebo, score_pairs_fn=score_fn, form="stripped")
    res["t_from"] = a.t_from
    res["split_sha256"] = str(sp["sha256"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"step2_p1_radgraph done: {a.out} | "
        f"changed_normal_pairs={res['changed_normal_seed_pairs']} "
        f"(cases={res['changed_normal_cases']}) | unique_pairs={res['unique_pairs_scored']} "
        f"in {res['scoring_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
