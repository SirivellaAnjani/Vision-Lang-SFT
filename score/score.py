"""M5 scoring entry point (DLProject planning/specs/M5.md v1.0 §3.7; D-172).

Run in ``envs/score`` on the server, from the repo checkout:
``UV_PROJECT_ENVIRONMENT=/opt/dlproject/envs/score uv run --project score python score/score.py
--stage pilot --pilot gen --runs <generation run IDs> [--cache-from <score run IDs>]``.

Modes:
- ``gen``: score generation runs' ``generations.jsonl`` against the frozen reference table;
- ``pairs``: score a hand-made pairs file (spec §3.10);
- ``refcheck``: reference-only checks (spec §3.8);
- ``batchcheck``: one judge pass of C1's measurement (spec §3.9), never touching the pair cache;
- ``batchcheck-report``: compare earlier ``batchcheck`` passes.

Our code is not installed in ``envs/score``: this script puts ``<repo>/src`` and ``<repo>/score``
on ``sys.path`` (spec §2.2), then pins the card before anything imports torch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "score", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vlsft_score import cache as cache_mod  # noqa: E402
from vlsft_score import job, load, models, modes, pipeline, radeval_run, table  # noqa: E402
from vlsft_score.green_parse import PARSE_RULE  # noqa: E402
from vlsft_score.text import (  # noqa: E402
    TEXT_RULES_VERSION,
    normalize_ws,
    scored_text,
    too_short_threshold,
)

from vlsft import frozen, paths, seeds  # noqa: E402
from vlsft.config import Config, load_config  # noqa: E402
from vlsft.manifest import finalize_manifest  # noqa: E402

GEN_FILE = "generations.jsonl"
JUDGE_FILE = "judge_texts.jsonl"
PASSES = {"B1a": 1, "B1b": 1, "B1c": 1, "B8-in": 8, "B8-sh": 8}
# Bump when our wrapper code changes a cached value (cache fingerprint; S4 F-9).
# v2 (D-283): strict_template_v2 changes judge_with_rerun cached list lengths (1 vs 2 texts)
# and radeval_run.optional("ratescore") returns NaN on empty strings instead of raising IndexError.
# v3 (D-285): radeval_run.optional("ratescore") also returns NaN on punctuation-only / non-alnum
# strings (Main V s4000 case_id=2322 "XXXX ." -> ".") so I-C2 stays isolated from v2 caches.
SCORING_CODE_VERSION = 3


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="score.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--base", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument(
        "--arm",
        type=Path,
        default=REPO / "configs" / "arms" / "Bt.yaml",
        help="any arm file: scoring keys are shared, the file only satisfies load_config",
    )
    p.add_argument("--stage", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--phase", help="run-ID phase (default: the stage)")
    p.add_argument("--root", type=Path, help="server root (default: paths.server_root)")
    p.add_argument("--device", help="override scoring.device, e.g. cuda:1 for pass B1c")
    p.add_argument("--out-file", type=Path, help="write the job folder path here")
    sub = p.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--runs", nargs="+", required=True, help="generation run IDs")
    g.add_argument("--cache-from", nargs="*", default=[], help="earlier score run IDs")
    g.add_argument(
        "--variant",
        default="all",
        help="run-ID variant tag (default: all; set per-track for parallel jobs)",
    )
    q = sub.add_parser("pairs")
    q.add_argument("--pairs", type=Path, required=True)
    q.add_argument("--what", required=True, help="variant suffix, e.g. swap, c1probe, d147")
    q.add_argument("--cache-from", nargs="*", default=[])
    sub.add_parser("refcheck")
    b = sub.add_parser("batchcheck")
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--pass", dest="pass_name", choices=sorted(PASSES), required=True)
    r = sub.add_parser("batchcheck-report")
    r.add_argument("--passes", nargs="+", required=True, help="batchcheck score run IDs")
    return p.parse_args(argv)


def _sha_file(folder: Path) -> Path:
    return folder.parent / f"{folder.name}.sha256"


def _scorers(cfg: Config, root: Path) -> tuple[Path, Path]:
    """(the scorer folder to read, its canonical ``.sha256`` on ``/data``).

    Read from a local-disk copy (``frozen.local_model_copy``): RadGraph-XL's loader takes a file
    lock in its folder, and locks hang on NFS ``/data`` (D-173; P2 hung on it, 2026-11-30). The
    copy is verified against the canonical hash file by ``models.verify_before``.
    """
    canonical = root / cfg.get("scoring.models.scorers_dir")
    local_root = frozen.local_models_root()
    folder = canonical if local_root is None else frozen.local_model_copy(canonical, local_root)
    return folder, _sha_file(canonical)


def _references(cfg: Config, root: Path) -> tuple[dict[str, dict[str, Any]], Path]:
    folder = frozen.load_frozen(
        root / "data" / "processed",
        cfg.get("scoring.references.name"),
        int(cfg.get("scoring.references.version")),
        cfg.get("scoring.references.sha256"),
    )
    return load.read_references(folder), folder / load.REFERENCES_FILE


def _settings(cfg: Config, threshold: float) -> pipeline.Settings:
    forms = cfg.get("scoring.forms")
    return pipeline.Settings(
        forms=tuple(forms["forms"]),
        key_rule=cfg.get("scoring.cache.key"),
        none_patterns=cfg.get("scoring.green.none_pattern"),
        batch_size=int(cfg.get("scoring.green.batch_size")),
        near_cap_margin=int(cfg.get("scoring.green.near_cap_margin")),
        too_short_threshold=threshold,
        optional_metrics=tuple(cfg.get("scoring.metrics.nice_to_have")),
    )


def _require_done(folder: Path) -> None:
    """Only a finished input is read (S4 F-2): a failed or running job's files are partial."""
    status = (folder / "STATUS").read_text(encoding="utf-8").strip()
    if status != "done":
        raise job.JobError(f"{folder.name} has STATUS {status!r}; only a done run is read")


# Decided values the code implements without branching. Reading them records them in the
# manifest's keys_read; a changed value stops the job instead of being ignored (S4 F-3, F-5).
IMPLEMENTED = {
    "scoring.text.normalize_refs": True,
    "scoring.radgraph.entity_f1": "alias_simple",
    "scoring.radgraph.relation_tuple": "radcliq",
    "scoring.radgraph.relation_conditional_view": True,
    "scoring.judge.rerun_on_parse_failure": 1,
    "scoring.judge.rerun_scope": "failed_sections",
    "scoring.green.num_gpus": 1,
    "scoring.green.parse_rule": PARSE_RULE,
    "scoring.offline": True,
    "scoring.too_short.as_missing": False,  # true after P2 needs a rule not built yet
    "scoring.parallel_cards": frozenset({False, True}),  # True gated on §3.9 B1c check == 1.0
}


def _check_implemented(cfg: Config) -> None:
    for key, built in IMPLEMENTED.items():
        val = cfg.get(key)
        allowed = built if isinstance(built, frozenset) else frozenset({built})
        if not any(type(val) is type(opt) and val == opt for opt in allowed):
            expected = sorted(built, key=repr) if isinstance(built, frozenset) else built
            msg = f"{key} = {cfg.peek(key)!r}; the code implements {expected!r}"
            raise NotImplementedError(msg)


def _check_radeval_commit(cfg: Config, installed: dict[str, Any]) -> None:
    """S4 F-9: the installed RadEval must be the pinned commit (None: installed from the kept
    wheel, which has no VCS record; the header says so)."""
    commit = installed.get("commit")
    if commit is not None and commit != cfg.get("scoring.radeval.commit"):
        raise job.JobError(f"installed RadEval {commit} != scoring.radeval.commit")


def _other_caches(runs_dir: Path, own: Path) -> list[Path]:
    """Every other score job's cache, for the end-of-job I-C2 check (S4 F-1)."""
    return sorted(
        p / "pair_cache.jsonl"
        for p in runs_dir.iterdir()
        if p != own and "-score-" in p.name and (p / "pair_cache.jsonl").is_file()
    )


def score_lock_sha256() -> str:
    """SHA-256 of ``score/uv.lock``: the exact package set the scorers ran with (D-249)."""
    return frozen.sha256_file(REPO / "score" / "uv.lock")


def _fingerprint(cfg: Config, model_hashes: dict[str, str]) -> str:
    return cache_mod.fingerprint(
        {
            "scoring_code_version": SCORING_CODE_VERSION,
            "radeval_commit": cfg.get("scoring.radeval.commit"),
            "green_revision": cfg.get("scoring.green.revision"),
            "model_sha256_files": model_hashes,
            "pins": cfg.get("scoring.models.pins"),
            "green_batch_size": cfg.get("scoring.green.batch_size"),
            "judge": {"do_sample": False, "dtype": "float16", "max_length": 2048, "words": 300},
            "text_rules": TEXT_RULES_VERSION,
            # D-249: the score env's lock, so a later package change can't pass --cache-from
            # silently (added before P2's first scoring job, when it was still free).
            "score_lock_sha256": score_lock_sha256(),
        }
    )


def _check_scheme(cfg: Config) -> str | None:
    return load.final_scheme(cfg)


def _write_results(folder: Path, res: pipeline.ScoreResult, header: dict[str, Any]) -> None:
    table.write_scores(folder / "scores.jsonl", res.rows)
    table.write_json(folder / "corpus.json", res.corpus)
    table.write_json(
        folder / "guards.json",
        {
            "groups": res.guards,
            "job": res.job_guards,
            "removed_metrics": res.removed_metrics,
            "optional_errors": res.optional_errors,
            "cache_stats": res.cache_stats,
        },
    )
    table.write_jsonl(folder / "radgraph_annotations.jsonl", res.annotations)
    table.write_json(folder / "results_header.json", header)


def _score(
    args: argparse.Namespace,
    cfg: Config,
    root: Path,
    items: list[pipeline.Item],
    *,
    arms: list[str],
    seed: int | None,
    variant: str,
    inputs: dict[str, Path],
    parent_runs: list[str],
    threshold: float,
    extra: dict[str, Any],
) -> Path:
    from vlsft_score.radeval_run import radeval_version
    from vlsft_score.scorers import RadEvalScorers

    green_dir = root / cfg.get("scoring.green.model_dir")
    scorers_dir, scorers_sha = _scorers(cfg, root)
    model_pairs = [(green_dir, _sha_file(green_dir)), (scorers_dir, scorers_sha)]
    model_hashes = models.verify_before(model_pairs)
    os.environ.update(models.offline_env(scorers_dir))
    installed = radeval_version()
    _check_radeval_commit(cfg, installed)
    cache = cache_mod.PairCache(_fingerprint(cfg, model_hashes), cfg.get("scoring.cache.key"))
    for rid in args.cache_from:
        _require_done(root / "runs" / rid)
    cache_paths = [root / "runs" / rid / "pair_cache.jsonl" for rid in args.cache_from]
    caches_read = cache.read_from(cache_paths)
    extra = {
        **extra,
        "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_override": args.device,
        "scorers_read_from": str(scorers_dir),  # the verified local copy (D-173)
    }
    settings = _settings(cfg, threshold)
    parallel_cards = bool(cfg.get("scoring.parallel_cards"))
    with job.run_unique_job(
        root / "runs",
        lambda: job.score_run_id(
            phase=args.phase or args.stage, arms=arms, seed=seed, variant=variant, cfg6=cfg.cfg6()
        ),
        retries=10 if parallel_cards else 0,
    ) as (run_id, folder):
        inputs = {**inputs, **{p.name: p for _, p in model_pairs}}
        job.write_score_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            inputs=inputs,
            parent_runs=parent_runs,
            caches_read=caches_read,
            extra=extra,
        )
        before = {d: models.snapshot(d) for d, _ in model_pairs}
        scorers = RadEvalScorers(
            green_dir=green_dir,
            output_dir=folder,
            batch_size=settings.batch_size,
            scorers_dir=scorers_dir,
        )
        try:
            res = pipeline.score_items(items, scorers=scorers, cache=cache, settings=settings)
            # Verify models, then check I-C2 right before atomic publish (minimizes TOCTOU).
            for d, snap in before.items():
                models.check_unchanged(d, snap)
            cache.check_ic2(_other_caches(root / "runs", folder), skip_other_fingerprints=True)
            cache.write_new(folder / "pair_cache.jsonl")
            header = {
                "radeval": installed,
                "scoring_code_version": SCORING_CODE_VERSION,
                "green": {
                    "revision": cfg.get("scoring.green.revision"),
                    "batch_size": settings.batch_size,
                    "num_gpus": 1,
                    "do_sample": False,
                    "dtype": "float16",
                    "max_length": 2048,
                    "make_prompt_max_words": 300,
                },
                "model_sha256_files": model_hashes,
                "parse_rule": PARSE_RULE,
                "none_pattern": dict(settings.none_patterns),
                "text_rules": TEXT_RULES_VERSION,
                "score_lock_sha256": score_lock_sha256(),
                "cache_key": settings.key_rule,
                "forms": list(settings.forms),
                "too_short_threshold": threshold,
                "timing": scorers.timing(),
                "removed_metrics": res.removed_metrics,
            }
            _write_results(folder, res, header)
        finally:
            finalize_manifest(folder, cfg)
    return folder


def run_gen(args: argparse.Namespace, cfg: Config, root: Path) -> Path:
    refs, ref_file = _references(cfg, root)
    if len(set(args.runs)) != len(args.runs):
        raise job.JobError(f"a run ID is given twice: {args.runs}")
    for rid in args.runs:
        _require_done(root / "runs" / rid)
    paths = [root / "runs" / rid / GEN_FILE for rid in args.runs]
    rows, infos = load.load_generation_files(paths)
    t_slices = load.check_references(rows, refs, _check_scheme(cfg))
    threshold = too_short_threshold(
        [normalize_ws(r["impression"]) for r in refs.values()],
        float(cfg.get("scoring.too_short.quantile")),
    )
    items = [
        pipeline.Item(
            meta={
                "run_id": r["run_id"],
                "arm": r["arm"],
                "seed": r["seed"],
                "case_id": r["case_id"],
                "split": r["split"],
                "input_condition": r["input_condition"],
                "donor_pass": r["donor_pass"],
                "plumbing_only": load.is_plumbing_only(r),
                "hit_cap": r["hit_cap"],
                "starts_with_impression_prefix": r["starts_with_impression_prefix"],
            },
            reference=refs[r["case_id"]]["impression"],
            output=r["output"],
        )
        for r in rows
    ]
    arms = sorted({r["arm"] for r in rows})
    seeds_seen = {r["seed"] for r in rows}
    inputs = {f"gen/{i.path.parent.name}/{GEN_FILE}": i.path for i in infos}
    inputs["references.jsonl"] = ref_file
    return _score(
        args,
        cfg,
        root,
        items,
        arms=arms,
        seed=next(iter(seeds_seen)) if len(seeds_seen) == 1 else None,
        variant=getattr(args, "variant", "all") or "all",
        inputs=inputs,
        parent_runs=list(args.runs),
        threshold=threshold,
        extra={
            "mode": "gen",
            "files": [{"path": str(i.path), "rows": i.rows, "sha256": i.sha256} for i in infos],
            "t_slices": t_slices,
        },
    )


def run_pairs(args: argparse.Namespace, cfg: Config, root: Path) -> Path:
    pairs, info = load.load_pairs(args.pairs)
    threshold = float(
        too_short_threshold(
            [normalize_ws(p["reference"]) for p in pairs],
            float(cfg.get("scoring.too_short.quantile")),
        )
    )
    items = [
        pipeline.Item(
            meta={k: p[k] for k in ("pair_id", "label", "case_id", "arm", "seed")},
            reference=p["reference"],
            output=p["output"],
        )
        for p in pairs
    ]
    return _score(
        args,
        cfg,
        root,
        items,
        arms=[],
        seed=None,
        variant=f"pairs-{args.what}",
        inputs={args.pairs.name: args.pairs},
        parent_runs=[],
        threshold=threshold,
        extra={
            "mode": "pairs",
            "pairs_file": str(args.pairs),
            "rows": info.rows,
            "note": "too_short threshold from this file's references",
        },
    )


def ratescore_zero(scored: list[str], optional: Any) -> tuple[list[bool] | None, str | None]:
    """RaTEScore self-score 0 per reference (D-080 item 6), or (None, error) if it can't run.

    RaTEScore is nice-to-have (D-079; B76 removes a failing one for every arm). Its failure
    must not cost the RadGraph-XL numbers of the same check (P2 warm-up 2026-11-27: medspacy's
    spaCy 3.7.5 / thinc 8.2.4 don't import under numpy 2.4.6).
    """
    # Empty, punctuation-only, or <3-char strings leave no RaTEScore sentences (IndexError, S4 F-13)
    filled = [t for t in scored if radeval_run.has_ratescore_content(t)]
    try:
        rate = iter(optional("ratescore", filled, filled))
        return [
            next(rate) == 0 if radeval_run.has_ratescore_content(t) else True for t in scored
        ], None  # no usable RaTEScore segment -> zero entity credit
    except Exception as e:  # reported in refcheck.json, never silent
        return None, f"{type(e).__name__}: {e}"[:300]


def run_refcheck(args: argparse.Namespace, cfg: Config, root: Path) -> Path:
    from vlsft_score import radeval_run, radgraph_run

    refs, ref_file = _references(cfg, root)
    texts = [r["impression"] for r in refs.values()]
    scorers_dir, scorers_sha = _scorers(cfg, root)
    models.verify_before([(scorers_dir, scorers_sha)])
    os.environ.update(models.offline_env(scorers_dir))
    run_id = job.score_run_id(
        phase=args.phase or args.stage,
        arms=["refs"],
        seed=None,
        variant="refcheck",
        cfg6=cfg.cfg6(),
    )
    with job.run_job(root / "runs", run_id) as folder:
        job.write_score_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            inputs={"references.jsonl": ref_file},
            parent_runs=[],
            caches_read=[],
            extra={"mode": "refcheck"},
        )
        before = models.snapshot(scorers_dir)
        try:
            scored = [scored_text(t, "stripped") for t in texts]  # the primary form
            anns = radgraph_run.annotate(scored, scorer=radgraph_run.load(scorers_dir / "radgraph"))
            zero, rate_error = ratescore_zero(scored, radeval_run.optional)
            models.check_unchanged(scorers_dir, before)
            report = modes.refcheck_report(texts, anns, zero)
            report["ratescore_note"] = (
                "RaTEScore of each stripped reference against itself; 0 read as no entity "
                "[inferred, check at the first refcheck]"
            )
            if rate_error is not None:
                report["ratescore_error"] = rate_error
            table.write_json(folder / "refcheck.json", report)
        finally:
            finalize_manifest(folder, cfg)
    return folder


def run_batchcheck(args: argparse.Namespace, cfg: Config, root: Path) -> Path:
    from vlsft_score import green_run

    refs, ref_file = _references(cfg, root)
    for rid in args.runs:
        _require_done(root / "runs" / rid)
    rows, infos = load.load_generation_files([root / "runs" / r / GEN_FILE for r in args.runs])
    load.check_references(rows, refs, _check_scheme(cfg))
    rows = sorted(rows, key=lambda r: (r["case_id"], r["arm"]))
    pairs = [  # stripped form (spec §3.9)
        (
            scored_text(refs[r["case_id"]]["impression"], "stripped"),
            scored_text(r["output"], "stripped"),
        )
        for r in rows
    ]
    order = list(range(len(pairs)))
    if args.pass_name == "B8-sh":
        order = modes.batchcheck_order(len(pairs), seeds.stream(cfg, "batchcheck", "shuffle"))
    green_dir = root / cfg.get("scoring.green.model_dir")
    scorers_dir, scorers_sha = _scorers(cfg, root)
    models.verify_before([(green_dir, _sha_file(green_dir)), (scorers_dir, scorers_sha)])
    os.environ.update(models.offline_env(scorers_dir))  # NLTK and HF offline (S4 F-4)
    run_id = job.score_run_id(
        phase=args.phase or args.stage,
        arms=sorted({r["arm"] for r in rows}),
        seed=None,
        variant=f"batchcheck-{args.pass_name}",
        cfg6=cfg.cfg6(),
    )
    with job.run_job(root / "runs", run_id) as folder:
        job.write_score_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            inputs={
                **{f"gen/{i.path.parent.name}/{GEN_FILE}": i.path for i in infos},
                "references.jsonl": ref_file,
            },
            parent_runs=list(args.runs),
            caches_read=[],
            extra={
                "mode": "batchcheck",
                "pass": args.pass_name,
                "order": order,
                "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        )
        before = models.snapshot(green_dir)
        try:
            scorer = green_run.load_scorer(
                green_dir, output_dir=folder, batch_size=PASSES[args.pass_name]
            )
            texts_in_order = green_run.judge_texts(
                scorer,
                [pairs[i][0] for i in order],
                [pairs[i][1] for i in order],
                batch_size=PASSES[args.pass_name],
            )
            texts = [""] * len(pairs)
            for pos, i in enumerate(order):
                texts[i] = texts_in_order[pos]
            models.check_unchanged(green_dir, before)
            table.write_jsonl(
                folder / JUDGE_FILE,
                (
                    {"case_id": r["case_id"], "arm": r["arm"], "text": t}
                    for r, t in zip(rows, texts, strict=True)
                ),
            )
        finally:
            finalize_manifest(folder, cfg)
    return folder


def run_batchcheck_report(args: argparse.Namespace, cfg: Config, root: Path) -> Path:
    passes: dict[str, list[str]] = {}
    arms: list[str] | None = None
    keys: list[tuple[str, str]] | None = None
    for rid in args.passes:
        _require_done(root / "runs" / rid)
        meta = json.loads((root / "runs" / rid / "score_inputs.json").read_text(encoding="utf-8"))
        rows = table.read_scores(root / "runs" / rid / JUDGE_FILE, numeric=())
        if meta["pass"] in passes:
            raise job.JobError(f"pass {meta['pass']} given twice (S4 F-11)")
        pair_keys = [(r["case_id"], r["arm"]) for r in rows]
        if keys is not None and pair_keys != keys:
            raise job.JobError(f"{rid} judged other pairs than the first pass (S4 F-11)")
        keys = pair_keys
        passes[meta["pass"]] = [r["text"] for r in rows]
        arms = arms or [r["arm"] for r in rows]
    report = modes.batchcheck_report(passes, arms or [], cfg.get("scoring.green.none_pattern"))
    run_id = job.score_run_id(
        phase=args.phase or args.stage,
        arms=["report"],
        seed=None,
        variant="batchcheck-report",
        cfg6=cfg.cfg6(),
    )
    with job.run_job(root / "runs", run_id) as folder:
        job.write_score_manifest(
            folder,
            cfg,
            run_id=run_id,
            repo=REPO,
            inputs={},
            parent_runs=list(args.passes),
            caches_read=[],
            extra={"mode": "batchcheck-report"},
        )
        try:
            table.write_json(folder / "batchcheck.json", report)
        finally:
            finalize_manifest(folder, cfg)
    return folder


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.base, args.arm, stage=args.stage, pilot=args.pilot)
    job.set_visible_devices(args.device or cfg.get("scoring.device"))  # before torch loads
    _check_implemented(cfg)
    root = paths.resolve_server_root(cfg, args.root)
    run = {
        "gen": run_gen,
        "pairs": run_pairs,
        "refcheck": run_refcheck,
        "batchcheck": run_batchcheck,
        "batchcheck-report": run_batchcheck_report,
    }[args.mode]
    folder = run(args, cfg, root)
    print(f"done {folder}")
    if args.out_file:
        args.out_file.write_text(str(folder) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
