"""Scorer warm-up (M5 spec §2.4; P2, track p2-scoring): fetch every scorer once, online, on CPU.

Runs every scorer the scoring job and the shell tests use on two made-up pairs, so each one
downloads its files into a staging tree on the container's local disk (file locks hang on NFS
``/data``, D-173). Then it reports every Hugging Face repo it fetched, with the commit
``refs/main`` points at, against ``scoring.models.pins`` (spec §2.4: a moved upstream is a
version decision, so the job stops). Copying the staging tree to ``models/scorers-v1`` and
writing its hash file is a separate step.

Run in envs/score, CPU only, with the scorer locations set (all on /opt):
    CUDA_VISIBLE_DEVICES= HF_HUB_CACHE=<staging>/hf NLTK_DATA=<staging>/nltk
    STANZA_RESOURCES_DIR=/opt/dlproject/cache/stanza
    python warmup.py --repo /data/DLproject/code --staging /opt/dlproject/staging/scorers-v1

Exit 0: every must-have and test scorer ran and every pinned repo matches. 3: a pin mismatch
(stop; nothing is copied). 1: a must-have or test scorer failed. Nice-to-have failures are
listed, not fatal (B76: such a metric is removed for every arm). 2: refused (bad setup).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Made-up toy pairs (not dataset text): enough for every scorer to load and run once.
REFS = ["No pleural effusion.", "Heart size is normal."]
HYPS = ["No effusion.", "Mild cardiomegaly."]

MUST, TEST, NICE = "must-have", "shell tests", "nice-to-have"
EXIT_OK, EXIT_SCORER, EXIT_REFUSED, EXIT_PIN = 0, 1, 2, 3


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="warmup.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, required=True, help="the code checkout (has score/, src/)")
    p.add_argument("--staging", type=Path, required=True, help="the staging tree on local disk")
    p.add_argument("--report", type=Path, help="also write the JSON report here")
    p.add_argument("--allow-gpu", action="store_true", help="run even if a GPU is visible")
    p.add_argument(
        "--allow-non-opt",
        action="store_true",
        help="DRAC: allow staging outside /opt (e.g. $SCRATCH or $SLURM_TMPDIR)",
    )
    p.add_argument(
        "--only-steps",
        default="",
        help="comma-separated case-insensitive substrings to filter warmup steps (DRAC low-RAM)",
    )
    return p.parse_args(argv)


def check_setup(staging: Path, env: dict[str, str], *, allow_non_opt: bool = False) -> list[str]:
    """Problems that make the warm-up fill the wrong place (empty list: fine)."""
    problems = []
    want = {"HF_HUB_CACHE": staging / "hf", "NLTK_DATA": staging / "nltk"}
    for var, path in want.items():
        if Path(env.get(var, "")) != path:
            problems.append(f"{var} must be {path} (is {env.get(var)!r})")
    if not env.get("STANZA_RESOURCES_DIR"):
        problems.append("STANZA_RESOURCES_DIR is unset (Stanza would write under $HOME, NFS)")
    if env.get("HF_HUB_OFFLINE") == "1" or env.get("TRANSFORMERS_OFFLINE") == "1":
        problems.append("offline mode is on; the warm-up must download")
    non_opt_ok = allow_non_opt or env.get("VLSFT_DRAC_MODE") == "1"
    if not non_opt_ok and not staging.as_posix().startswith("/opt/"):
        problems.append(f"staging {staging} is not on the local disk /opt (D-173)")
    return problems


def run_steps(
    steps: list[tuple[str, str, Callable[[], Any]]],
) -> list[dict[str, Any]]:
    """Run each step, record ok / error and seconds; never stop early."""
    out = []
    for name, tier, fn in steps:
        start = time.perf_counter()
        try:
            value = fn()
            rec = {"step": name, "tier": tier, "ok": True, "value": _short(value)}
        except Exception as e:  # a failure is recorded; the next step still runs
            rec = {
                "step": name,
                "tier": tier,
                "ok": False,
                "error": f"{type(e).__name__}: {e}"[:500],
                "trace": traceback.format_exc()[-1500:],
            }
        rec["seconds"] = round(time.perf_counter() - start, 1)
        print(f"{'OK  ' if rec['ok'] else 'FAIL'} [{tier}] {name} ({rec['seconds']} s)", flush=True)
        if not rec["ok"]:
            print(f"     {rec['error']}", flush=True)
        out.append(rec)
    return out


def _short(value: Any) -> str:
    return repr(value)[:200]


def hf_repos(cache_dirs: list[Path]) -> list[dict[str, Any]]:
    """Every ``models--org--name`` repo under the given HF-cache-shaped folders, with its refs."""
    out = []
    for base in cache_dirs:
        if not base.is_dir():
            continue
        for d in sorted(base.glob("models--*")):
            parts = d.name.split("--")[1:]
            refs_dir = d / "refs"
            refs = (
                {r.name: r.read_text().strip() for r in sorted(refs_dir.iterdir()) if r.is_file()}
                if refs_dir.is_dir()
                else {}
            )
            snaps = (
                sorted(s.name for s in (d / "snapshots").glob("*"))
                if (d / "snapshots").is_dir()
                else []
            )
            out.append(
                {"repo": "/".join(parts), "where": str(base), "refs": refs, "snapshots": snaps}
            )
    return out


def pin_status(repos: list[dict[str, Any]], pins: dict[str, str]) -> list[dict[str, Any]]:
    """MATCH / MISMATCH against ``scoring.models.pins``; NEW for a repo with no pin yet.

    A repo fetched at a tag (Stanza's models) has no ``refs/main``; it is NEW with its tag ref.
    """
    out = []
    for r in repos:
        main = r["refs"].get("main")
        pin = pins.get(r["repo"])
        if pin is None:
            status = "NEW"
        elif main is None:
            status = "MISMATCH" if pin not in r["snapshots"] else "MATCH"
        else:
            status = "MATCH" if main == pin else "MISMATCH"
        out.append({**r, "pin": pin, "status": status})
    return out


MODEL_NAME_RE = re.compile(r'"(?:model_name|transformer_model_name)"\s*:\s*"([^"]+)"')


def radgraph_backbones(dirs: list[Path]) -> list[dict[str, str]]:
    """Backbone ids named in the RadGraph archives' config files (spec §2.4: recorded here)."""
    out = []
    for base in dirs:
        if not base.is_dir():
            continue
        for cfg in sorted(base.rglob("config.json")):
            if "models--" in str(cfg):
                continue  # an HF snapshot's config, not an archive's
            for name in sorted(set(MODEL_NAME_RE.findall(cfg.read_text(errors="replace")))):
                out.append({"config": str(cfg), "model_name": name})
    return out


def exit_code(steps: list[dict[str, Any]], pins: list[dict[str, Any]]) -> int:
    if any(p["status"] == "MISMATCH" for p in pins):
        return EXIT_PIN
    if any(not s["ok"] and s["tier"] in (MUST, TEST) for s in steps):
        return EXIT_SCORER
    return EXIT_OK


RATESCORE_REPOS = ("Angelakeke/RaTE-NER-Deberta", "FremyCompany/BioLORD-2023-C")


def ratescore_gates(
    steps: list[dict[str, Any]],
    repos: list[dict[str, Any]],
    value: float | None,
    expected: float,
    rel: float,
    error: str | None = None,
) -> dict[str, Any]:
    """D-249's gates 2 and 3 (before P2-3). Report-only: they never change the exit code.

    Gate 2: the ``ratescore`` step ran and both of RaTEScore's model repos MATCH their pins.
    Gate 3: RaTEScore on RadEval's 6 ``test_basics`` pairs is within ``rel`` of ``expected``
    (RadEval's own test tolerance). A failed gate means D-249's fallback: drop ``ratescore``
    from ``scoring.metrics.nice_to_have`` for every arm (a config change).
    """
    step_ok = any(s["step"].startswith("ratescore") and s["ok"] for s in steps)
    status = {r["repo"]: r["status"] for r in repos}
    gate2 = step_ok and all(status.get(name) == "MATCH" for name in RATESCORE_REPOS)
    gate3 = value is not None and abs(value - expected) <= rel * abs(expected)
    return {
        "gate2_pass": gate2,
        "gate2_repos": {name: status.get(name, "absent") for name in RATESCORE_REPOS},
        "gate3_pass": gate3,
        "gate3_value": value,
        "gate3_expected": expected,
        "gate3_rel": rel,
        "gate3_error": error,
    }


def ratescore_value(repo: Path) -> tuple[float | None, float, float, str | None]:
    """RaTEScore's aggregate on RadEval's 6 ``test_basics`` pairs (the T-RE-1 fixture)."""
    fix = json.loads(
        (repo / "tests" / "score" / "fixtures" / "radeval_basics.json").read_text(encoding="utf-8")
    )
    exp = fix["expected"]["ratescore"]
    try:
        from radeval import RadEval

        got = RadEval(metrics=["ratescore"], show_progress=False)(
            refs=fix["refs"], hyps=fix["hyps"]
        )
        return float(got["ratescore"]), exp["value"], exp["rel"], None
    except Exception as e:  # a gate failure is reported, never a crash
        return None, exp["value"], exp["rel"], f"{type(e).__name__}: {e}"[:300]


def build_steps(staging: Path) -> list[tuple[str, str, Callable[[], Any]]]:
    """The scorers, in an order that fills both CheXbert caches (see the comments)."""
    from vlsft_score import chexbert_run, radeval_run, radgraph_run

    def radeval_metric(name: str) -> Callable[[], Any]:
        def go() -> Any:
            from radeval import RadEval

            return sorted(RadEval(metrics=[name], show_progress=False)(refs=REFS, hyps=HYPS))

        return go

    def chexbert_default_cache() -> Any:
        # RadEval's own f1chexbert adapter, radcliq and T-RE-1/T-RE-4 read RadEval's default
        # CheXbert cache; this fills it on CPU (the adapter's default device is "cuda").
        return chexbert_run.labels(REFS, scorer=chexbert_run.load(device="cpu"))

    def chexbert_direct() -> Any:
        # Our scoring path: CACHE_DIR set to scorers-v1/hf. Must run after the default-cache
        # step, because load() sets the module global for the rest of the process.
        return chexbert_run.labels(
            REFS, scorer=chexbert_run.load(device="cpu", hf_cache=staging / "hf")
        )

    steps: list[tuple[str, str, Callable[[], Any]]] = [
        ("import radeval (NLTK punkt_tab)", MUST, lambda: __import__("radeval").__name__),
        (
            "ROUGE-L + BERTScore",
            MUST,
            lambda: radeval_run.rouge_bertscore(radeval_run.load_rouge_bertscore(), REFS, HYPS),
        ),
        ("BLEU-4", MUST, lambda: radeval_run.bleu_corpus(REFS, HYPS)),
        (
            "RadGraph-XL (scorers-v1/radgraph)",
            MUST,
            lambda: len(radgraph_run.score(REFS, HYPS, model_cache_dir=staging / "radgraph")),
        ),
        ("CheXbert (RadEval default cache)", TEST, chexbert_default_cache),
        ("CheXbert (scorers-v1/hf)", MUST, chexbert_direct),
        ("RadGraph-XL (RadEval default cache)", TEST, radeval_metric("radgraph")),
        ("temporal (Stanza)", TEST, radeval_metric("temporal")),
    ]
    steps += [
        (f"{name} (nice-to-have)", NICE, lambda n=name: radeval_run.optional(n, REFS, HYPS))
        for name in radeval_run.OPTIONAL_KEYS
    ]
    return steps


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    staging = args.staging
    problems = check_setup(staging, dict(os.environ), allow_non_opt=args.allow_non_opt)
    if problems:
        for p in problems:
            print(f"REFUSED: {p}", flush=True)
        return EXIT_REFUSED
    for sub in ("hf", "radgraph", "nltk"):
        (staging / sub).mkdir(parents=True, exist_ok=True)
    for sub in (args.repo / "score", args.repo / "src"):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    import torch  # after CUDA_VISIBLE_DEVICES is final (set by the command line)
    import yaml

    if torch.cuda.is_available() and not args.allow_gpu:
        print("REFUSED: a GPU is visible; run with CUDA_VISIBLE_DEVICES= (CPU only)", flush=True)
        return EXIT_REFUSED
    base = yaml.safe_load((args.repo / "configs" / "base.yaml").read_text(encoding="utf-8"))
    pins = dict(base["scoring"]["models"]["pins"]["value"])

    all_steps = build_steps(staging)
    if args.only_steps.strip():
        needles = [s.strip().lower() for s in args.only_steps.split(",") if s.strip()]
        all_steps = [st for st in all_steps if any(needle in st[0].lower() for needle in needles)]
        if not all_steps:
            print(f"REFUSED: --only-steps={args.only_steps!r} matched 0 steps", flush=True)
            return EXIT_REFUSED
    steps = run_steps(all_steps)

    from appdirs import user_cache_dir
    from radeval.metrics.radgraph._vendor import core as radgraph_core

    default_chexbert = Path(user_cache_dir("chexbert"))
    default_radgraph = Path(radgraph_core.CACHE_DIR)
    repos = pin_status(
        hf_repos([staging / "hf", staging / "radgraph", default_chexbert, default_radgraph]), pins
    )
    backbones = radgraph_backbones([staging / "radgraph", default_radgraph])
    code = exit_code(steps, repos)
    gates = ratescore_gates(steps, repos, *ratescore_value(args.repo))
    report = {
        "exit": code,
        "staging": str(staging),
        "default_caches": {"chexbert": str(default_chexbert), "radgraph": str(default_radgraph)},
        "steps": steps,
        "repos": repos,
        "radgraph_backbones": backbones,
        "ratescore_gates": gates,
    }
    print("\n=== repos (refs/main vs scoring.models.pins)")
    for r in repos:
        print(f"{r['status']:8} {r['repo']}  refs={r['refs']}  pin={r['pin']}  in {r['where']}")
    print("=== RadGraph archive backbones")
    for b in backbones:
        print(f"{b['model_name']}  ({b['config']})")
    print(
        f"=== GATE 2 (D-249): {'PASS' if gates['gate2_pass'] else 'FAIL'}: ratescore step and "
        f"model pins {gates['gate2_repos']}"
    )
    shown = "n/a" if gates["gate3_value"] is None else f"{gates['gate3_value']:.6f}"
    print(
        f"=== GATE 3 (D-249): {'PASS' if gates['gate3_pass'] else 'FAIL'}: RaTEScore on RadEval's"
        f" 6 test pairs = {shown}, expected {gates['gate3_expected']:.6f} within "
        f"{gates['gate3_rel']:.0%}" + (f" ({gates['gate3_error']})" if gates["gate3_error"] else "")
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    verdict = {
        EXIT_OK: "WARM-UP OK",
        EXIT_SCORER: "WARM-UP FAILED: a must-have or test scorer",
        EXIT_PIN: "WARM-UP STOPPED: pin mismatch",
    }
    print(f"=== {verdict[code]} (exit {code})", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
