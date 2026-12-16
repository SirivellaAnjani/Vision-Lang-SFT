"""Tier-1 N1 free text baselines (CPU-only, zero GPU generation; planning/nice_to_have.md §N1).

Produces three schema-v1 ``generations.jsonl`` run folders on test split ``T`` (``T20 + T10``,
``N = 962``) so ``score/score.py gen`` scores them through the exact same offline ``envs/score``
pipeline as the trained models:

1. ``copy_findings`` (arm ``N1copy``): each test case's whitespace-normalised Findings text.
2. ``lead1_findings`` (arm ``N1lead1``): the first sentence of each test case's Findings text.
3. ``normal_template`` (arm ``N1tmpl``): the single most frequent whitespace-normalised Impression
   computed strictly from the training split ``R`` (``1,911`` cases; zero test leakage).

D-143 privacy safeguard: because ``N1`` baseline ``generations.jsonl`` files contain verbatim
Open-i text, ``scripts/push_results.sh`` blocks ``generations.jsonl`` for ``tier1-n1-*`` runs and
blocks ``n1_template_local.json`` globally. Only numeric scores, counts, and SHA-256 hashes travel
to ``Vision-Lang-SFT-Results``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import manifest, paths, runs, schema
from vlsft import model as M
from vlsft.data.text import model_input_text
from vlsft.train import load_cfg

REPO = Path(__file__).resolve().parents[2]
log = logging.getLogger("tier1_n1")

BASELINES: Mapping[str, tuple[str, str]] = {
    "copy_findings": ("N1copy", "copy"),
    "lead1_findings": ("N1lead1", "lead1"),
    "normal_template": ("N1tmpl", "tmpl"),
}

# Abbreviations that should not trigger a sentence split when followed by whitespace.
# Unit abbreviations (cm., mm., etc.) frequently end radiology sentences and are NOT suppressed.
_ABBREV_RE = re.compile(r"(?i)\b(?:dr|mr|mrs|ms|vs|approx|no|nos|fig|st|e\.g|i\.e)\.$")
# Split after ., !, or ? followed by whitespace (not inside decimals like "2.5").
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def first_sentence(text: str) -> str:
    """Deterministic first-sentence extractor for radiology Findings text (no external data)."""
    cleaned = model_input_text(text)
    if not cleaned:
        return ""
    parts = _SENT_SPLIT_RE.split(cleaned)
    if len(parts) <= 1:
        return cleaned
    acc = [parts[0]]
    for nxt in parts[1:]:
        prev = acc[-1]
        # Avoid splitting after known clinical abbreviations or numbered list prefixes like "1."
        if _ABBREV_RE.search(prev) or re.fullmatch(r"\d+\.", prev):
            acc.append(nxt)
            continue
        break
    return " ".join(acc).strip()


def select_normal_template(train_impressions: Sequence[str]) -> dict[str, Any]:
    """Select the single most frequent whitespace-normalised Impression from split ``R`` ONLY.

    Ties break deterministically by lexicographical order of the normalised string.
    """
    if not train_impressions:
        raise ValueError("training split R has no impressions")
    counts = Counter(model_input_text(imp) for imp in train_impressions)
    # Exclude empty strings if any non-empty impression exists
    non_empty = {k: v for k, v in counts.items() if k}
    pool = non_empty or counts
    template, top_count = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    total = len(train_impressions)
    return {
        "template": template,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "template_words": len(template.split()),
        "r_count": int(top_count),
        "r_total": int(total),
        "r_share": float(top_count) / float(total),
        "n_distinct_r_impressions": len(counts),
    }


def _n1_rows(
    *,
    run_id: str,
    arm: str,
    cases: Sequence[Any],
    outputs: Sequence[str],
    baseline: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c, out in zip(cases, outputs, strict=True):
        rows.append(
            {
                "schema_version": schema.SCHEMA_VERSION,
                "run_id": run_id,
                "parent_run": None,
                "checkpoint": None,
                "arm": arm,
                "seed": 0,
                "case_id": str(c.uid),
                "split": "T",
                "input_condition": "no_image",
                "donor_pass": None,
                "donor_case_id": None,
                "frontal_image_id": None,
                "flipped": False,
                "medoid_id": None,
                "output": out,
                "n_new_tokens": len(out.split()),
                "hit_cap": False,
                "starts_with_impression_prefix": out.lstrip().lower().startswith("impression:"),
                "decoding": {"baseline": baseline, "deterministic": True},
                "seconds": 0.0,
            }
        )
    return rows


def build_n1_baselines(
    cfg: Any,
    root: Path,
    *,
    cases_r: Sequence[Any],
    cases_t: Sequence[Any],
    inputs: Mapping[str, str],
    phase: str = "tier1",
    baselines: Sequence[str] = ("copy_findings", "lead1_findings", "normal_template"),
) -> dict[str, Path]:
    """Build one fail-if-exists ``runs/tier1-n1-*`` folder per requested N1 baseline."""
    tmpl_info = select_normal_template([c.impression for c in cases_r])
    template_str = tmpl_info["template"]
    # Privacy-safe summary (no raw Open-i text; SHA-256 + counts only)
    tmpl_safe = {k: v for k, v in tmpl_info.items() if k != "template"}

    out_folders: dict[str, Path] = {}
    for name in baselines:
        if name not in BASELINES:
            raise ValueError(f"unknown N1 baseline {name!r}; expected {sorted(BASELINES)}")
        arm, variant = BASELINES[name]
        run_id = runs.build_run_id(
            phase=phase,
            stage="n1",
            arm=arm,
            seed=0,
            variant=variant,
            cfg6=cfg.cfg6(),
        )
        folder = runs.create_job_folder(root / "runs", run_id)
        handler = manifest.setup_job_logging(folder)
        try:
            manifest.write_manifest(
                folder,
                cfg,
                run_id=run_id,
                repo=REPO,
                run_seed=None,
                inputs_sha256=dict(inputs),
                determinism="deterministic CPU baseline (N1, zero GPU)",
                parent_run=None,
                checkpoint=None,
                extra_meta={
                    "baseline": name,
                    "run_kind": "Tier-1 N1 free text baseline",
                    "d143_generations_never_push": True,
                },
            )
            if name == "copy_findings":
                outputs = [model_input_text(c.findings) for c in cases_t]
            elif name == "lead1_findings":
                outputs = [first_sentence(c.findings) for c in cases_t]
            else:
                outputs = [template_str for _ in cases_t]
                # Keep the literal template text strictly local on Fir (in NEVER_PUSH)
                (folder / "n1_template_local.json").write_text(
                    json.dumps(tmpl_info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            rows = _n1_rows(run_id=run_id, arm=arm, cases=cases_t, outputs=outputs, baseline=name)
            schema.write_generations(folder / "generations.jsonl", rows)
            word_counts = [len(o.split()) for o in outputs]
            gen_summary: dict[str, Any] = {
                "n": len(rows),
                "baseline": name,
                "arm": arm,
                "cap_hits": 0,
                "empty": sum(not o.strip() for o in outputs),
                "mean_words": sum(word_counts) / len(word_counts) if word_counts else 0.0,
                "run_kind": "Tier-1 N1 free text baseline",
            }
            if name == "normal_template":
                gen_summary["normal_template_r"] = tmpl_safe
            (folder / "gen_summary.json").write_text(
                json.dumps(gen_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            n1_summary: dict[str, Any] = {
                "run_id": run_id,
                "baseline": name,
                "arm": arm,
                "n_test_cases": len(cases_t),
                "n_train_r_cases": len(cases_r),
                "empty": gen_summary["empty"],
                "mean_words": gen_summary["mean_words"],
                "normal_template_r": tmpl_safe,
            }
            (folder / "n1_summary.json").write_text(
                json.dumps(n1_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            runs.set_status(folder, runs.DONE)
            out_folders[name] = folder
            log.info("built N1 baseline %s -> %s (%d cases)", name, run_id, len(rows))
        except BaseException as exc:
            runs.set_status(folder, f"failed: {type(exc).__name__}: {exc}".splitlines()[0][:300])
            raise
        finally:
            manifest.finalize_manifest(folder, cfg)
            logging.getLogger().removeHandler(handler)
            handler.close()
    return out_folders


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m vlsft.tier1_n1", description=__doc__.splitlines()[0]
    )
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--phase", default="tier1")
    p.add_argument(
        "--baselines",
        nargs="+",
        default=list(BASELINES),
        choices=sorted(BASELINES),
    )
    p.add_argument("--out-json", type=Path, default=None, help="write {baseline: run_dir} JSON")
    a = p.parse_args(argv)
    if not runs.PHASE_RE.match(a.phase):
        raise SystemExit(f"--phase {a.phase!r} does not match {runs.PHASE_RE.pattern}")
    cfg = load_cfg("A1", stage="main", pilot=False)
    root = paths.resolve_server_root(cfg, a.server_root)
    loaded, inputs = M.load_cases(cfg, root, ["R", "T20", "T10"])
    cases_r = sorted(loaded["R"], key=lambda c: c.uid)
    cases_t = sorted((*loaded["T20"], *loaded["T10"]), key=lambda c: c.uid)
    folders = build_n1_baselines(
        cfg,
        root,
        cases_r=cases_r,
        cases_t=cases_t,
        inputs=inputs,
        phase=a.phase,
        baselines=a.baselines,
    )
    mapping = {k: str(v) for k, v in folders.items()}
    print(json.dumps(mapping, indent=2, sort_keys=True), flush=True)
    if a.out_json:
        a.out_json.write_text(
            json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
