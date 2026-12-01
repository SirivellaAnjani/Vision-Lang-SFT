"""D-200 edit read: the fill-in answer file and its check (track post-train-eval).

D-200 / D-212 item 3: before any perturbed output is scored, the team reads the 40 sampled edits
that ``vlsft.perturb`` wrote to ``read_sheet.md`` (type (i) comparator, lowest main seed) and
records "adds exactly one error: yes / no / unclear" per edit. The rate is reported; no rule
changes after the read.

The sheet holds report text (outputs, references), so it never goes to a repo. The answers come
back in a CSV with **no text**: row number, type, tier, uid, the sheet's SHA-256, and the answer.

    python -m vlsft.d200 blank --sheet <read_sheet.md> --out <answers.csv>
    python -m vlsft.d200 check --sheet <read_sheet.md> --answers <answers.csv> [--out <json>]

``check`` refuses (exit 1) unless: the sheet sits in its perturbation run's folder beside that
run's ``pc_summary.json``; that run is D-212's read (A1 without its image, lowest main seed); the
sheet holds min(10, achieved) edits of each type; the answer file has exactly the sheet's rows, in
order, for the same sheet bytes (its SHA-256); and every answer is yes / no / unclear. It prints
and writes the counts per type, per tier and overall, with the run's ID, arm, seed and hashes.

Where: both commands run in the **container** on the run folder's own ``read_sheet.md`` (the
sheet's hash binds the answers to those bytes; a laptop copy whose line endings change would not
match). The filled answer file holds no text, so it can travel by git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Mirrors vlsft.perturb.TIER and vlsft.positive_control.READ_ORDER; tests/test_d200.py ties them,
# so a change there fails a test instead of drifting.
TIER = {"fp1": "specific", "fn": "specific", "lat": "specific", "fp2": "generic"}
READ_ORDER = ("fp1", "fp2", "fn", "lat")
PER_TYPE = 10  # D-200: 10 per type and tier; a type with fewer edits is read in full (D-212)
ANSWERS = ("yes", "no", "unclear")
COLUMNS = ["row", "type", "tier", "uid", "sheet_sha256", "answer"]
SUMMARY = "pc_summary.json"  # vlsft.perturb's run summary, beside its read_sheet.md
TYPE_I = ("A1", "no_image")  # vlsft.perturb.TYPE_I_COMPARATOR (D-145 type (i))
HEADER = "| # | Type | Tier | uid | Output | Reference | Edited | Adds exactly one error? |"
_CELL_SPLIT = re.compile(r"(?<!\\)\|")


class D200Error(ValueError):
    """The sheet or the answer file is not a clean D-200 read."""


@dataclass(frozen=True)
class Row:
    row: int
    kind: str
    tier: str
    uid: str


def sheet_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_sheet(text: str) -> list[Row]:
    """The sheet's rows (row number, type, tier, uid), checked against D-200's sample rules."""
    lines = text.splitlines()
    if HEADER not in lines:
        raise D200Error(
            "no D-200 table header in the sheet (is this vlsft.perturb's read_sheet.md?)"
        )
    rows: list[Row] = []
    for line in lines[lines.index(HEADER) + 2 :]:
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in _CELL_SPLIT.split(line)[1:-1]]
        if len(cells) != 8:
            raise D200Error(f"sheet row has {len(cells)} cells, not 8: {line[:80]!r}")
        n, kind, tier, uid = cells[0], cells[1].lower(), cells[2], cells[3]
        if not n.isdigit():
            raise D200Error(f"sheet row number {n!r} is not a number")
        if kind not in TIER or TIER[kind] != tier:
            raise D200Error(f"sheet row {n}: type {cells[1]!r} / tier {tier!r} is not a D-200 pair")
        if cells[7]:
            raise D200Error(
                f"sheet row {n} has an answer typed into the sheet; answers go only in the "
                "answer file (python -m vlsft.d200 blank)"
            )
        rows.append(Row(int(n), kind, tier, uid))
    if not rows:
        raise D200Error("the sheet has no rows")
    if [r.row for r in rows] != list(range(1, len(rows) + 1)):
        raise D200Error("sheet rows are not numbered 1..n")
    order = [READ_ORDER.index(r.kind) for r in rows]
    if order != sorted(order):
        raise D200Error("sheet rows are not in the read order fp1, fp2, fn, lat")
    for t in READ_ORDER:
        uids = [r.uid for r in rows if r.kind == t]
        if len(uids) > PER_TYPE:
            raise D200Error(f"{len(uids)} {t} rows; D-200 reads at most {PER_TYPE} per type")
        if len(set(uids)) != len(uids):
            raise D200Error(f"a {t} uid appears twice")
    return rows


def run_summary(sheet: Path, rows: Sequence[Row], lowest_main_seed: int) -> dict[str, Any]:
    """D-212 item 3: the sheet must come from the perturbation run beside it (its
    ``pc_summary.json``), that run must be the type (i) comparator (A1 without its image) at the
    lowest main seed, and the sheet must hold min(10, achieved) edits of every type."""
    path = sheet.parent / SUMMARY
    if not path.is_file():
        raise D200Error(f"no {SUMMARY} beside the sheet ({path}); use the run's own sheet")
    try:
        summ = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise D200Error(f"can't read {path}: {e}") from e
    if not summ.get("read_sheet"):
        raise D200Error(f"{summ.get('run_id')}: its {SUMMARY} says no read sheet was written")
    who = (summ.get("arm"), summ.get("input_condition"), summ.get("seed"))
    if who != (*TYPE_I, lowest_main_seed):
        raise D200Error(
            f"{summ.get('run_id')} is {who}; D-212's read is A1 no_image at the lowest main seed "
            f"{lowest_main_seed}"
        )
    achieved = summ.get("achieved") or {}
    for t in READ_ORDER:
        want = min(PER_TYPE, int(achieved.get(t, 0)))
        got = sum(r.kind == t for r in rows)
        if got != want:
            raise D200Error(
                f"{got} {t} rows in the sheet; the run achieved {achieved.get(t, 0)} {t} edits, "
                f"so the read has {want}"
            )
    return {
        "run_id": summ.get("run_id"),
        "arm": summ.get("arm"),
        "seed": summ.get("seed"),
        "input_condition": summ.get("input_condition"),
        "checkpoint": summ.get("checkpoint"),
        "pc_summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _read_sheet_text(sheet: Path) -> str:
    try:
        return sheet.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise D200Error(f"can't read the sheet {sheet}: {e}") from e


def blank(sheet: Path, out: Path) -> int:
    rows = parse_sheet(_read_sheet_text(sheet))
    sha = sheet_sha256(sheet)
    with out.open("x", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r.row, r.kind, r.tier, r.uid, sha, ""])
    return len(rows)


def read_answers(answers: Path) -> list[dict[str, str]]:
    try:
        # utf-8-sig: Excel's "CSV UTF-8" adds a byte-order mark
        with answers.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != COLUMNS:
                raise D200Error(f"answer file columns {reader.fieldnames} != {COLUMNS}")
            got = []
            for g in reader:
                if None in g or any(v is None for v in g.values()):
                    raise D200Error(
                        f"answer file line {reader.line_num}: not exactly {len(COLUMNS)} fields "
                        "(extra or missing cells; the file must hold no text)"
                    )
                got.append(g)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise D200Error(f"can't read the answer file {answers}: {e}") from e
    return got


def check(sheet: Path, answers: Path, *, lowest_main_seed: int) -> dict[str, Any]:
    rows = parse_sheet(_read_sheet_text(sheet))
    run = run_summary(sheet, rows, lowest_main_seed)
    sha = sheet_sha256(sheet)
    got = read_answers(answers)
    if len(got) != len(rows):
        raise D200Error(f"answer file has {len(got)} rows; the sheet has {len(rows)}")
    shas = {g["sheet_sha256"].strip() for g in got}
    if shas != {sha}:
        raise D200Error(
            "the answer file was made for another sheet, or the sheet changed since (e.g. line "
            f"endings on a copy): sheet SHA-256 {sha[:12]}, answer file "
            f"{sorted(s[:12] for s in shas)}"
        )
    by_type = {t: dict.fromkeys(ANSWERS, 0) for t in READ_ORDER if any(r.kind == t for r in rows)}
    for r, g in zip(rows, got, strict=True):
        want = [str(r.row), r.kind, r.tier, r.uid]
        have = [g["row"].strip(), g["type"].strip().lower(), g["tier"].strip(), g["uid"].strip()]
        if have != want:
            raise D200Error(f"answer row {r.row}: {have} does not match the sheet's {want}")
        a = g["answer"].strip().lower()
        if a not in ANSWERS:
            raise D200Error(
                f"answer row {r.row} ({r.kind}, uid {r.uid}): {g['answer']!r} is not "
                "yes / no / unclear"
            )
        by_type[r.kind][a] += 1
    by_tier: dict[str, dict[str, int]] = {}
    for t, c in by_type.items():
        tier = by_tier.setdefault(TIER[t], dict.fromkeys(ANSWERS, 0))
        for a in ANSWERS:
            tier[a] += c[a]
    overall = {a: sum(c[a] for c in by_type.values()) for a in ANSWERS}
    n = len(rows)
    return {
        "decision": "D-200 (sample D-212 item 3)",
        **run,
        "sheet_sha256": sha,
        "answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
        "n": n,
        "n_per_type": {t: sum(c.values()) for t, c in by_type.items()},
        "by_type": by_type,
        "by_tier": by_tier,
        "overall": overall,
        "yes_share": overall["yes"] / n,
        "note": "reported as read; no rule changes after this read (D-200)",
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.d200", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("blank", help="write the empty answer file for a sheet")
    b.add_argument("--sheet", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check", help="check a filled answer file against its sheet")
    c.add_argument("--sheet", type=Path, required=True)
    c.add_argument("--answers", type=Path, required=True)
    c.add_argument("--out", type=Path, help="also write the result here (JSON, no text)")
    a = p.parse_args(argv)
    try:
        if a.mode == "blank":
            n = blank(a.sheet, a.out)
            print(f"D-200 answer file written: {a.out} ({n} rows; fill the answer column)")
            return 0
        from vlsft.train import load_cfg

        res = check(a.sheet, a.answers, lowest_main_seed=min(load_cfg("A1").get("seeds.main")))
        if a.out:
            with a.out.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(res, indent=2) + "\n")
    except (D200Error, OSError) as e:
        print(f"D-200 CHECK STOPPED: {e}", file=sys.stderr, flush=True)
        return 1
    o = res["overall"]
    print(
        f"D-200 read OK: {res['run_id']}: {res['n']} edits; yes {o['yes']}, no {o['no']}, "
        f"unclear {o['unclear']} (yes share {res['yes_share']:.2f}); per type "
        f"{json.dumps(res['by_type'])}" + (f"; written to {a.out}" if a.out else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
