"""D-200 answer file and check (vlsft.d200; track post-train-eval)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from vlsft import d200, perturb
from vlsft import positive_control as pc


def edits() -> list[pc.Edit]:
    out = []
    for t, n in (("fp1", 10), ("fp2", 10), ("fn", 10), ("lat", 4)):  # lat: fewer, read in full
        for i in range(n):
            out.append(pc.Edit(f"{t}{i:02d}", t, 0, 1, f"out | {t} {i}", f"edited\n{t} {i}"))
    return out


def sheet(tmp: Path, es: list[pc.Edit] | None = None) -> Path:
    es = edits() if es is None else es
    refs = {e.uid: f"ref | {e.uid}" for e in es}
    p = tmp / "read_sheet.md"
    p.write_text(perturb.read_sheet(es, refs, "A1 no_image seed 1000 (main-pc-x)"), "utf-8")
    return p


def fill(path: Path, answers: dict[int, str]) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    for r in rows:
        r["answer"] = answers.get(int(r["row"]), "yes")
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, d200.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_constants_match_the_perturbation_job() -> None:
    assert d200.TIER == perturb.TIER
    assert d200.READ_ORDER == pc.READ_ORDER
    assert d200.HEADER in perturb.read_sheet([], {}, "x")


def test_blank_then_check_counts_per_type_and_tier(tmp_path: Path) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    assert d200.blank(s, ans) == 34
    text = ans.read_text("utf-8")
    assert "out" not in text and "ref" not in text and "edited" not in text  # no report text
    fill(ans, {1: "no", 2: "Unclear ", 25: "no"})
    res = d200.check(s, ans)
    assert res["n"] == 34 and res["n_per_type"] == {"fp1": 10, "fp2": 10, "fn": 10, "lat": 4}
    assert res["by_type"]["fp1"] == {"yes": 8, "no": 1, "unclear": 1}
    assert res["by_type"]["fn"]["no"] == 1  # row 25 is the 5th fn row
    assert res["by_tier"]["generic"] == {"yes": 10, "no": 0, "unclear": 0}
    assert res["by_tier"]["specific"] == {"yes": 21, "no": 2, "unclear": 1}
    assert res["overall"] == {"yes": 31, "no": 2, "unclear": 1}
    assert res["yes_share"] == pytest.approx(31 / 34)


def test_blank_refuses_to_overwrite(tmp_path: Path) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    d200.blank(s, ans)
    with pytest.raises(FileExistsError):
        d200.blank(s, ans)


@pytest.mark.parametrize(
    "change, msg",
    [
        ({3: ""}, "is not yes / no / unclear"),
        ({3: "maybe"}, "is not yes / no / unclear"),
    ],
)
def test_bad_answers_refused(tmp_path: Path, change: dict[int, str], msg: str) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    d200.blank(s, ans)
    fill(ans, change)
    with pytest.raises(d200.D200Error, match=msg):
        d200.check(s, ans)


def test_answers_for_another_sheet_refused(tmp_path: Path) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    d200.blank(s, ans)
    fill(ans, {})
    s.write_text(s.read_text("utf-8").replace("seed 1000", "seed 2000"), "utf-8")  # sheet changed
    with pytest.raises(d200.D200Error, match="does not match"):
        d200.check(s, ans)


def test_dropped_or_reordered_rows_refused(tmp_path: Path) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    d200.blank(s, ans)
    fill(ans, {})
    lines = ans.read_text("utf-8").splitlines()
    (tmp_path / "short.csv").write_text("\n".join(lines[:-1]) + "\n", "utf-8")
    with pytest.raises(d200.D200Error, match="rows; the sheet has"):
        d200.check(s, tmp_path / "short.csv")
    (tmp_path / "swap.csv").write_text(
        "\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n", "utf-8"
    )
    with pytest.raises(d200.D200Error, match="does not match"):
        d200.check(s, tmp_path / "swap.csv")


def test_sheet_rules(tmp_path: Path) -> None:
    too_many = [pc.Edit(f"u{i}", "fp1", 0, 1, "a", "b") for i in range(11)]
    with pytest.raises(d200.D200Error, match="at most 10"):
        d200.parse_sheet(sheet(tmp_path, too_many).read_text("utf-8"))
    with pytest.raises(d200.D200Error, match="no D-200 table header"):
        d200.parse_sheet("# something else\n")
    with pytest.raises(d200.D200Error, match="no rows"):
        d200.parse_sheet(perturb.read_sheet([], {}, "x"))


def test_cli_check_writes_json_without_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    assert d200.main(["blank", "--sheet", str(s), "--out", str(ans)]) == 0
    assert d200.main(["check", "--sheet", str(s), "--answers", str(ans)]) == 1  # blanks
    assert "D-200 CHECK STOPPED" in capsys.readouterr().err
    fill(ans, {})
    out = tmp_path / "d200_result.json"
    assert d200.main(["check", "--sheet", str(s), "--answers", str(ans), "--out", str(out)]) == 0
    res = json.loads(out.read_text("utf-8"))
    assert res["overall"]["yes"] == 34
    assert "ref |" not in out.read_text("utf-8")
