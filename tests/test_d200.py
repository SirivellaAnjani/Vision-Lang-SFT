"""D-200 answer file and check (vlsft.d200; track post-train-eval)."""

from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import pytest

from vlsft import d200, perturb
from vlsft import positive_control as pc

LOW = 1000  # the lowest main seed in these tests
COUNTS = {"fp1": 10, "fp2": 10, "fn": 10, "lat": 4}  # lat: fewer than 10, read in full


def edits(counts: dict[str, int] = COUNTS) -> list[pc.Edit]:
    out = []
    for t in pc.READ_ORDER:
        for i in range(counts.get(t, 0)):
            out.append(pc.Edit(f"{t}{i:02d}", t, 0, 1, f"OUTTXT | {t} {i}", f"EDTXT\n{t} {i}"))
    return out


def sheet(
    tmp: Path,
    es: list[pc.Edit] | None = None,
    *,
    achieved: dict[str, int] | None = None,
    who: tuple[str, str, int] = ("A1", "no_image", LOW),
    read_sheet: bool = True,
) -> Path:
    es = edits() if es is None else es
    refs = {e.uid: f"REFTXT | {e.uid}" for e in es}
    folder = tmp / "main-pc-A1-s1000-d147-x"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "read_sheet.md"
    p.write_bytes(perturb.read_sheet(es, refs, "A1 no_image seed 1000 (main-pc-x)").encode())
    ach = achieved if achieved is not None else {"fp1": 31, "fp2": 25, "fn": 20, "lat": 4}
    summ = {
        "run_id": folder.name,
        "arm": who[0],
        "input_condition": who[1],
        "seed": who[2],
        "checkpoint": "checkpoint-240",
        "achieved": ach,
        "read_sheet": read_sheet,
    }
    (folder / "pc_summary.json").write_text(json.dumps(summ), "utf-8")
    return p


def fill(path: Path, answers: dict[int, str]) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    for r in rows:
        r["answer"] = answers.get(int(r["row"]), "yes")
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, d200.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def made(tmp: Path, answers: dict[int, str] | None = None) -> tuple[Path, Path]:
    s = sheet(tmp)
    ans = tmp / "answers.csv"
    d200.blank(s, ans)
    fill(ans, answers or {})
    return s, ans


def test_constants_match_the_perturbation_job() -> None:
    assert d200.TIER == perturb.TIER
    assert d200.READ_ORDER == pc.READ_ORDER
    assert d200.TYPE_I == perturb.TYPE_I_COMPARATOR
    assert d200.PER_TYPE == inspect.signature(pc.read_sample).parameters["per"].default
    assert d200.HEADER in perturb.read_sheet([], {}, "x")


def test_blank_then_check_counts_per_type_and_tier(tmp_path: Path) -> None:
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    assert d200.blank(s, ans) == 34
    text = ans.read_text("utf-8")
    assert "OUTTXT" not in text and "REFTXT" not in text and "EDTXT" not in text  # no report text
    fill(ans, {1: "no", 2: "Unclear ", 25: "no"})
    res = d200.check(s, ans, lowest_main_seed=LOW)
    assert res["run_id"] == "main-pc-A1-s1000-d147-x" and res["seed"] == LOW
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


@pytest.mark.parametrize("bad", ["", "maybe", "yes!"])
def test_bad_answers_refused(tmp_path: Path, bad: str) -> None:
    s, ans = made(tmp_path, {3: bad})
    with pytest.raises(d200.D200Error, match="is not yes / no / unclear"):
        d200.check(s, ans, lowest_main_seed=LOW)


def test_answers_for_another_or_changed_sheet_refused(tmp_path: Path) -> None:
    s, ans = made(tmp_path)
    s.write_bytes(s.read_bytes().replace(b"seed 1000", b"seed 2000"))
    with pytest.raises(d200.D200Error, match="made for another sheet"):
        d200.check(s, ans, lowest_main_seed=LOW)
    s.write_bytes(s.read_bytes().replace(b"\n", b"\r\n"))  # a Windows copy
    with pytest.raises(d200.D200Error, match="made for another sheet"):
        d200.check(s, ans, lowest_main_seed=LOW)


def test_dropped_or_reordered_rows_refused(tmp_path: Path) -> None:
    s, ans = made(tmp_path)
    lines = ans.read_text("utf-8").splitlines()
    (tmp_path / "short.csv").write_text("\n".join(lines[:-1]) + "\n", "utf-8")
    with pytest.raises(d200.D200Error, match="rows; the sheet has"):
        d200.check(s, tmp_path / "short.csv", lowest_main_seed=LOW)
    swapped = "\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n"
    (tmp_path / "swap.csv").write_text(swapped, "utf-8")
    with pytest.raises(d200.D200Error, match="does not match"):
        d200.check(s, tmp_path / "swap.csv", lowest_main_seed=LOW)


def test_excel_bom_and_crlf_answer_file_accepted(tmp_path: Path) -> None:
    s, ans = made(tmp_path)
    data = ans.read_bytes().replace(b"\n", b"\r\n")
    ans.write_bytes(b"\xef\xbb\xbf" + data)
    assert d200.check(s, ans, lowest_main_seed=LOW)["overall"]["yes"] == 34


def test_extra_or_missing_fields_refused(tmp_path: Path) -> None:
    s, ans = made(tmp_path)
    lines = ans.read_text("utf-8").splitlines()
    (tmp_path / "extra.csv").write_text(
        "\n".join([lines[0], lines[1] + ",free text here", *lines[2:]]) + "\n", "utf-8"
    )
    with pytest.raises(d200.D200Error, match="not exactly 6 fields"):
        d200.check(s, tmp_path / "extra.csv", lowest_main_seed=LOW)
    short = lines[1].rsplit(",", 1)[0]
    (tmp_path / "miss.csv").write_text("\n".join([lines[0], short, *lines[2:]]) + "\n", "utf-8")
    with pytest.raises(d200.D200Error, match="not exactly 6 fields"):
        d200.check(s, tmp_path / "miss.csv", lowest_main_seed=LOW)
    (tmp_path / "cols.csv").write_text("a,b\n1,2\n", "utf-8")
    with pytest.raises(d200.D200Error, match="columns"):
        d200.check(s, tmp_path / "cols.csv", lowest_main_seed=LOW)


def test_tied_to_the_perturbation_run(tmp_path: Path) -> None:
    s = sheet(tmp_path / "a", achieved={"fp1": 31, "fp2": 25, "fn": 20, "lat": 9})
    ans = tmp_path / "a.csv"
    d200.blank(s, ans)
    fill(ans, {})
    with pytest.raises(d200.D200Error, match="4 lat rows in the sheet; the run achieved 9"):
        d200.check(s, ans, lowest_main_seed=LOW)  # 9 lat edits exist, so 9 must be read
    s = sheet(tmp_path / "b", who=("A1", "no_image", 2000))
    with pytest.raises(d200.D200Error, match="lowest main seed 1000"):
        d200.run_summary(s, d200.parse_sheet(s.read_text("utf-8")), LOW)
    s = sheet(tmp_path / "c", who=("Bt", "no_image", LOW))
    with pytest.raises(d200.D200Error, match="A1 no_image"):
        d200.run_summary(s, d200.parse_sheet(s.read_text("utf-8")), LOW)
    s = sheet(tmp_path / "d", read_sheet=False)
    with pytest.raises(d200.D200Error, match="no read sheet"):
        d200.run_summary(s, d200.parse_sheet(s.read_text("utf-8")), LOW)
    one = edits({"fp1": 1})
    s = sheet(tmp_path / "e", one)  # a 1-row sheet against a run that achieved 31 fp1 edits
    with pytest.raises(d200.D200Error, match="1 fp1 rows"):
        d200.run_summary(s, d200.parse_sheet(s.read_text("utf-8")), LOW)
    lone = tmp_path / "lone" / "read_sheet.md"
    lone.parent.mkdir()
    lone.write_text(perturb.read_sheet(one, {"fp100": "r"}, "x"), "utf-8")
    with pytest.raises(d200.D200Error, match=r"no pc_summary.json"):
        d200.run_summary(lone, d200.parse_sheet(lone.read_text("utf-8")), LOW)


def test_sheet_rules() -> None:
    too_many = [pc.Edit(f"u{i}", "fp1", 0, 1, "a", "b") for i in range(11)]
    with pytest.raises(d200.D200Error, match="at most 10"):
        d200.parse_sheet(perturb.read_sheet(too_many, {e.uid: "r" for e in too_many}, "x"))
    with pytest.raises(d200.D200Error, match="no D-200 table header"):
        d200.parse_sheet("# something else\n")
    with pytest.raises(d200.D200Error, match="no rows"):
        d200.parse_sheet(perturb.read_sheet([], {}, "x"))
    good = perturb.read_sheet(
        edits({"fp1": 2, "fn": 1}), {"fp100": "r", "fp101": "r", "fn00": "r"}, "x"
    )
    bad_cases = {
        "| 2 | FP1 |": ("| 1 | FP1 |", "numbered 1..n"),
        "| 3 | FN | specific": ("| 3 | FN | generic", "not a D-200 pair"),
        "| 1 | FP1 | specific | fp100 |": ("| x | FP1 | specific | fp100 |", "not a number"),
    }
    for old, (new, msg) in bad_cases.items():
        with pytest.raises(d200.D200Error, match=msg):
            d200.parse_sheet(good.replace(old, new, 1))
    dup = edits({"fp1": 2})
    dup = [dup[0], pc.Edit(dup[0].uid, "fp1", 0, 1, "c", "d")]
    with pytest.raises(d200.D200Error, match="appears twice"):
        d200.parse_sheet(perturb.read_sheet(dup, {dup[0].uid: "r"}, "x"))
    rev = edits({"fp1": 1, "fn": 1})[::-1]
    with pytest.raises(d200.D200Error, match="read order"):
        d200.parse_sheet(perturb.read_sheet(rev, {e.uid: "r" for e in rev}, "x"))
    lines = good.splitlines()
    lines[-1] = lines[-1][: -len("|  |")] + "| yes |"
    with pytest.raises(d200.D200Error, match="answer typed into the sheet"):
        d200.parse_sheet("\n".join(lines) + "\n")
    short = good.replace(" |  |\n", "\n", 1)
    with pytest.raises(d200.D200Error, match="cells, not 8"):
        d200.parse_sheet(short)


def test_odd_line_breaks_in_report_text_keep_one_row() -> None:
    weird = "a\rb\u2028c\x85d\x0ce\x1cf\x1dg\x1eh\r\ni"
    es = [pc.Edit("u1", "fp1", 0, 1, weird, weird), pc.Edit("u2", "fn", 0, 1, "x\\", "y |")]
    text = perturb.read_sheet(es, {"u1": weird, "u2": "z\\"}, "x")
    rows = d200.parse_sheet(text)
    assert [(r.row, r.kind, r.uid) for r in rows] == [(1, "fp1", "u1"), (2, "fn", "u2")]


def test_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import vlsft.train

    class Cfg:
        def get(self, key: str) -> list[int]:
            assert key == "seeds.main"
            return [3000, LOW, 5000]

    monkeypatch.setattr(vlsft.train, "load_cfg", lambda _arm: Cfg())
    s = sheet(tmp_path)
    ans = tmp_path / "answers.csv"
    assert d200.main(["blank", "--sheet", str(s), "--out", str(ans)]) == 0
    assert d200.main(["check", "--sheet", str(s), "--answers", str(ans)]) == 1  # blanks
    assert "D-200 CHECK STOPPED" in capsys.readouterr().err
    fill(ans, {})
    out = tmp_path / "d200_result.json"
    assert d200.main(["check", "--sheet", str(s), "--answers", str(ans), "--out", str(out)]) == 0
    assert "D-200 read OK: main-pc-A1-s1000-d147-x" in capsys.readouterr().out
    text = out.read_text("utf-8")
    assert json.loads(text)["overall"]["yes"] == 34
    assert "REFTXT" not in text and "OUTTXT" not in text and "EDTXT" not in text
    # an existing --out: stopped before "OK" is printed, nothing overwritten
    assert d200.main(["check", "--sheet", str(s), "--answers", str(ans), "--out", str(out)]) == 1
    cap = capsys.readouterr()
    assert "D-200 CHECK STOPPED" in cap.err and "read OK" not in cap.out
    assert d200.main(["check", "--sheet", str(tmp_path), "--answers", str(ans)]) == 1  # a folder
