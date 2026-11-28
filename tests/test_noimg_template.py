"""C-1 (D-240 item 3): the frozen no-image input template.

- fast: the golden file loads under its pinned hash; a changed file stops.
- hf_light (laptop + CI): the committed golden equals the one rebuilt from the pinned 3B tokenizer
  and today's ``vlsft.prompts``; real-looking rows pass; a changed system string, a stray image
  token, a wrong findings slot or a Bt difference each fail; the fixed start / end are the
  longest common ids over varied findings.
- train_env (CI): the real processor (``M.load_processor``) and TRL's collator give inputs that
  pass, in ``vlsft.generate`` and ``vlsft.nll``; a changed system string stops both jobs' checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import conftest
from vlsft import noimg_template as NT
from vlsft import prompts as P

FINDINGS = [
    "Heart size normal. Lungs clear.",
    "The heart is normal in size  and   contour",
    "1. No acute disease 2. stable",
    "(stable) cardiomediastinal silhouette)",
    "XXXX XXXX are intact. XXXX",
    "- mild cardiomegaly;",
    "Lungs clear,\n heart ok!",
    "Lungs are clear: no effusion:",
    "  leading spaces then text 3",
    "Ünïcode café opacité.",
    "right lower lobe 4.5 cm",
]


# ----- fast -----


def test_the_golden_file_loads_under_its_pinned_hash() -> None:
    tmpl = NT.load()
    assert len(tmpl.prefix_ids) == 29 and len(tmpl.suffix_ids) == 8
    assert tmpl.prefix_text.endswith("finding: ") and tmpl.suffix_text.startswith("\nimpression:")
    assert P.SYSTEM_TEXT in tmpl.prefix_text  # D-116's constant, byte for byte
    assert NT.golden_input_hash() == {NT.GOLDEN_NAME: NT.GOLDEN_SHA256}


def test_a_changed_golden_file_stops(tmp_path: Path) -> None:
    golden = json.loads(NT.GOLDEN_FILE.read_text("utf-8"))
    golden["prefix_ids"][3] += 1
    bad = tmp_path / "g.json"
    bad.write_text(json.dumps(golden), "utf-8")
    with pytest.raises(NT.TemplateMismatch, match="canonical sha256"):
        NT.read_golden(bad)


def test_the_check_logic_with_a_fake_tokenizer() -> None:
    """The check itself, without transformers: ids built from characters."""
    tmpl = NT.Template("P: ", "\nS", (1, 2), (3, 4), frozenset({99}))

    def tok(text: str, **_kw: Any) -> dict[str, list[int]]:
        body = text[len("P: ") : -len("\nS")]
        return {"input_ids": [1, 2, *(ord(ch) for ch in body), 3, 4]}

    good = tok("P: a b\nS")["input_ids"]
    NT.check_ids(good, findings=" a   b ", tok=tok, tmpl=tmpl, bt_ids=good, case_id=1)
    cases = {
        "fixed start": [7, 2, *good[2:]],
        "fixed end": [*good[:-1], 7],
        "vision token": [*good[:3], 99, *good[3:]],
        "this case's findings": tok("P: a c\nS")["input_ids"],
    }
    for words, ids in cases.items():
        with pytest.raises(NT.TemplateMismatch, match=words):
            NT.check_ids(ids, findings="a b", tok=tok, tmpl=tmpl, bt_ids=None, case_id=1)
    with pytest.raises(NT.TemplateMismatch, match="Bt's input"):
        NT.check_ids(good, findings="a b", tok=tok, tmpl=tmpl, bt_ids=good[:-1], case_id=1)


# ----- hf_light: the pinned 3B tokenizer, no torch -----


@pytest.fixture
def tok3b(hf_assets) -> tuple[Any, str]:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    folder = hf_assets(conftest.QWEN_3B)
    ct = json.loads((folder / "chat_template.json").read_text("utf-8"))["chat_template"]
    return transformers.AutoTokenizer.from_pretrained(str(folder)), ct


def ids_of(tok: Any, ct: str, findings: str) -> list[int]:
    return tok(NT.render_no_image(tok, ct, findings), add_special_tokens=False)["input_ids"]


@pytest.mark.hf_light
def test_the_committed_golden_is_todays_input(hf_assets, tok3b) -> None:
    """Frozen = what the code produced at 1eb037e; any drift in prompts or tokenizer fails."""
    assert NT.asset_golden(hf_assets(conftest.QWEN_3B).parent) == NT.read_golden()
    golden = NT.read_golden()
    tok, ct = tok3b
    ex = golden["example"]
    assert P.model_input_text(ex["findings_raw"]) != ex["findings_raw"]  # the example is normalized
    assert ids_of(tok, ct, ex["findings_raw"]) == ex["input_ids"]


@pytest.mark.hf_light
def test_today_rows_pass_and_the_fixed_ids_are_the_common_ones(tok3b) -> None:
    tok, ct = tok3b
    tmpl = NT.load()
    seqs = []
    for i, f in enumerate(FINDINGS):
        ids = ids_of(tok, ct, f)
        NT.check_ids(ids, findings=f, tok=tok, tmpl=tmpl, bt_ids=ids, case_id=i)
        seqs.append(ids)
    pre = 0
    while all(len(s) > pre for s in seqs) and len({s[pre] for s in seqs}) == 1:
        pre += 1
    suf = 0
    while all(len(s) > suf for s in seqs) and len({s[-1 - suf] for s in seqs}) == 1:
        suf += 1
    assert (tuple(seqs[0][:pre]), tuple(seqs[0][-suf:])) == (tmpl.prefix_ids, tmpl.suffix_ids)


@pytest.mark.hf_light
def test_a_changed_system_string_fails(tok3b, monkeypatch) -> None:
    tok, ct = tok3b
    monkeypatch.setattr(P, "SYSTEM_TEXT", P.SYSTEM_TEXT.replace("minimal", "short"))
    ids = ids_of(tok, ct, FINDINGS[0])
    with pytest.raises(NT.TemplateMismatch, match="fixed start"):
        NT.check_ids(ids, findings=FINDINGS[0], tok=tok, tmpl=NT.load(), bt_ids=None, case_id=1)


@pytest.mark.hf_light
def test_a_stray_image_token_fails(tok3b) -> None:
    tok, ct = tok3b
    row = P.build_row(
        case_id=1,
        findings=FINDINGS[0],
        impression="x",
        condition="no_image",
        arm_has_image=False,
    )
    msgs = NT.trl_messages(row)
    msgs[1]["content"].insert(0, {"type": "image"})  # what an image row would render
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, chat_template=ct
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    with pytest.raises(NT.TemplateMismatch, match="vision token"):
        NT.check_ids(ids, findings=FINDINGS[0], tok=tok, tmpl=NT.load(), bt_ids=None, case_id=1)


@pytest.mark.hf_light
def test_another_case_findings_or_a_bt_difference_fail(tok3b) -> None:
    tok, ct = tok3b
    tmpl = NT.load()
    ids = ids_of(tok, ct, FINDINGS[0])
    with pytest.raises(NT.TemplateMismatch, match="this case's findings"):
        NT.check_ids(ids, findings=FINDINGS[1], tok=tok, tmpl=tmpl, bt_ids=None, case_id=1)
    with pytest.raises(NT.TemplateMismatch, match="Bt's input"):
        bt = ids_of(tok, ct, FINDINGS[1])
        NT.check_ids(ids, findings=FINDINGS[0], tok=tok, tmpl=tmpl, bt_ids=bt, case_id=1)


# ----- train_env: the real processor and TRL's collator (CI, server) -----


def cases_of(texts: list[str]) -> list[Any]:
    return [
        SimpleNamespace(uid=i + 1, findings=f, impression="No acute disease.", frontal=b"")
        for i, f in enumerate(texts)
    ]


@pytest.fixture
def proc3b(hf_assets) -> Any:
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    from vlsft import model as M
    from vlsft.train import load_cfg

    return M.load_processor(hf_assets(conftest.QWEN_3B), load_cfg("A1"))


@pytest.mark.train_env
def test_generation_inputs_pass_and_a_changed_system_string_stops(proc3b, monkeypatch) -> None:
    from vlsft import generate as G
    from vlsft import model as M

    cases = cases_of(FINDINGS)
    check = G.noimg_checker(proc3b, cases)
    for row in M.iter_rows(cases, "A1", "no_image"):
        enc = G.encode(proc3b, row)
        assert tuple(enc["input_ids"][0][:29].tolist()) == NT.load().prefix_ids
        check(row, enc)
    before = M.make_rows(cases[:1], "Bt")[0]
    monkeypatch.setattr(P, "SYSTEM_TEXT", P.SYSTEM_TEXT + ".")
    row = M.make_rows(cases[:1], "A1", "no_image")[0]
    with pytest.raises(NT.TemplateMismatch, match="fixed start"):
        check(row, G.encode(proc3b, row))
    assert before["prompt"][0]["content"] != row["prompt"][0]["content"]


@pytest.mark.train_env
def test_f5_inputs_pass_and_a_stray_image_token_stops(proc3b) -> None:
    import torch

    from vlsft import model as M
    from vlsft import nll

    cases = cases_of(FINDINGS)
    check = nll.noimg_checker(proc3b, cases)
    coll = M.collator(proc3b)
    for row in M.iter_rows(cases, "A1", "no_image"):
        check(row, coll([M.RowDataset([row])[0]]))

    class Spy:
        training = False

        def eval(self):
            return self

        def train(self, _mode=True):
            return self

        def __call__(self, **b):
            return SimpleNamespace(
                logits=torch.zeros(1, b["input_ids"].shape[1], len(proc3b.tokenizer))
            )

    rows = list(M.iter_rows(cases[:2], "A1", "no_image"))
    assert len(nll.per_case_nll(Spy(), proc3b, rows, "cpu", amp=False, check=check)) == 2

    row = rows[0]
    batch = coll([M.RowDataset([row])[0]])
    pad = proc3b.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    k = 30  # inside the findings slot, inside the masked prompt
    batch["input_ids"][0, k] = pad
    with pytest.raises(NT.TemplateMismatch, match="vision token"):
        check(row, batch)


@pytest.mark.train_env
def test_a_no_image_generation_job_checks_and_records_the_template(
    tmp_path, hf_assets, monkeypatch
):
    """gen_job end to end (tiny model, Bt's no_image): done + golden in inputs.sha256; a broken
    golden pin stops the job inside its try, so its STATUS reads failed (never stays running)."""
    torch = pytest.importorskip("torch")
    from vlsft import generate as G
    from vlsft import model as M
    from vlsft import runs
    from vlsft.config import override
    from vlsft.train import load_cfg

    cfg = load_cfg("Bt")
    override(cfg, "generation.max_new_tokens", 3, "tiny CPU test")
    model_dir = hf_assets(conftest.TINY)
    proc = M.load_processor(model_dir, cfg)
    model = M.load_model(model_dir, torch.float32, "cpu").eval()
    (tmp_path / "runs").mkdir()
    stamps = iter(f"20261128-1200{i:02d}" for i in range(10))
    monkeypatch.setattr(runs, "utc_stamp", lambda _now=None: next(stamps))
    kw = {
        "arm": "Bt",
        "seed": 8000,
        "phase": "pilot",
        "model": model,
        "proc": proc,
        "cases": cases_of(FINDINGS[:2]),
        "slice_": "V",
        "condition": "no_image",
        "variant": "noimg-c0",
        "inputs": {"synthetic": "0" * 64},
        "parent_run": None,
        "checkpoint": None,
        "device": "cpu",
    }
    folder, rows = G.gen_job(cfg, tmp_path, **kw)
    assert len(rows) == 2
    assert (folder / "STATUS").read_text("utf-8").strip() == runs.DONE
    assert NT.GOLDEN_NAME in (folder / "inputs.sha256").read_text("utf-8")

    monkeypatch.setattr(NT, "GOLDEN_SHA256", "0" * 64)
    with pytest.raises(NT.TemplateMismatch, match="canonical sha256"):
        G.gen_job(cfg, tmp_path, **kw)
    (bad,) = [f for f in (tmp_path / "runs").iterdir() if f != folder]
    assert (bad / "STATUS").read_text("utf-8").startswith("failed: TemplateMismatch")
