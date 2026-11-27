"""D-147 positive control: eligibility string rules, edits and assignment (D-197, D-198, D-212).

Binding text: DLProject ``research/d147_lexicon_choice.md`` §5 (v2.2). This module ports its
reference implementation ``research/tables/d147_pc_rules.py`` (v2.2) unchanged in behaviour;
where the two differ from §5, that is a bug. The lexicon is ``configs/pc_lexicon-v1.yaml``,
loaded through its SHA-256 pin (``analysis.positive_control_lexicon``, §5 item 16).

- ``Rules(lexicon).eligible(output, reference)``: the sites in ``output`` where it agrees with the
  reference, per type: ``fp1`` (specific false positive), ``fp2`` (generic, last-resort tier,
  D-198), ``fn``, ``lat`` (§5 item 4).
- ``Rules.apply(text, type, site)``: one edit (§5 item 8).
- ``assign(rules, cases, rng, rate)``: §5 items 2, 5-7. ``rng`` is a fresh
  ``seeds.stream(cfg, "positive_control", "injection")`` = ``default_rng(SeedSequence(7005,
  spawn_key=(0,)))`` for every (arm, model seed): the same stream on purpose (D-147).
- ``read_sample(assigned, rng)``: the D-200 read, 10 edits per type and tier, drawn with
  ``positive_control`` use 1 (D-212).

Nothing here scores anything (freeze guard).
"""

from __future__ import annotations

import collections
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

I = re.I  # noqa: E741 (as in the reference implementation)
TYPES = ("fp1", "fn", "lat", "fp2")  # pass-2 order; fp2 (generic) last (D-198)
READ_ORDER = ("fp1", "fp2", "fn", "lat")  # the D-200 read: 10 per type and tier
SWAP = {"left": "right", "right": "left", "lul": "rul", "rul": "lul", "lll": "rll", "rll": "lll"}
GOLDEN_PERM_962 = ([350, 506, 5, 461, 44, 163, 242, 55, 804, 152], 1)  # §5 item 16


class LexiconError(ValueError):
    """The lexicon file doesn't match its pin."""


def load_lexicon(repo: Path, pin: Mapping[str, str]) -> dict[str, Any]:
    path = repo / pin["path"]
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != pin["sha256"]:
        raise LexiconError(f"{pin['path']}: sha256 {got} != pinned {pin['sha256']}")
    return yaml.safe_load(data.decode("utf-8"))


def _alt(pats: Sequence[str]) -> str:
    return "(?:" + "|".join(pats) + ")"


@dataclass(frozen=True)
class Site:
    """One edit site. ``key``: observation (fp1/fn/lat); ``s``/``e``: the clause span; ``delete``:
    tokens an FP edit removes; ``sides``: the FN clause's side set; ``a``/``b``: the side token."""

    kind: str
    s: int
    e: int
    key: str | None = None
    delete: tuple[str, ...] = ()
    sides: frozenset[str] = frozenset()
    side: str | None = None
    a: int = -1
    b: int = -1


class Rules:
    """§5 item 4's string rules over one lexicon (compiled once)."""

    def __init__(self, lex: Mapping[str, Any]) -> None:
        self.find = {k: re.compile(r"\b" + _alt(v), I) for k, v in lex["findings"].items()}
        self.unmention = {k: re.compile(r"\b" + _alt(v), I) for k, v in lex["unmention"].items()}

        def cue(name: str) -> re.Pattern[str]:
            return re.compile(r"\b" + _alt(lex[name]) + r"\b", I)

        self.mark = cue("negation_markers")
        self.post = cue("post_negation_markers")
        self.unc = cue("uncertainty_cues")
        self.pseu = cue("pseudo_negations")
        self.term = cue("terminators")
        self.change = cue("change_words")
        self.sev = cue("severity_words")
        self.chronic = cue("chronic_terms")
        self.orlist = re.compile(r"\bor\b|/", I)
        self.list = re.compile(r"\b(?:or|and|nor)\b|/|,", I)
        self.with_ = re.compile(r"\b(?:with|without)\b", I)
        self.fnmod = r"(?:" + _alt(lex["fn_modifiers"]) + r"\s+){0,4}"
        g = lex["generic_normal"]
        self.gen_delete = g["delete"]
        self.gen = re.compile(
            r"\s*" + g["pattern"].replace("{middle}", "|".join(g["middle"])) + r"\s*$", I
        )
        self.cues = [
            (re.compile(r"\s*(?:" + c["cue"] + r")\b", I), c["delete"])
            for c in lex["negation_cues"]
        ]
        lat = lex["laterality"]
        self.side = {s: re.compile(r"\b" + _alt(lat[s]) + r"\b", I) for s in ("left", "right")}
        self.side_any = re.compile(r"\b" + _alt(lat["left"] + lat["right"]) + r"\b", I)
        self.side_bad = re.compile(
            r"\b" + _alt(lat["no_counterpart"] + lat["bilateral"] + lat["skip"]) + r"\b", I
        )

    # ----- text structure -----

    @staticmethod
    def segments(t: str):
        """Clause spans: split at . ; : ! ? (not a '.' between digits); skip leading
        spaces and digits."""
        for m in re.finditer(r"(?:[^.;:!?]|(?<=\d)\.(?=\d))+", t):
            s, e = m.span()
            while s < e and (t[s].isspace() or t[s].isdigit()):
                s += 1
            if s < e:
                yield s, e

    def mentions(self, c: str) -> list[tuple[int, int, str]]:
        out = []
        for k, rx in self.find.items():
            um = self.unmention.get(k)
            for m in rx.finditer(c):
                if um and any(
                    u.start() <= m.start() < u.end() or m.start() <= u.start() < m.end()
                    for u in um.finditer(c)
                ):
                    continue
                out.append((m.start(), m.end(), k))
        return sorted(out)

    def polarity(self, c: str, s: int, e: int, n_mentions: int = 1) -> str:
        """'unc' / 'neg' / 'aff' (§5 item 4; v2.2 post-marker and per-mention 'or' rules)."""
        if self.unc.search(c):
            return "unc"
        for m in self.mark.finditer(c[:s]):
            if not self.term.search(c[m.end() : s]) and not self.pseu.search(c[m.start() : e]):
                return "neg"
        for m in self.post.finditer(c, e):
            if not self.term.search(c[e : m.start()]):
                return "neg" if n_mentions == 1 else "unc"
        return "unc" if self.orlist.search(c) else "aff"

    @staticmethod
    def side_attached(c: str, ms_: int, me_: int, a: int, b: int) -> bool:
        if b <= ms_:
            between = c[b:ms_]
            return len(between.split()) <= 4 and not re.search(
                r"\b(?:with|without|and|but|of|in|at)\b", between, I
            )
        if a >= me_:
            return (
                re.fullmatch(
                    r"\s*(?:\w+\s+)?(?:in|at|of|within|involving)\s+the\s+(?:\w+\s+){0,2}",
                    c[me_:a],
                    I,
                )
                is not None
            )
        return False

    def sides_of(self, c: str) -> frozenset[str]:
        return frozenset(sd for sd, rx in self.side.items() if rx.search(c))

    def analyse(self, t: str) -> dict[str, Any]:
        pols: dict[str, set[str]] = collections.defaultdict(set)
        aff_sides: dict[str, set[frozenset[str]]] = collections.defaultdict(set)
        fp1: list[Site] = []
        fp2: list[Site] = []
        fn: list[Site] = []
        lat_cands: list[Site] = []
        kcount: collections.Counter[str] = collections.Counter()
        for s, e in self.segments(t):
            c = t[s:e]
            ms = self.mentions(c)
            for ms_, me_, k in ms:
                kcount[k] += 1
                p = self.polarity(c, ms_, me_, len(ms))
                pols[k].add(p)
                if p == "aff":
                    aff_sides[k].add(self.sides_of(c))
            if self.gen.match(c) and not ms:
                fp2.append(Site("fp2", s, e, delete=tuple(self.gen_delete)))
            clean = (
                len(ms) == 1
                and not self.list.search(c)
                and not self.unc.search(c)
                and not self.pseu.search(c)
                and not self.chronic.search(c)
            )
            if clean:
                k = ms[0][2]
                p = self.polarity(c, ms[0][0], ms[0][1])
                for rx, d in self.cues:
                    if rx.match(c) and p == "neg" and not self.post.search(c):
                        fp1.append(Site("fp1", s, e, key=k, delete=(d,)))
                        break
                if (
                    p == "aff"
                    and not self.change.search(c)
                    and not self.with_.search(c)
                    and not self.sev.search(c)
                    and re.match(r"\s*" + self.fnmod + self.find[k].pattern, c, I)
                ):
                    fn.append(Site("fn", s, e, key=k, sides=self.sides_of(c)))
                if p == "aff" and not self.change.search(c):
                    for m in self.side_any.finditer(c):
                        if self.side_attached(c, ms[0][0], ms[0][1], m.start(), m.end()):
                            side = "left" if self.side["left"].fullmatch(m.group(0)) else "right"
                            lat_cands.append(
                                Site("lat", s, e, key=k, side=side, a=s + m.start(), b=s + m.end())
                            )
        side_tokens = list(self.side_any.finditer(t))
        lat = (
            lat_cands[0]
            if (len(side_tokens) == 1 and len(lat_cands) == 1 and not self.side_bad.search(t))
            else None
        )
        return {
            "pols": pols,
            "aff_sides": aff_sides,
            "fp1": fp1,
            "fp2": fp2,
            "fn": fn,
            "lat": lat,
            "kcount": kcount,
        }

    def eligible(self, out: str, ref: str) -> dict[str, list[Site]]:
        """Sites in ``out`` where it agrees with ``ref`` (D-147's string rule, §5 item 4)."""
        o, r = self.analyse(out), self.analyse(ref)

        def once(k: str | None) -> bool:
            return o["kcount"][k] == 1

        def no_pos(a: Mapping[str, Any]) -> bool:
            return not any(p & {"aff", "unc"} for p in a["pols"].values())

        fp1 = [
            x
            for x in o["fp1"]
            if r["pols"].get(x.key) == {"neg"} and o["pols"].get(x.key) == {"neg"} and once(x.key)
        ]
        fp2 = o["fp2"] if (len(o["fp2"]) == 1 and r["fp2"] and no_pos(o) and no_pos(r)) else []
        fn = [
            x
            for x in o["fn"]
            if r["pols"].get(x.key) == {"aff"}
            and o["pols"].get(x.key) == {"aff"}
            and x.sides in r["aff_sides"][x.key]
            and once(x.key)
        ]
        ol, rl = o["lat"], r["lat"]
        lat = [ol] if (ol and rl and (ol.key, ol.side) == (rl.key, rl.side)) else []
        return {"fp1": fp1, "fp2": fp2, "fn": fn, "lat": lat}

    # ----- edits (§5 item 8) -----

    @staticmethod
    def _cap(t: str, i: int) -> str:
        return t[:i] + t[i].upper() + t[i + 1 :] if i < len(t) else t

    def _delete(self, t: str, s: int, e: int, dels: Sequence[str]) -> str:
        c = t[s:e]
        for d in dels:
            m = re.search(r"\b" + d + r"\b\s*", c, I)
            if m:
                new = t[: s + m.start()] + t[s + m.end() :]
                return self._cap(new, s + m.start()) if c[m.start()].isupper() else new
        raise ValueError("no deletable cue")

    @staticmethod
    def _insert_no(t: str, s: int, e: int) -> str:
        m = re.match(r"\s*(\S+)", t[s:e])
        assert m is not None
        i = s + m.start(1)
        tok = m.group(1)
        rest = t[i:] if (tok.isupper() and len(tok) > 1) else t[i].lower() + t[i + 1 :]
        return t[:i] + ("No " if t[i].isupper() else "no ") + rest

    @staticmethod
    def _swap(t: str, a: int, b: int) -> str:
        w = t[a:b]
        n = SWAP[w.lower()]
        n = n.upper() if w.isupper() else n.capitalize() if w[0].isupper() else n
        return t[:a] + n + t[b:]

    def apply(self, t: str, site: Site) -> str:
        if site.kind in ("fp1", "fp2"):
            return self._delete(t, site.s, site.e, site.delete)
        if site.kind == "fn":
            return self._insert_no(t, site.s, site.e)
        if site.kind == "lat":
            return self._swap(t, site.a, site.b)
        raise ValueError(f"unknown site kind {site.kind!r}")


@dataclass(frozen=True)
class Edit:
    uid: str
    kind: str  # fp1 / fp2 / fn / lat
    site_index: int
    n_sites: int
    original: str
    edited: str


def quotas(n: int, rate: float) -> tuple[int, dict[str, int]]:
    """§5 item 2: n_inj = ceil(rate N); q = floor(n_inj / 3); remainder to FP, then FN."""
    n_inj = math.ceil(round(rate * n, 9))
    q, rem = divmod(n_inj, 3)
    return n_inj, {"fp1": q + (rem >= 1), "fn": q + (rem >= 2), "lat": q}


def assign(
    rules: Rules, cases: Sequence[tuple[str, str, str]], rng: np.random.Generator, rate: float
) -> tuple[dict[str, Edit], dict[str, Any]]:
    """§5 items 5-7 for one (arm, model seed). ``cases``: (uid, output, reference).

    ``rng`` must be fresh: ``positive_control`` / ``injection`` (the same for every arm and seed).
    Returns uid -> Edit and a summary (n_inj, quotas, pool sizes, achieved counts, shortfall)."""
    uids = [str(c[0]) for c in cases]
    if len(set(uids)) != len(uids):
        raise ValueError("uids must be unique")
    n = len(cases)
    n_inj, quota = quotas(n, rate)
    order = sorted(range(n), key=lambda i: uids[i])
    pi = [order[j] for j in rng.permutation(n)]
    el = {i: rules.eligible(cases[i][1], cases[i][2]) for i in range(n)}
    pool = {t: [i for i in pi if el[i][t]] for t in TYPES}
    got: dict[int, str] = {}

    def take(t: str, k: int) -> int:
        for i in pool[t]:
            if k <= 0:
                break
            if i not in got:
                got[i] = t
                k -= 1
        return k

    for t in ("fp1", "fn", "lat"):  # pass 1: quotas, D-147 order
        take(t, quota[t])
    short = n_inj - len(got)
    for t in TYPES:  # pass 2: shortfall, generic last (D-198)
        short = take(t, short)
    edits: dict[str, Edit] = {}
    for i in sorted(got, key=lambda i: uids[i]):
        t = got[i]
        sites = el[i][t]
        j = int(rng.integers(len(sites))) if len(sites) > 1 else 0
        edits[uids[i]] = Edit(
            uids[i], t, j, len(sites), cases[i][1], rules.apply(cases[i][1], sites[j])
        )
    counts = collections.Counter(e.kind for e in edits.values())
    summary = {
        "n": n,
        "n_inj": n_inj,
        "quota": quota,
        "pools": {t: len(pool[t]) for t in TYPES},
        "achieved": {t: counts.get(t, 0) for t in TYPES},
        "edits": len(edits),
        "dose_shortfall": len(edits) < n_inj,
    }
    return edits, summary


def read_sample(edits: Mapping[str, Edit], rng: np.random.Generator, per: int = 10) -> list[Edit]:
    """D-200 / D-212: up to ``per`` edits per type and tier, in READ_ORDER; each type's edits are
    listed by uid (string) and drawn without replacement from ``positive_control`` use 1. A type
    with fewer edits is read in full."""
    out: list[Edit] = []
    for t in READ_ORDER:
        mine = sorted((e for e in edits.values() if e.kind == t), key=lambda e: e.uid)
        if len(mine) <= per:
            out += mine
        else:
            idx = sorted(int(x) for x in rng.choice(len(mine), size=per, replace=False))
            out += [mine[i] for i in idx]
    return out
