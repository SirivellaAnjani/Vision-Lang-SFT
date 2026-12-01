"""Near-duplicate image audit (M1 spec §2.6; D-105, D-174 §4.9, §4.10).

Every frontal becomes a 64x64 greyscale array (``convert("L")`` then ``resize((64, 64), BOX)``,
squashed: aspect not kept). The NCC of every pair is one matrix product of zero-mean, unit-norm
float64 vectors. Pairs at rho ≥ 0.98 are the candidate list. pHash Hamming counts (ImageHash's
``phash``) are reported only. Nothing here groups cases (D-037).
"""

from __future__ import annotations

import base64
import csv
import html
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 64
NCC_THRESHOLD = 0.98
PHASH_MAX_HAMMING = 4
HANDLOOK_EXTRA_TOP = 20
ALARM_SHARE = 0.05  # "a judgement value, not researched" (D-105)
RESIZE_RULE = "convert_L_then_box_squash"  # D-174 §4.9 (config name)
DONOR_RULE = "candidate_list_whatever_verdict"  # D-174 §4.10 (config name)
VERDICTS = ("same_acquisition", "different", "unsure")
PAIR_FIELDS = ("uid_a", "uid_b", "ncc", "phash_distance", "candidate", "verdict")
MAX_SHEET_PAIRS = 2000  # above this the hand-look is impossible: stop for the user (S4 m-10)
VERDICT_HEADER = "# pairs_sha256="  # ties a verdict file to one P0a pair list (S4 m-5)


class NearDupError(RuntimeError):
    """The verdict file is missing or doesn't match the candidate list."""


def thumb(img: Image.Image, size: int = SIZE) -> np.ndarray:
    """One 64x64 uint8 greyscale array (D-105; squash per D-174 §4.9)."""
    return np.asarray(img.convert("L").resize((size, size), Image.Resampling.BOX), dtype=np.uint8)


def thumbs(images: Sequence[Image.Image]) -> np.ndarray:
    """N x 4096 uint8 matrix, one row per image, in the given order."""
    return np.stack([thumb(im).reshape(-1) for im in images])


def ncc_matrix(arrays: np.ndarray) -> np.ndarray:
    """Pairwise normalised cross-correlation (Pearson rho) in float64; constant rows give 0."""
    x = arrays.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
    return x @ x.T


def phash_bits(images: Sequence[Image.Image]) -> np.ndarray:
    """ImageHash ``phash`` (64 bits, defaults) per image, as an N x 64 bool matrix."""
    import imagehash

    return np.stack([np.asarray(imagehash.phash(im).hash, dtype=bool).reshape(-1) for im in images])


def phash_distance(bits: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between 64-bit pHash rows (packed to uint64; N x N memory)."""
    packed = np.packbits(bits.astype(np.uint8), axis=1).view(">u8").reshape(-1)
    return np.bitwise_count(packed[:, None] ^ packed[None, :]).astype(np.int64)


@dataclass(frozen=True)
class Audit:
    uids: list[int]
    pairs: list[dict[str, object]]  # candidates + the top extras below the threshold
    max_ncc: dict[int, float]
    phash_le_max: int  # number of pairs at pHash Hamming <= 4 (reported only)
    flagged_share: float  # share of images in at least one candidate pair
    alarm: bool  # flagged_share > ALARM_SHARE: don't apply the list to donors (D-105)


def audit(
    uids: Sequence[int],
    arrays: np.ndarray,
    phash: np.ndarray | None,
    threshold: float = NCC_THRESHOLD,
    extra_top: int = HANDLOOK_EXTRA_TOP,
    phash_max: int = PHASH_MAX_HAMMING,
) -> Audit:
    """Run D-105 items 1-5 on precomputed arrays (and pHash bits, if given)."""
    order = np.argsort(np.asarray(uids))
    u = [int(uids[i]) for i in order]
    ncc = ncc_matrix(arrays[order])
    n = len(u)
    iu, ju = np.triu_indices(n, k=1)
    vals = ncc[iu, ju]
    dist = phash_distance(phash[order]) if phash is not None else None
    cand = vals >= threshold
    below = np.where(~cand)[0]
    top_below = below[np.argsort(-vals[below], kind="stable")[:extra_top]]
    chosen = np.concatenate([np.where(cand)[0], top_below])
    pairs = []
    for k in sorted(chosen.tolist(), key=lambda k: (-vals[k], u[iu[k]], u[ju[k]])):
        i, j = iu[k], ju[k]
        pairs.append(
            {
                "uid_a": u[i],
                "uid_b": u[j],
                "ncc": float(vals[k]),
                "phash_distance": int(dist[i, j]) if dist is not None else -1,
                "candidate": bool(cand[k]),
                "verdict": "",
            }
        )
    np.fill_diagonal(ncc, -np.inf)
    max_ncc = {u[i]: float(ncc[i].max()) if n > 1 else float("nan") for i in range(n)}
    flagged = {p["uid_a"] for p in pairs if p["candidate"]} | {
        p["uid_b"] for p in pairs if p["candidate"]
    }
    phash_le = int((dist[iu, ju] <= phash_max).sum()) if dist is not None else -1
    share = len(flagged) / n if n else 0.0
    return Audit(u, pairs, max_ncc, phash_le, share, share > ALARM_SHARE)


def write_pairs(path: Path, pairs: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS, lineterminator="\n")
        w.writeheader()
        for p in pairs:
            w.writerow({k: p[k] for k in PAIR_FIELDS})


def read_pairs(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as f:
        out = []
        for r in csv.DictReader(f):
            out.append(
                {
                    "uid_a": int(r["uid_a"]),
                    "uid_b": int(r["uid_b"]),
                    "ncc": float(r["ncc"]),
                    "phash_distance": int(r["phash_distance"]),
                    "candidate": r["candidate"] in ("True", "1", "true"),
                    "verdict": r.get("verdict", ""),
                }
            )
        return out


def apply_verdicts(
    pairs: Sequence[Mapping[str, object]], verdict_file: Path, pairs_sha256: str
) -> list[dict[str, object]]:
    """Attach the team's hand-look verdicts. Every listed pair needs one (D-105 item 5).

    The file's first line is ``# pairs_sha256=<hash of P0a's near_dup_pairs.csv>``, so a verdict
    file made for another P0a run is refused; a verdict for a pair not on the list is refused.
    """
    if not verdict_file.is_file():
        raise NearDupError(f"verdict file {verdict_file} is missing; P0b can't run (D-105 item 6)")
    verdicts: dict[tuple[int, int], str] = {}
    with verdict_file.open(encoding="utf-8", newline="") as f:
        first = f.readline().strip()
        if first != VERDICT_HEADER + pairs_sha256:
            raise NearDupError(
                f"{verdict_file.name} was made for another pair list: its first line must be "
                f"{VERDICT_HEADER}{pairs_sha256}"
            )
        for r in csv.DictReader(f):
            v = r["verdict"].strip()
            if v not in VERDICTS:
                raise NearDupError(f"verdict {v!r} for {r['uid_a']}-{r['uid_b']} not in {VERDICTS}")
            a, b = sorted((int(r["uid_a"]), int(r["uid_b"])))
            verdicts[(a, b)] = v
    listed = {(int(p["uid_a"]), int(p["uid_b"])) for p in pairs}  # type: ignore[call-overload]
    unknown = sorted(set(verdicts) - listed)
    if unknown:
        raise NearDupError(f"verdicts for {len(unknown)} pairs not on the list, e.g. {unknown[:3]}")
    out = []
    missing = []
    for p in pairs:
        key = (int(p["uid_a"]), int(p["uid_b"]))  # type: ignore[call-overload]
        if key not in verdicts:
            missing.append(key)
        out.append({**p, "verdict": verdicts.get(key, "")})
    if missing:
        raise NearDupError(f"no verdict for {len(missing)} listed pairs, e.g. {missing[:3]}")
    return out


def donor_barred_pairs(pairs: Sequence[Mapping[str, object]], alarm: bool) -> set[tuple[int, int]]:
    """Pairs barred by D-039's soft rule: every candidate, whatever its verdict (D-174 §4.10).

    If D-105's alarm fired, the list is not applied to donors (empty set).
    """
    if alarm:
        return set()
    return {
        (min(int(p["uid_a"]), int(p["uid_b"])), max(int(p["uid_a"]), int(p["uid_b"])))
        for p in pairs
        if p["candidate"]
    }  # type: ignore[call-overload]


def _data_uri(img: Image.Image, px: int = 256) -> str:
    im = img.convert("L")
    im.thumbnail((px, px))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def write_sheet(
    path: Path, pairs: Sequence[Mapping[str, object]], images: Mapping[int, Image.Image]
) -> None:
    """The hand-look sheet: thumbnails side by side, uids, rho, pHash distance, a verdict blank."""
    if len(pairs) > MAX_SHEET_PAIRS:
        raise NearDupError(
            f"{len(pairs)} pairs to hand-look (> {MAX_SHEET_PAIRS}): the measure may be reacting "
            "to anatomy (D-105). Stop and ask the user before writing the sheet."
        )
    rows = []
    for p in pairs:
        a, b = int(p["uid_a"]), int(p["uid_b"])  # type: ignore[call-overload]
        rows.append(
            "<tr><td>{a}<br><img src='{ia}'></td><td>{b}<br><img src='{ib}'></td>"
            "<td>rho = {ncc:.4f}<br>pHash {ph}<br>{kind}</td>"
            "<td>verdict: ________</td></tr>".format(
                a=a,
                b=b,
                ia=_data_uri(images[a]),
                ib=_data_uri(images[b]),
                ncc=p["ncc"],
                ph=p["phash_distance"],
                kind="candidate (rho ≥ 0.98)" if p["candidate"] else "top pair below 0.98",
            )
        )
    body = (
        "<html><head><meta charset='utf-8'><title>D-105 near-duplicate hand-look</title></head>"
        "<body><p>Check for identical or near-identical acquisitions, not diagnoses (D-105). "
        "Record one verdict per pair: " + html.escape(", ".join(VERDICTS)) + ".</p>"
        "<table border='1'>" + "".join(rows) + "</table></body></html>"
    )
    path.write_text(body, encoding="utf-8", newline="\n")


def summary(a: Audit, threshold: float, alarm_share: float = ALARM_SHARE) -> dict[str, object]:
    """``near_dup_summary.json``: what the post-P8 donor maps need (S4 MJ-2; the D-105 alarm)."""
    return {
        "threshold": threshold,
        "n_images": len(a.uids),
        "n_candidates": sum(1 for p in a.pairs if p["candidate"]),
        "n_listed": len(a.pairs),
        "flagged_share": a.flagged_share,
        "alarm_share": alarm_share,
        "alarm": a.alarm,
        "phash_le_max": a.phash_le_max,
    }
