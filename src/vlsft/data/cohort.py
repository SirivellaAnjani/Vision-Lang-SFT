"""The cohort, the one decode pass and the image hashes (M1 spec §2.2; D-101, B9, B10, B72).

Cohort rule: non-empty findings, non-empty impression and a non-null ``img_frontal`` (the view
comes from the column name, never the free-text ``image`` field). Every frontal is decoded once;
only ``UnidentifiedImageError``, ``OSError`` and ``FileNotFoundError`` exclude a case (D-101).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from PIL import Image, UnidentifiedImageError

from vlsft.data import labels
from vlsft.data.text import is_empty_text, model_input_text

DECODE_ERRORS = (UnidentifiedImageError, OSError, FileNotFoundError)  # D-101
REQUIRED_MODE = "L"  # 8-bit greyscale; anything else raises (spec C7)
REQUIRED_FIELDS = ("findings", "impression", "img_frontal")  # register #5; decided, D-182
VIEWS = "frontal_only"  # register #6; decided, D-251
VIEWS_TWO_VIEW = "frontal_plus_lateral_optional"  # ablation A27 (D-252)
VALID_VIEWS = (VIEWS, VIEWS_TWO_VIEW)


class CohortError(RuntimeError):
    """A frontal breaks a rule that must stop P0 or a run (C7, C9)."""


@dataclass(frozen=True)
class Case:
    uid: int
    findings: str  # model_input_text applied (D-104 item 1)
    impression: str  # model_input_text applied
    impression_published: str  # exactly as in the dataset (for references.jsonl, S10)
    mesh: str
    label_normal: bool
    mesh_stratum: str
    frontal: bytes
    frontal_bytes_sha256: str
    frontal_pixel_sha256: str
    frontal_width: int
    frontal_height: int
    lateral_bytes_sha256: str | None
    lateral_pixel_sha256: str | None
    lateral: bytes | None = None
    lateral_width: int | None = None
    lateral_height: int | None = None

    @property
    def has_lateral(self) -> bool:
        return self.lateral is not None


@dataclass(frozen=True)
class CohortResult:
    cases: list[Case]
    funnel: dict[str, int]
    excluded: list[dict[str, Any]]
    lateral_failures: list[dict[str, Any]]


def _open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()  # force the full decode now, not lazily later
    return img


def pixel_sha256(img: Image.Image) -> str:
    """SHA-256 of ``"{mode}|{width}x{height}|"`` + the decoded pixel bytes (spec C6)."""
    w, h = img.size
    return hashlib.sha256(f"{img.mode}|{w}x{h}|".encode() + img.tobytes()).hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_mode(img: Image.Image, uid: int) -> None:
    if img.mode != REQUIRED_MODE:
        raise CohortError(f"uid {uid}: frontal is mode {img.mode!r}, expected {REQUIRED_MODE!r}")


def build_cohort(rows: Iterable[Mapping[str, Any]]) -> CohortResult:
    """Apply the cohort rule, decode every frontal once, and hash images (P0a)."""
    funnel = {"rows": 0, "both_texts": 0, "with_frontal": 0, "decodable": 0, "with_lateral": 0}
    cases: list[Case] = []
    excluded: list[dict[str, Any]] = []
    lateral_failures: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda x: x["uid"]):
        funnel["rows"] += 1
        uid = int(r["uid"])
        if is_empty_text(r.get("findings")) or is_empty_text(r.get("impression")):
            continue
        funnel["both_texts"] += 1
        frontal = r.get("img_frontal")
        if frontal is None:
            continue
        funnel["with_frontal"] += 1
        try:
            img = _open_image(frontal)
        except DECODE_ERRORS as e:
            excluded.append({"uid": uid, "reason": f"{type(e).__name__}: {e}"})
            continue
        _check_mode(img, uid)
        funnel["decodable"] += 1
        lat_bytes = r.get("img_lateral")
        lat_b_sha = lat_p_sha = None
        lat_payload: bytes | None = None
        lat_w: int | None = None
        lat_h: int | None = None
        if lat_bytes is not None:
            funnel["with_lateral"] += 1
            lat_b_sha = bytes_sha256(lat_bytes)
            try:
                lat_img = _open_image(lat_bytes)
                lat_p_sha = pixel_sha256(lat_img)
                lat_payload = lat_bytes
                lat_w, lat_h = lat_img.size
            except DECODE_ERRORS as e:
                lateral_failures.append({"uid": uid, "reason": f"{type(e).__name__}: {e}"})
        impression = model_input_text(r["impression"])
        cases.append(
            Case(
                uid=uid,
                findings=model_input_text(r["findings"]),
                impression=impression,
                impression_published=r["impression"],
                mesh=r.get("MeSH") or "",
                label_normal=labels.is_normal(impression),
                mesh_stratum=labels.mesh_stratum(impression, r.get("MeSH")),
                frontal=frontal,
                frontal_bytes_sha256=bytes_sha256(frontal),
                frontal_pixel_sha256=pixel_sha256(img),
                frontal_width=img.size[0],
                frontal_height=img.size[1],
                lateral_bytes_sha256=lat_b_sha,
                lateral_pixel_sha256=lat_p_sha,
                lateral=lat_payload,
                lateral_width=lat_w,
                lateral_height=lat_h,
            )
        )
    return CohortResult(cases, funnel, excluded, lateral_failures)


def verify_frontal(data: bytes, bytes_sha: str, pixel_sha: str) -> Image.Image:
    """After the freeze: any load failure or hash mismatch stops the run (D-101 item 2)."""
    if bytes_sha256(data) != bytes_sha:
        raise CohortError("frontal byte hash differs from split.csv")
    try:
        img = _open_image(data)
    except DECODE_ERRORS as e:
        raise CohortError(f"frontal no longer decodes: {e}") from e
    if pixel_sha256(img) != pixel_sha:
        raise CohortError("frontal pixel hash differs from split.csv")
    return img


def verify_lateral(data: bytes, bytes_sha: str, pixel_sha: str) -> Image.Image:
    """Verify a lateral image against its byte and pixel hashes (ablation A27, D-252)."""
    if bytes_sha256(data) != bytes_sha:
        raise CohortError("lateral byte hash differs from expected")
    try:
        img = _open_image(data)
    except DECODE_ERRORS as e:
        raise CohortError(f"lateral no longer decodes: {e}") from e
    if pixel_sha256(img) != pixel_sha:
        raise CohortError("lateral pixel hash differs from expected")
    return img
