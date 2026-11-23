"""Synthetic Open-i-like rows and parquet shards for M1 tests (D-143 P-6: no real data on laptops).

Columns follow ``research/01_dataset.md`` §1. Images are tiny greyscale JPEGs or PNGs.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

COLUMNS = (
    "uid",
    "MeSH",
    "Problems",
    "image",
    "indication",
    "comparison",
    "findings",
    "impression",
    "img_frontal",
    "img_lateral",
)


def picture(seed: int, size: tuple[int, int] = (40, 32)) -> np.ndarray:
    """A deterministic greyscale picture (H x W uint8) with some structure."""
    rng = np.random.default_rng(seed)
    w, h = size
    base = np.linspace(0, 255, w, dtype=np.float64)[None, :] * np.ones((h, 1))
    noise = rng.integers(0, 60, size=(h, w))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def encode(arr: np.ndarray, fmt: str = "JPEG", **kw: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format=fmt, **kw)
    return buf.getvalue()


def png16() -> bytes:
    arr = (np.arange(32 * 40, dtype=np.uint16).reshape(32, 40) * 40).astype(np.uint16)
    buf = io.BytesIO()
    Image.frombytes("I;16", (40, 32), arr.astype("<u2").tobytes()).save(buf, format="PNG")
    return buf.getvalue()


def row(uid: int, findings: str | None, impression: str | None, **kw: Any) -> dict[str, Any]:
    r = {
        "uid": uid,
        "MeSH": "normal",
        "Problems": "normal",
        "image": "Xray Chest PA and Lateral",
        "indication": "XXXX-year-old male, chest pain.",
        "comparison": "None.",
        "findings": findings,
        "impression": impression,
        "img_frontal": encode(picture(uid)),
        "img_lateral": encode(picture(10_000 + uid)),
    }
    r.update(kw)
    return r


def edge_rows() -> list[dict[str, Any]]:
    """Rows covering the cohort, decode and grouping edge cases."""
    same_pixels = picture(500)
    rows = [
        row(1, "Heart size normal. Lungs clear.", "No acute disease."),
        row(2, "Heart size normal.  Lungs clear!", "No acute cardiopulmonary abnormality."),
        row(3, None, "Impression only report."),  # no findings: out
        row(4, "Findings only.", "   "),  # empty impression: out
        row(5, "Small left effusion.", "Left effusion.", img_frontal=None),  # no frontal: out
        row(
            6, "Cardiomegaly.", "Cardiomegaly.", img_frontal=b"\xff\xd8\xff corrupt"
        ),  # decode fail
        row(7, "Mild edema.", "Edema.", img_frontal=encode(same_pixels)),
        row(8, "Different text.", "Different.", img_frontal=encode(same_pixels)),  # same bytes
        row(9, "Other text again.", "Other.", img_frontal=encode(same_pixels, "PNG")),  # same px
        row(10, "No XXXX of effusion.", "No acute disease.", MeSH="Calcified Granuloma/lung"),
        row(11, "IMPRESSION: embedded header.", "Nodule.", MeSH="No Indexing"),
        row(12, "Indication: should never reach a prompt.", "Normal chest x-XXXX."),
    ]
    return rows


def write_shards(rows: list[dict[str, Any]], folder: Path, n_shards: int = 2) -> dict[str, str]:
    """Write rows as parquet shards under ``folder/data``; return {relative path: sha256}."""
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    out: dict[str, str] = {}
    (folder / "data").mkdir(parents=True, exist_ok=True)
    chunks = [rows[i::n_shards] for i in range(n_shards)]
    for k, chunk in enumerate(chunks):
        table = pa.table({c: [r[c] for r in chunk] for c in COLUMNS})
        rel = f"data/train-{k:05d}-of-{n_shards:05d}.parquet"
        pq.write_table(table, folder / rel)
        out[rel] = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
    return out
