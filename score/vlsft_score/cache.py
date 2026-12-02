"""Read-through pair cache (M5 spec §3.5; D-104 as amended by D-172 R5; I-C2).

- Key: SHA-256 of the exact scored strings (``scored_strings``, R5), or of (strings, form)
  (``form_label``, D-104's literal key). Both are supported by ``scoring.cache.key``.
- Value: every per-pair or per-text metric value, the judge text(s), the RadGraph annotations and
  the CheXbert labels.
- Read-through: a job reads earlier jobs' ``pair_cache.jsonl`` files (``--cache-from``), scores
  only new keys, and writes only its new entries to its own file (fail-if-exists).
- Fingerprint: each file starts with a header holding the hash of every setting that can change a
  cached value. A file with another fingerprint or key rule is refused (T-CACHE-7). Parse settings
  are not hashed directly, but ``judge_with_rerun`` stores 2 texts on a parse failure vs 1 on pass,
  so changing ``parse_rule``/``none_pattern`` (or an optional metric's cached value) bumps
  ``SCORING_CODE_VERSION`` (D-283) to keep ``I-C2`` lineages cleanly separated.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft.frozen import sha256_file

CACHE_FORMAT = 1
KEY_RULES = ("scored_strings", "form_label")


class CacheError(RuntimeError):
    """A cache file can't be used by this job."""


class CacheConflictError(CacheError):
    """I-C2: one key with two different values."""


def jsonable(value: Any) -> Any:
    """A JSON-safe copy: NaN becomes None (missing), tuples become lists."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def canonical(value: Any) -> str:
    return json.dumps(jsonable(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(settings: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(settings).encode("utf-8")).hexdigest()


def key_for(reference: str, output: str, form: str, rule: str) -> str:
    if rule not in KEY_RULES:
        raise ValueError(f"unknown cache key rule {rule!r}; known {KEY_RULES}")
    payload = [reference, output] if rule == "scored_strings" else [reference, output, form]
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def _read(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    header: dict[str, Any] | None = None
    entries: dict[str, Any] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if header is None:
                if "header" not in obj:
                    raise CacheError(f"{path}: first line is not a cache header")
                header = obj["header"]
                continue
            key = obj["key"]
            if key in entries:
                raise CacheError(f"{path}:{lineno}: key {key[:12]}... appears twice")
            entries[key] = obj["value"]
    if header is None:
        raise CacheError(f"{path}: empty cache file")
    return header, entries


class PairCache:
    def __init__(self, fingerprint: str, key_rule: str) -> None:
        if key_rule not in KEY_RULES:
            raise ValueError(f"unknown cache key rule {key_rule!r}; known {KEY_RULES}")
        self.fingerprint = fingerprint
        self.key_rule = key_rule
        self.old: dict[str, Any] = {}
        self.new: dict[str, Any] = {}
        self.forms: dict[str, set[str]] = {}
        self.sources: list[tuple[Path, str]] = []

    def key(self, reference: str, output: str, form: str) -> str:
        k = key_for(reference, output, form, self.key_rule)
        self.forms.setdefault(k, set()).add(form)
        return k

    def _check_header(self, path: Path, header: Mapping[str, Any]) -> None:
        if header.get("cache_format") != CACHE_FORMAT:
            raise CacheError(f"{path}: cache format {header.get('cache_format')!r}")
        if header.get("fingerprint") != self.fingerprint:
            raise CacheError(f"{path}: fingerprint differs from this job's; refused (T-CACHE-7)")
        if header.get("key_rule") != self.key_rule:
            raise CacheError(f"{path}: key rule {header.get('key_rule')!r} != {self.key_rule!r}")

    def read_from(self, paths: Iterable[Path]) -> list[tuple[Path, str]]:
        """Load earlier jobs' entries; return (path, SHA-256) per file for the manifest."""
        read = []
        for path in paths:
            path = Path(path)
            digest = sha256_file(path)
            header, entries = _read(path)
            self._check_header(path, header)
            for k, v in entries.items():
                if k in self.old and canonical(self.old[k]) != canonical(v):
                    raise CacheConflictError(f"I-C2: key {k[:12]}... differs between caches read")
                self.old[k] = v
            read.append((path, digest))
        self.sources.extend(read)
        return read

    def get(self, key: str) -> Any | None:
        if key in self.new:
            return self.new[key]
        return self.old.get(key)

    def is_reused(self, key: str) -> bool:
        return key in self.old

    def put(self, key: str, value: Any) -> None:
        if key in self.old or key in self.new:
            raise CacheError(f"key {key[:12]}... is already cached; cache entries are never edited")
        self.new[key] = json.loads(canonical(value))

    def write_new(self, path: Path) -> int:
        """Write the header and this job's new entries only (fail-if-exists, atomic publish).

        Writes to a sibling temp file before renaming so concurrent jobs' ``_other_caches``
        scans never see a half-written ``pair_cache.jsonl``.
        """
        target = Path(path)
        if target.exists():
            raise FileExistsError(target)
        header = {
            "cache_format": CACHE_FORMAT,
            "fingerprint": self.fingerprint,
            "key_rule": self.key_rule,
        }
        tmp_name = f".{target.name}.tmp-{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"
        tmp = target.with_name(tmp_name)
        try:
            with tmp.open("x", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"header": header}, sort_keys=True) + "\n")
                for k in sorted(self.new):
                    fh.write(canonical({"key": k, "value": self.new[k]}) + "\n")
                fh.flush()
            if target.exists():
                raise FileExistsError(target)
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return len(self.new)

    def check_ic2(self, paths: Sequence[Path], *, skip_other_fingerprints: bool = False) -> None:
        """I-C2 at the end of a job: keys this job also finds in other caches must agree.

        ``score.py`` passes every other score job's cache in ``runs/``, including jobs that ran
        at the same time; caches of another lineage (fingerprint or key rule) are skipped there.
        """
        mine = {**self.old, **self.new}
        for path in paths:
            header, entries = _read(Path(path))
            if skip_other_fingerprints and (
                header.get("fingerprint") != self.fingerprint
                or header.get("key_rule") != self.key_rule
            ):
                continue
            self._check_header(Path(path), header)
            bad = [
                k for k, v in entries.items() if k in mine and canonical(mine[k]) != canonical(v)
            ]
            if bad:
                raise CacheConflictError(
                    f"I-C2: {len(bad)} key(s) differ from {path} (first {bad[0][:12]}...)"
                )
