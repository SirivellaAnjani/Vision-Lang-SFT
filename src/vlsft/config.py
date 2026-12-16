"""Config loader and status validator (M0 spec §2.1; plan §7.1; D-029, D-030, D-094, D-158).

A config is a base YAML (shared keys) plus one arm YAML (arm-specific keys only). A research key is
a *labelled leaf*: a mapping with the labels below. Coding keys are plain values.

    seeds:
      split: {value: 42, status: decided, decision: D-089, source: "...", proposed_by: ours,
              decides: user, needed_by: P0}

Rules:
- A run without ``pilot=True`` refuses when it reads a key that is not ``spec``/``decided`` (C3 as
  amended by D-262, 2026-11-30: keys a job never reads, e.g. scoring keys in training, don't block).
- ``pilot=True`` starts, and the caller prints :func:`pilot_banner` and writes placeholders (C4).
- A ``???`` value raises when read, even in the pilot (C5, D-158).
- ``requires_decided`` refuses while a listed key is non-final, even in the pilot (C6, D-094).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MISSING = "???"
FINAL_STATUSES = frozenset({"spec", "decided"})
STATUSES = frozenset({"spec", "decided", "candidate", "open", "pending"})
REQUIRED_LABELS = frozenset({"value", "status", "source", "proposed_by", "decides", "needed_by"})
OPTIONAL_LABELS = frozenset({"decision", "note"})
DECISION_RE = re.compile(r"^D-\d{3}$")
STAGES = ("pilot", "fixes", "main", "run2", "ablation")
PILOT_STAGES = frozenset({"pilot", "fixes"})

# D-070 names the per-arm LoRA LR, the merger LR and merger freezing; the rest describe the arm
# (spec §3 "Arm-specific keys"). An arm file may set only these.
ARM_SPECIFIC_KEYS = frozenset(
    {
        "arm.label",
        "arm.input_conditions",
        "optim.lr",
        "merger.lr",
        "merger.train",
        "passes.medoid",
    }
)

# Ablation-only switches and their only allowed value outside run.stage == "ablation" (C9, C13;
# D-052, D-251/D-252; considerations A26, B66).
ABLATION_ONLY_DEFAULTS: Mapping[str, Any] = {
    "lora.use_dora": False,
    "prompt.include_indication": False,
    "adapter.family": "lora",
    "data.views": "frontal_only",
}

# The run ID is never part of the hashed config (C11; D-144).
EXCLUDED_FROM_HASH = frozenset({"run.id"})


class ConfigError(ValueError):
    """A config file breaks a rule of the spec. The message names the key."""


class MissingValueError(ConfigError):
    """A key whose value is ``???`` was read (C5)."""


class NotFinalError(ConfigError):
    """A step needs a key to be ``spec``/``decided`` and it isn't (C3, C6)."""


@dataclass(frozen=True)
class Leaf:
    """One labelled research value."""

    key: str
    value: Any
    status: str
    source: str
    proposed_by: str
    decides: str
    needed_by: str
    decision: str | None = None
    note: str | None = None

    @property
    def is_missing(self) -> bool:
        return self.value == MISSING

    @property
    def is_final(self) -> bool:
        return self.status in FINAL_STATUSES and not self.is_missing

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "value": self.value,
            "status": self.status,
            "source": self.source,
            "proposed_by": self.proposed_by,
            "decides": self.decides,
            "needed_by": self.needed_by,
        }
        if self.decision is not None:
            out["decision"] = self.decision
        if self.note is not None:
            out["note"] = self.note
        return out


def _is_labelled(node: Any) -> bool:
    return isinstance(node, Mapping) and ("status" in node or "value" in node)


def _make_leaf(key: str, node: Mapping[str, Any]) -> Leaf:
    labels = set(node)
    missing = REQUIRED_LABELS - labels
    unknown = labels - REQUIRED_LABELS - OPTIONAL_LABELS
    if missing:
        raise ConfigError(f"{key}: missing labels {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{key}: unknown labels {sorted(unknown)}")
    status = node["status"]
    if status not in STATUSES:
        raise ConfigError(f"{key}: unknown status {status!r}; allowed {sorted(STATUSES)}")
    decision = node.get("decision")
    if status == "decided":
        if not isinstance(decision, str) or not DECISION_RE.match(decision):
            raise ConfigError(f"{key}: status 'decided' needs decision: D-### (got {decision!r})")
        if node["value"] == MISSING:
            raise ConfigError(f"{key}: a 'decided' key can't be {MISSING}")
    if status == "spec" and node["value"] == MISSING:
        raise ConfigError(f"{key}: a 'spec' key can't be {MISSING}")
    for label in ("source", "proposed_by", "decides", "needed_by"):
        if not isinstance(node[label], str) or not node[label].strip():
            raise ConfigError(f"{key}: label {label!r} must be a non-empty string")
    return Leaf(
        key=key,
        value=node["value"],
        status=status,
        source=node["source"],
        proposed_by=node["proposed_by"],
        decides=node["decides"],
        needed_by=node["needed_by"],
        decision=decision,
        note=node.get("note"),
    )


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings to dotted keys; labelled leaves become :class:`Leaf`."""
    if not isinstance(node, Mapping):
        raise ConfigError(f"{prefix or '<root>'}: expected a mapping")
    out: dict[str, Any] = {}
    for name in sorted(node):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ConfigError(f"{prefix}: bad key name {name!r}")
        key = f"{prefix}.{name}" if prefix else name
        child = node[name]
        if _is_labelled(child):
            out[key] = _make_leaf(key, child)
        elif isinstance(child, Mapping):
            if not child:
                raise ConfigError(f"{key}: empty section")
            out.update(_flatten(child, key))
        else:
            out[key] = child
    return out


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that raises on duplicate keys and reads ``1e-5`` as a float (review M-4).

    PyYAML follows YAML 1.1: a duplicate key silently keeps the last value, and ``2e-4`` (no dot)
    is read as a string.
    """


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise ConfigError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
_StrictLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*)(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        data = yaml.load(fh, Loader=_StrictLoader)
    if data is None:
        raise ConfigError(f"{path}: empty file")
    return data


@dataclass
class Config:
    """A resolved config. Read keys with :meth:`get`; every read is recorded (C10)."""

    entries: dict[str, Any]
    pilot: bool
    keys_read: set[str] = field(default_factory=set)
    seed_uses: dict[str, set[str]] = field(default_factory=dict)

    def get(self, key: str) -> Any:
        """The value of ``key``; the read is recorded for D-094's re-run rule (C10).

        Outside the pilot, reading a key that isn't ``spec``/``decided`` refuses (D-262: a
        non-pilot job refuses on every non-final key it *reads*, not on keys it never reads).
        """
        value = self.peek(key)
        if not self.pilot:
            leaf = self.leaf(key)
            if leaf is not None and not leaf.is_final:
                raise NotFinalError(
                    f"{key} is {leaf.status}, not decided; a non-pilot run can't read it (D-262). "
                    f"Needed by {leaf.needed_by}. Source: {leaf.source}"
                )
        self.keys_read.add(key)
        return value

    def peek(self, key: str) -> Any:
        """Like :meth:`get` but not recorded (for the manifest's own bookkeeping).

        Returns a copy, so a caller can't change the config after its hash is taken (review m-6).
        """
        if key not in self.entries:
            raise KeyError(f"config has no key {key!r}")
        entry = self.entries[key]
        if isinstance(entry, Leaf):
            if entry.is_missing:
                raise MissingValueError(
                    f"{key} is {MISSING} (missing; needed by {entry.needed_by}). "
                    f"Source: {entry.source}"
                )
            return copy.deepcopy(entry.value)
        return copy.deepcopy(entry)

    def leaf(self, key: str) -> Leaf | None:
        entry = self.entries.get(key)
        return entry if isinstance(entry, Leaf) else None

    def leaves(self) -> list[Leaf]:
        return [e for _, e in sorted(self.entries.items()) if isinstance(e, Leaf)]

    def placeholders(self) -> list[Leaf]:
        """Every research key that isn't final, including missing ones (C4, C5)."""
        return [leaf for leaf in self.leaves() if not leaf.is_final]

    def to_nested(self) -> dict[str, Any]:
        """The resolved config as nested mappings, labels kept (for ``config.resolved.yaml``)."""
        out: dict[str, Any] = {}
        for key, entry in sorted(self.entries.items()):
            node = out
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = entry.as_dict() if isinstance(entry, Leaf) else entry
        return out

    def canonical_json(self) -> str:
        """Sorted-key JSON of the resolved config, without the run ID (C11)."""
        flat = {
            k: (e.as_dict() if isinstance(e, Leaf) else e)
            for k, e in sorted(self.entries.items())
            if k not in EXCLUDED_FROM_HASH
        }
        return json.dumps(flat, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def cfg_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def cfg6(self) -> str:
        return self.cfg_hash()[:6]


def load_config(base_path: Path | str, arm_path: Path | str, *, stage: str, pilot: bool) -> Config:
    """Load base + arm YAML, apply the stage, and validate (C1-C3, C8, C9, C13)."""
    if stage not in STAGES:
        raise ConfigError(f"unknown stage {stage!r}; allowed {list(STAGES)}")
    if pilot and stage not in PILOT_STAGES:
        raise ConfigError(
            f"--pilot is allowed only in stages {sorted(PILOT_STAGES)}, not {stage!r}"
        )
    base = _flatten(_read_yaml(Path(base_path)))
    arm = _flatten(_read_yaml(Path(arm_path)))
    for key, entry in arm.items():
        if key not in base:
            raise ConfigError(f"arm file sets unknown key {key!r}")
        if key not in ARM_SPECIFIC_KEYS:
            raise ConfigError(f"arm file sets shared key {key!r}; only arm-specific keys allowed")
        if isinstance(base[key], Leaf) != isinstance(entry, Leaf):
            raise ConfigError(f"{key}: arm file must keep the base file's label form")
        base[key] = entry
    stage_leaf = base.get("run.stage")
    if not isinstance(stage_leaf, Leaf):
        raise ConfigError("base config needs a labelled run.stage key")
    base["run.stage"] = Leaf(**{**stage_leaf.as_dict(), "value": stage, "key": "run.stage"})
    cfg = Config(entries=base, pilot=pilot)
    _check_ablation_switches(cfg, stage)
    _check_derived_values(cfg)
    # Non-pilot: no whole-config refusal here (D-262); Config.get refuses each non-final key
    # read, and a job checks the keys it reads up front with requires_decided.
    return cfg


def _value_of(entry: Any) -> Any:
    return entry.value if isinstance(entry, Leaf) else entry


def _check_ablation_switches(cfg: Config, stage: str) -> None:
    if stage == "ablation":
        return
    for key, allowed in ABLATION_ONLY_DEFAULTS.items():
        if key in cfg.entries and _value_of(cfg.entries[key]) != allowed:
            raise ConfigError(
                f"{key} = {_value_of(cfg.entries[key])!r} is an ablation-only setting; "
                f"outside run.stage 'ablation' it must be {allowed!r} (D-052)"
            )


def _check_derived_values(cfg: Config) -> None:
    """Values stored twice must agree (review m-12)."""
    e = cfg.entries
    if "lrcheck.ceiling_hit_deadline" in e and "lrcheck.deadline_instant" in e:
        date = str(_value_of(e["lrcheck.ceiling_hit_deadline"]))
        if not str(_value_of(e["lrcheck.deadline_instant"])).startswith(date + "T"):
            raise ConfigError("lrcheck.deadline_instant must fall on lrcheck.ceiling_hit_deadline")
    if "analysis.positive_control" in e and "analysis.margins.primary" in e:
        rate = _value_of(e["analysis.positive_control"])["rate"]
        delta = _value_of(e["analysis.margins.primary"])["green_sig_count"]
        if not math.isclose(rate, 2 * delta):
            raise ConfigError(f"positive_control.rate {rate} != 2 x green_sig_count margin {delta}")


def override(cfg: Config, key: str, value: Any, why: str) -> None:
    """Set one key's value for this run (e.g. ``--lr``, P5's settings), before the run ID is built.

    The old value and the reason go into the leaf's ``note``, so ``config.resolved.yaml`` and the
    config hash (cfg6) show what the run really used (track m3m4; D-029).
    """
    entry = cfg.entries.get(key)
    if entry is None:
        raise ConfigError(f"override of unknown key {key!r}")
    if isinstance(entry, Leaf):
        note = f"override ({why}); was {entry.value!r}"
        if entry.note:
            note = f"{entry.note}; {note}"
        cfg.entries[key] = Leaf(**{**entry.as_dict(), "value": value, "note": note, "key": key})
    else:
        cfg.entries[key] = value


def requires_decided(cfg: Config, step: str, keys: Iterable[str]) -> None:
    """Refuse a decision-producing step while a listed key is non-final, even in the pilot (C6)."""
    bad = []
    for key in keys:
        leaf = cfg.leaf(key)
        if leaf is None:
            raise ConfigError(
                f"{step}: requires_decided lists {key!r}, which is not a research key"
            )
        cfg.keys_read.add(key)
        if not leaf.is_final:
            bad.append(f"{key} ({'missing' if leaf.is_missing else leaf.status})")
    if bad:
        raise NotFinalError(f"{step} refuses to run; not decided: {', '.join(bad)}")


def pilot_banner(cfg: Config) -> str:
    """The boxed banner a pilot run prints at start (C4)."""
    rows = [
        f"{leaf.key} = {leaf.value!r} [{'MISSING' if leaf.is_missing else leaf.status}; "
        f"needed by {leaf.needed_by}]"
        for leaf in cfg.placeholders()
    ]
    title = f"PILOT RUN: {len(rows)} placeholder value(s), not final (D-029, D-030)"
    lines = [title, *rows] if rows else [title]
    width = max(len(line) for line in lines)
    border = "+" + "-" * (width + 2) + "+"
    body = [f"| {line.ljust(width)} |" for line in lines]
    return "\n".join([border, *body, border])
