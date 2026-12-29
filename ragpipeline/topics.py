"""Topic manifests: one YAML per topic -> one collect run.

A topic is a named list of source specs. This module stays topic-agnostic
(it knows source *types*, never subjects); the RF-engineer corpus lives
entirely in topics/rf-engineer.yaml.
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ragpipeline.guardrails import GuardrailError

SOURCE_TYPES = {"url", "crawl", "file", "stackexchange",
                "youtube", "video", "book"}

# per-type default params; spec params override
_DEFAULTS = {
    "url": {},
    "crawl": {"max_pages": 50, "delay": 1.5},
    "file": {},
    "stackexchange": {"max": 50, "min_score": 0, "min_answer_score": 0,
                      "delay": 1.0},
    "youtube": {"urls": [], "channel": "", "max_videos": 10, "stt": False},
    "video": {"path": "", "whisper_model": ""},
    "book": {},
}


@dataclass
class SourceSpec:
    type: str
    params: dict = field(default_factory=dict)


@dataclass
class Topic:
    name: str
    sources: list[SourceSpec] = field(default_factory=list)


def load_topic(path: str | Path) -> Topic:
    """Parse a topic manifest YAML into a validated Topic."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    name = raw.get("topic", "")
    sources = raw.get("sources") or []
    if not sources:
        raise GuardrailError(f"topic manifest {path} has no sources")
    seen = set()
    specs: list[SourceSpec] = []
    for entry in sources:
        stype = entry.get("type", "")
        if stype not in SOURCE_TYPES:
            raise GuardrailError(
                f"topic manifest {path}: unknown source type {stype!r} "
                f"(expected one of {sorted(SOURCE_TYPES)})")
        params = {k: v for k, v in entry.items() if k != "type"}
        key = (stype, json.dumps(params, sort_keys=True, default=str))
        if key in seen:
            raise GuardrailError(
                f"topic manifest {path}: duplicate source "
                f"{stype} {params}")
        seen.add(key)
        specs.append(SourceSpec(type=stype, params=params))
    return Topic(name=name, sources=specs)


def build_args(spec: SourceSpec, config_path: str) -> argparse.Namespace:
    """Map a SourceSpec onto the exact Namespace attrs its cmd_* reads,
    filling per-type defaults for anything the manifest omits."""
    ns = argparse.Namespace(config=config_path)
    for k, v in _DEFAULTS.get(spec.type, {}).items():
        setattr(ns, k, v)
    for k, v in spec.params.items():
        setattr(ns, k, v)
    return ns
