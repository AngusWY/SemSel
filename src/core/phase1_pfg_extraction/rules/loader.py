

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import yaml

from core.phase1_pfg_extraction.pfg.raw_graph import TaintSpec, TaintSpecKind
from core.config.logging import logger

_LOCATION_ID_RE = re.compile(r"^.+:\d+:\d+:\d+:\d+$")


def load_rules_file(path: str | Path) -> tuple[list[TaintSpec], list[TaintSpec], str]:

    p = Path(path)
    if not p.is_file():
        logger.warning("taint: rules file not found: %s", p)
        return [], [], "python"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        logger.warning("taint: rules file root must be a mapping: %s", p)
        return [], [], "python"
    language = str(raw.get("language", "python")).strip().lower()
    sources = _parse_spec_list(raw.get("sources") or [])
    sinks = _parse_spec_list(raw.get("sinks") or [])
    logger.info("taint: loaded %d source specs, %d sink specs, language=%s from %s", len(sources), len(sinks), language, p)
    return sources, sinks, language


def resolve_taint_specs(
    rules_file: str | Path | None = None,
) -> tuple[list[TaintSpec], list[TaintSpec], str]:

    if rules_file:
        return load_rules_file(rules_file)

    logger.info("taint: no rules file supplied")
    return [], [], "python"






def _parse_spec_list(items: Sequence[Any]) -> list[TaintSpec]:
    specs: list[TaintSpec] = []
    for item in items:
        spec = _parse_single_spec(item)
        if spec is not None:
            specs.append(spec)
    return specs


def _parse_single_spec(item: Any) -> TaintSpec | None:
    if isinstance(item, str):
        return _infer_from_string(item.strip())

    if isinstance(item, dict):

        filter_file = str(item["file"]).strip() if "file" in item else None
        filter_line = int(item["line"]) if "line" in item else None
        group = str(item["group"]).strip() if "group" in item else None
        if "column" in item:
            logger.info("taint: ignoring deprecated 'column' field in rule: %s", item)

        if "function" in item:
            return TaintSpec(
                kind=TaintSpecKind.FUNCTION,
                value=str(item["function"]).strip(),
                file=filter_file,
                line=filter_line,
                group=group,
            )
        if "name" in item:
            return TaintSpec(
                kind=TaintSpecKind.NAME,
                value=str(item["name"]).strip(),
                file=filter_file,
                line=filter_line,
                group=group,
            )
        if filter_file:

            return TaintSpec(
                kind=TaintSpecKind.FILE,
                value=filter_file,
                line=filter_line,
                group=group,
            )
        if "location" in item:
            return TaintSpec(kind=TaintSpecKind.LOCATION, value=str(item["location"]).strip(), group=group)
        logger.warning("taint: unrecognized spec dict keys: %s", list(item.keys()))
        return None

    logger.warning("taint: skipping unrecognized spec type: %s", type(item).__name__)
    return None


def _infer_from_string(s: str) -> TaintSpec | None:

    if not s:
        return None
    if _LOCATION_ID_RE.match(s):
        return TaintSpec(kind=TaintSpecKind.LOCATION, value=s)
    if ":" in s and not s.endswith(")"):
        parts = s.split(":")
        if len(parts) == 2 and parts[1].isdigit():
            return TaintSpec(kind=TaintSpecKind.FILE, value=parts[0], line=int(parts[1]))
    if "/" in s or s.endswith(".py"):
        return TaintSpec(kind=TaintSpecKind.FILE, value=s)
    return TaintSpec(kind=TaintSpecKind.FUNCTION, value=s)
