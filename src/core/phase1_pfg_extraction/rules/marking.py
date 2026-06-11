from __future__ import annotations

from core.phase1_pfg_extraction.pfg.raw_graph import RawProgramGraph
from core.phase1_pfg_extraction.rules.matcher import TaintSpecMatcher


def mark_sources_and_sinks(
    raw_graph: RawProgramGraph,
    source_specs,
    sink_specs,
    *,
    matcher_cls=TaintSpecMatcher,
) -> RawProgramGraph:
    graph = RawProgramGraph(
        nodes=raw_graph.nodes,
        edges=raw_graph.edges,
        breakpoints=raw_graph.breakpoints,
        sources=list(raw_graph.sources),
        sinks=list(raw_graph.sinks),
        source_groups=dict(raw_graph.source_groups),
        sink_groups=dict(raw_graph.sink_groups),
        metadata=dict(raw_graph.metadata),
    )
    matcher = matcher_cls(graph)
    endpoint_matches: list[dict[str, object]] = []
    for spec in source_specs:
        for record in _match_records(matcher, spec, role="source"):
            endpoint_matches.append(record)
            node_id = record.get("node_id")
            if not node_id or record.get("exists_in_graph") is not True:
                continue
            node_id = str(node_id)
            if node_id not in graph.sources:
                graph.sources.append(node_id)
            if spec.group:
                graph.source_groups.setdefault(spec.group, [])
                if node_id not in graph.source_groups[spec.group]:
                    graph.source_groups[spec.group].append(node_id)
    for spec in sink_specs:
        for record in _match_records(matcher, spec, role="sink"):
            endpoint_matches.append(record)
            node_id = record.get("node_id")
            if not node_id or record.get("exists_in_graph") is not True:
                continue
            node_id = str(node_id)
            if node_id not in graph.sinks:
                graph.sinks.append(node_id)
            if spec.group:
                graph.sink_groups.setdefault(spec.group, [])
                if node_id not in graph.sink_groups[spec.group]:
                    graph.sink_groups[spec.group].append(node_id)
    graph.metadata["endpoint_matches"] = endpoint_matches
    graph.metadata["endpoint_match_by_node"] = _endpoint_matches_by_node(endpoint_matches)
    graph.metadata["endpoint_match_summary"] = _endpoint_match_summary(endpoint_matches)
    return graph


def _match_records(matcher, spec, *, role: str) -> list[dict[str, object]]:
    match_with_details = getattr(matcher, "match_with_details", None)
    if callable(match_with_details):
        return list(match_with_details([spec], role=role))
    return [
        {
            "role": role,
            "spec_kind": spec.kind.value,
            "spec_value": spec.value,
            "spec_file": spec.file or "",
            "spec_line": spec.line,
            "spec_group": spec.group or "",
            "node_id": node_id,
            "exists_in_graph": node_id in matcher.graph.nodes if hasattr(matcher, "graph") else True,
            "status": "exact",
            "match_kind": "legacy",
            "line_distance": None,
            "fallback_used": False,
            "reason": "legacy matcher without match details",
        }
        for node_id in matcher.match([spec], role=role)
    ]


def _endpoint_matches_by_node(records: list[dict[str, object]]) -> dict[str, dict[str, list[dict[str, object]]]]:
    grouped: dict[str, dict[str, list[dict[str, object]]]] = {}
    for record in records:
        node_id = record.get("node_id")
        role = str(record.get("role") or "")
        if not node_id or role not in {"source", "sink"}:
            continue
        grouped.setdefault(str(node_id), {"source": [], "sink": []})
        grouped[str(node_id)][role].append(record)
    return grouped


def _endpoint_match_summary(records: list[dict[str, object]]) -> dict[str, object]:
    by_status: dict[str, int] = {}
    by_role_status: dict[str, dict[str, int]] = {"source": {}, "sink": {}}
    broad_rule_specs = 0
    fallback_records = 0
    missing_records = 0
    invalid_records = 0
    for record in records:
        status = str(record.get("status") or "unknown")
        role = str(record.get("role") or "")
        by_status[status] = by_status.get(status, 0) + 1
        if role in by_role_status:
            by_role_status[role][status] = by_role_status[role].get(status, 0) + 1
        if record.get("fallback_used") is True:
            fallback_records += 1
        if status == "missing":
            missing_records += 1
        if status == "invalid":
            invalid_records += 1
        if record.get("spec_kind") != "location" and (
            not record.get("spec_file") or record.get("spec_line") is None
        ):
            broad_rule_specs += 1
    return {
        "total": len(records),
        "by_status": by_status,
        "by_role_status": by_role_status,
        "broad_rule_specs": broad_rule_specs,
        "fallback_records": fallback_records,
        "missing_records": missing_records,
        "invalid_records": invalid_records,
        "rule_issue_records": broad_rule_specs + missing_records,
        "matcher_fallback_records": fallback_records,
    }
