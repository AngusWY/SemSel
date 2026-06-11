from __future__ import annotations

from typing import Any

from core.phase3_repair.proof import uses_exact_task_endpoints
from core.phase3_repair.policy import gap_operator_for_task
from core.phase3_repair.repair_prompt import (
    _WAYPOINT_TOKENS,
    _contains_identifier_like_token,
    _context_node_budget,
    _context_nodes_for_task,
    _context_radius,
    _is_graph_semantic_waypoint,
    _nearest_same_file_line_distance,
    _node_text_for_prompt,
)
from core.phase3_repair.types import EvidenceRejection
from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ProgramNodeKind, ResolutionTask, SemanticFactKind, SourceSpan


_SUPPORT_EXPANSION_GAP_OPERATORS = {
    "artifact_slot_materialization",
    "callable_argument_passthrough",
    "call_argument_bridge",
    "call_result",
    "carrier_handoff",
    "corridor_bridge",
    "deserialization",
    "dynamic_dispatch",
    "helper_result_continuity",
    "input_config_handoff",
    "method_argument_passthrough",
    "receiver_method_dispatch",
    "resource_path_derivation",
    "resource_use_continuity",
    "sink_semantics",
    "state_carrier_handoff",
    "template_render",
    "template_provenance",
    "wrapper_call_passthrough",
}

def _frontier_pair_endpoint_spans(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payloads: list[dict[str, Any]],
) -> list[SourceSpan]:
    if not str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return []
    endpoint_ids = [
        node_id for node_id in task.graph_node_ids[:2]
        if node_id in graph.nodes
    ]
    if len(endpoint_ids) != 2:
        return []
    endpoint_set = set(endpoint_ids)
    relation_node_ids: set[str] = set()
    for relation_payload in relation_payloads:
        source_id = str(relation_payload.get("source_id") or "")
        target_id = relation_payload.get("target_id")
        if source_id:
            relation_node_ids.add(source_id)
        if target_id is not None:
            relation_node_ids.add(str(target_id))
    if not relation_node_ids or not relation_node_ids.issubset(endpoint_set):
        return []
    spans = [
        graph.nodes[node_id].source_span
        for node_id in endpoint_ids
        if graph.nodes[node_id].source_span is not None
    ]
    return [span for span in spans if span is not None]


def _frontier_pair_evidence_text(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payload: dict[str, Any],
) -> str:
    if not str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return ""
    endpoint_ids = [
        node_id for node_id in task.graph_node_ids[:2]
        if node_id in graph.nodes
    ]
    if len(endpoint_ids) != 2:
        return ""
    source_id = str(relation_payload.get("source_id") or "")
    target_id = relation_payload.get("target_id")
    if {source_id, str(target_id)} != set(endpoint_ids):
        return ""
    source = graph.nodes[source_id]
    target = graph.nodes[str(target_id)]
    source_snippet = str(source.properties.get("context_snippet") or source.label or source.id)
    target_snippet = str(target.properties.get("context_snippet") or target.label or target.id)
    return (
        f"Frontier pair evidence for {task.context.get('gap_pattern')}: "
        f"{source_id} ({source_snippet}) relates to {target.id} ({target_snippet})."
    )


def _missing_intermediate_support_contract(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payload: dict[str, Any],
    source_spans: list[SourceSpan],
    *,
    evidence_text: str,
    limitations: str,
) -> EvidenceRejection | None:
    if not _claims_unmaterialized_intermediate_support(evidence_text, limitations):
        return None
    source_id = str(relation_payload.get("source_id") or "")
    target_id = relation_payload.get("target_id")
    target_id_str = str(target_id) if target_id is not None else None
    if _has_non_endpoint_support_span(graph, task, source_id, target_id_str, source_spans):
        return None
    return EvidenceRejection(
        task.id,
        "missing_intermediate_support_spans",
        "evidence mentions intermediate steps but source_spans only cover endpoints",
    )


def _claims_unmaterialized_intermediate_support(
    evidence_text: str,
    limitations: str,
) -> bool:
    text = _normalized_evidence_text(f"{evidence_text} {limitations}")
    if not text:
        return False
    return any(phrase in text for phrase in _UNMATERIALIZED_INTERMEDIATE_PHRASES)


def _normalized_evidence_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _has_non_endpoint_support_span(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    source_id: str,
    target_id: str | None,
    source_spans: list[SourceSpan],
) -> bool:
    endpoint_line_keys = _endpoint_line_keys(graph, task, source_id, target_id)
    if not endpoint_line_keys:
        return bool(source_spans)
    for span in source_spans:
        if (span.file_path, span.start_line) not in endpoint_line_keys:
            return True
    return False


def _endpoint_line_keys(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    source_id: str,
    target_id: str | None,
) -> set[tuple[str, int]]:
    endpoint_ids = [source_id]
    if target_id is not None:
        endpoint_ids.append(target_id)
    endpoint_ids.extend(task.graph_node_ids[:2])
    keys: set[tuple[str, int]] = set()
    for node_id in endpoint_ids:
        node = graph.nodes.get(node_id)
        if node is None or node.source_span is None:
            continue
        keys.add((node.source_span.file_path, node.source_span.start_line))
    return keys


def _augment_source_spans_from_task_waypoints(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payload: dict[str, Any],
    source_spans: list[SourceSpan],
    *,
    max_added: int = 24,
) -> list[SourceSpan]:
    if gap_operator_for_task(task) not in _SUPPORT_EXPANSION_GAP_OPERATORS:
        return source_spans
    if not uses_exact_task_endpoints(
        task,
        source_id=str(relation_payload.get("source_id") or ""),
        target_id=str(relation_payload.get("target_id")) if relation_payload.get("target_id") is not None else None,
    ):
        return source_spans
    seen = {
        (span.file_path, span.start_line, span.end_line, span.start_column, span.end_column)
        for span in source_spans
    }
    result = list(source_spans)
    added = 0
    for node_id in _support_waypoint_node_ids_for_task(graph, task):
        node = graph.nodes.get(node_id)
        if node is None or node.source_span is None:
            continue
        key = (
            node.source_span.file_path,
            node.source_span.start_line,
            node.source_span.end_line,
            node.source_span.start_column,
            node.source_span.end_column,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(node.source_span)
        added += 1
        if added >= max_added:
            break
    return result


def _support_waypoint_node_ids_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    max_line_distance: int = 80,
    max_per_file: int = 16,
) -> list[str]:
    endpoint_ids = [
        node_id
        for node_id in task.graph_node_ids[:2]
        if node_id in graph.nodes
    ]
    anchors = [
        graph.nodes[node_id]
        for node_id in endpoint_ids
        if node_id in graph.nodes and graph.nodes[node_id].source_span is not None
    ]
    if not anchors:
        return []
    seed_ids = _support_waypoint_seed_node_ids_for_task(graph, task)
    context_node_ids = _context_nodes_for_task(
        graph,
        task,
        max_nodes=max(_context_node_budget(task), max_per_file * 8),
        radius=max(_context_radius(task), 2),
    )
    candidate_ids = _dedupe_preserving_order([*seed_ids, *context_node_ids])
    seed_set = set(seed_ids)
    candidates: list[tuple[int, int, int, tuple[str, int, int, str], str]] = []
    for node_id in candidate_ids:
        if node_id in endpoint_ids:
            continue
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        span = node.source_span
        if span is None:
            continue
        if not _is_graph_semantic_waypoint(graph, node):
            continue
        distance = _nearest_same_file_line_distance(node, anchors)
        if node_id not in seed_set and (distance is None or distance > max_line_distance):
            continue
        candidates.append(
            (
                0 if node_id in seed_set else 1,
                _support_waypoint_priority(graph, node),
                distance if distance is not None else 0,
                _node_prompt_sort_key(node),
                node_id,
            )
        )
    selected: list[str] = []
    per_file_counts: dict[str, int] = {}
    seen_lines: set[tuple[str, int]] = set()
    for _seed_rank, _priority, _distance, _sort_key, node_id in sorted(
        candidates,
        key=lambda item: (item[0], item[1], item[2], item[3], item[4]),
    ):
        node = graph.nodes[node_id]
        if node.source_span is None:
            continue
        file_path = node.source_span.file_path
        line_key = (file_path, node.source_span.start_line)
        if line_key in seen_lines:
            continue
        if per_file_counts.get(file_path, 0) >= max_per_file:
            continue
        selected.append(node_id)
        seen_lines.add(line_key)
        per_file_counts[file_path] = per_file_counts.get(file_path, 0) + 1
    return selected


def _support_waypoint_seed_node_ids_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
) -> list[str]:
    node_ids: list[str] = []
    node_ids.extend(
        node_id
        for node_id in [str(item) for item in task.context.get("support_node_ids", []) or []]
        if node_id in graph.nodes
    )
    for semantic_fact_id in task.context.get("semantic_fact_ids", []):
        semantic_fact = graph.semantic_facts.get(str(semantic_fact_id))
        if semantic_fact is None:
            continue
        node_ids.extend(
            node_id
            for node_id in semantic_fact.node_ids
            if node_id in graph.nodes
        )
    return _dedupe_preserving_order(node_ids)


def _dedupe_preserving_order(node_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for node_id in node_ids:
        if node_id in seen:
            continue
        seen.add(node_id)
        ordered.append(node_id)
    return ordered


def _support_waypoint_priority(graph: ProgramFactGraph, node: Any) -> int:
    text = _node_text_for_prompt(node)
    if any(_contains_identifier_like_token(text, token) for token in _WAYPOINT_TOKENS):
        return 0
    if node.kind == ProgramNodeKind.RETURN or node.properties.get("assignment_target"):
        return 1
    fact_kinds = {fact.kind for fact in graph.semantic_facts_for_node(node.id)}
    if fact_kinds & {SemanticFactKind.CALL, SemanticFactKind.DESERIALIZATION, SemanticFactKind.TEMPLATE}:
        return 1
    if fact_kinds & {SemanticFactKind.ASSIGNMENT, SemanticFactKind.FIELD_ACCESS, SemanticFactKind.CARRIER}:
        return 2
    return 3


def _node_prompt_sort_key(node: Any) -> tuple[str, int, int, str]:
    span = node.source_span
    if span is None:
        return ("", 0, 0, node.id)
    return (span.file_path, span.start_line, span.start_column or 0, node.id)

_UNMATERIALIZED_INTERMEDIATE_PHRASES = (
    "intermediate steps are not explicitly represented",
    "intermediate step is not explicitly represented",
    "intermediate steps not explicitly represented",
    "intermediate step not explicitly represented",
    "intermediate hops are not explicitly represented",
    "intermediate hops not explicitly represented",
    "intermediate nodes are not explicitly represented",
    "intermediate nodes not explicitly represented",
    "not explicitly represented in this single relation",
    "not represented in this single relation",
    "not directly represented as graph nodes",
    "not directly represented in this relation",
    "not represented as graph nodes",
)
