from __future__ import annotations

from typing import Any

from core.phase3_repair.proof import uses_exact_task_endpoints
from core.phase3_repair.static_facts import (
    semantic_facts_support_operator,
    valid_static_semantic_fact_relation,
)
from core.phase3_repair.policy import OperatorPolicy, gap_operator_for_task
from core.phase3_repair.repair_prompt import (
    _context_nodes_for_task,
)
from core.phase3_repair.types import EvidenceRejection
from core.phase1_pfg_extraction.pfg import EvidenceQualityTier, EvidenceRelationKind, ProgramEdgeKind, ProgramFactGraph, ProgramNodeKind, ResolutionTask, SemanticFactKind, SourceSpan


def _validate_relation_payload(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payload: dict[str, Any],
    policy: OperatorPolicy,
) -> EvidenceRejection | None:
    source_id = str(relation_payload.get("source_id") or "")
    target_id = relation_payload.get("target_id")
    target_id_str = str(target_id) if target_id is not None else None
    try:
        relation_kind = EvidenceRelationKind(str(relation_payload.get("kind") or ""))
    except ValueError:
        return EvidenceRejection(task.id, "invalid_relation_kind", str(relation_payload.get("kind")))
    if relation_kind not in policy.allowed_relation_kinds:
        if _can_coerce_parameter_call_resolution(
            graph,
            task,
            policy,
            relation_kind,
            source_id=source_id,
            target_id=target_id_str,
        ):
            relation_payload["kind"] = EvidenceRelationKind.DATAFLOW.value
            relation_kind = EvidenceRelationKind.DATAFLOW
        else:
            return EvidenceRejection(task.id, "operator_relation_kind_mismatch", relation_kind.value)
    if source_id not in graph.nodes:
        return EvidenceRejection(task.id, "unknown_relation_source", source_id)
    if target_id is not None and target_id_str not in graph.nodes:
        return EvidenceRejection(task.id, "unknown_relation_target", str(target_id))
    if _is_broad_carrier_direct_relation(
        graph,
        task,
        source_id=source_id,
        target_id=target_id_str,
    ) and not _allows_exact_corridor_bridge_direct_relation(
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "broad_carrier_direct_relation")
    semantic_direct_rejection = _broad_semantic_operator_direct_rejection(
        graph,
        task,
        policy.name,
        source_id=source_id,
        target_id=target_id_str,
    )
    if semantic_direct_rejection:
        return EvidenceRejection(task.id, semantic_direct_rejection)
    exact_frontier_pair = _is_exact_frontier_pair_relation(
        task,
        source_id=source_id,
        target_id=target_id_str,
    )
    if _is_corridor_bridge_endpoint_mismatch(
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "corridor_bridge_endpoint_mismatch")
    if _is_corridor_cut_endpoint_mismatch(
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "operator_endpoint_mismatch")
    if not exact_frontier_pair and _is_broad_sink_direct_relation(
        graph,
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "broad_sink_direct_relation")
    if _is_sink_task_without_sink_target(
        graph,
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "sink_task_must_target_sink")
    if _is_broad_parameter_direct_relation(
        graph,
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "broad_parameter_direct_relation")
    if _is_invalid_call_argument_endpoint(
        graph,
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "invalid_call_argument_endpoint")
    if policy.exact_endpoint_required and not uses_exact_task_endpoints(
        task,
        source_id=source_id,
        target_id=target_id_str,
    ):
        return EvidenceRejection(task.id, "operator_endpoint_mismatch")
    semantic_fact_ids = [
        str(item)
        for item in task.context.get("semantic_fact_ids", [])
        if str(item) in graph.semantic_facts
    ]
    allow_weak_static_support = bool(
        task.context.get("phase3_readiness_fallback")
        or _is_llm_validated_handoff_task(task)
    )
    if (
        semantic_fact_ids
        and not allow_weak_static_support
        and not semantic_facts_support_operator(
            graph,
            task,
            policy.name,
            semantic_fact_ids,
        )
    ):
        return EvidenceRejection(task.id, "missing_static_support_fact")
    source_node = graph.nodes.get(source_id)
    target_node = graph.nodes.get(target_id_str) if target_id_str is not None else None
    if (
        semantic_fact_ids
        and not allow_weak_static_support
        and source_node is not None
        and target_node is not None
    ):
        if not valid_static_semantic_fact_relation(graph, task, policy.name, source_node, target_node):
            return EvidenceRejection(task.id, "missing_static_support_fact")
    return None


def _is_llm_validated_handoff_task(task: ResolutionTask) -> bool:
    diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(diagnostics, dict):
        return False
    return bool(
        diagnostics.get("object_state_handoff")
        or diagnostics.get("dynamic_dispatch_handoff")
        or diagnostics.get("dynamic_config_handoff")
    )


def _can_coerce_parameter_call_resolution(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    policy: OperatorPolicy,
    relation_kind: EvidenceRelationKind,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if policy.name != "argument_parameter" or relation_kind != EvidenceRelationKind.CALL_RESOLUTION:
        return False
    if target_id is None:
        return False
    source = graph.nodes.get(source_id)
    target = graph.nodes.get(target_id)
    if source is None or target is None:
        return False
    if source.kind != ProgramNodeKind.PARAMETER or target.kind != ProgramNodeKind.PARAMETER:
        return False
    return uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)


def _negative_relation_claim_rejection(
    payload: dict[str, Any],
    relation_payload: dict[str, Any],
) -> str | None:
    evidence_text = str(payload.get("evidence_text") or "")
    limitations = " ".join(str(item) for item in payload.get("limitations", []))
    return _negative_dataflow_claim_rejection(
        str(relation_payload.get("kind") or ""),
        evidence_text=evidence_text,
        limitations=limitations,
    )


def _negative_dataflow_claim_rejection(
    relation_kind: str,
    *,
    evidence_text: str,
    limitations: str,
) -> str | None:
    if relation_kind != EvidenceRelationKind.DATAFLOW.value:
        return None
    text = _normalized_evidence_text(f"{evidence_text} {limitations}")
    if not text:
        return None
    for phrase in _NEGATIVE_DATAFLOW_EVIDENCE_PHRASES:
        if phrase in text:
            return "negative_dataflow_evidence"
    return None


def _normalized_evidence_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _is_exact_frontier_pair_relation(
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    return (
        str(task.context.get("gap_pattern", "")).startswith("frontier_pair_")
        and uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)
    )


def _is_corridor_bridge_endpoint_mismatch(
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if str(task.context.get("continuity_role") or "") != "source_to_sink_bridge":
        return False
    if not str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return False
    return not uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)


def _is_corridor_cut_endpoint_mismatch(
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if str(task.context.get("candidate_origin") or "") != "phase2_candidate_gap":
        return False
    if not str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return False
    return not uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)


def _quality_tier(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    relation_payload: dict[str, Any],
    source_spans: list[SourceSpan],
    *,
    relation_count: int,
    policy: OperatorPolicy,
) -> EvidenceQualityTier:
    source_id = str(relation_payload.get("source_id") or "")
    target_id = relation_payload.get("target_id")
    target_id_str = str(target_id) if target_id is not None else None
    if not source_spans:
        return EvidenceQualityTier.REJECTED
    if uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id_str):
        return EvidenceQualityTier.STRONG
    if policy.exact_endpoint_required:
        return EvidenceQualityTier.REJECTED
    if relation_count <= 3 and source_id in graph.nodes and (target_id_str is None or target_id_str in graph.nodes):
        return EvidenceQualityTier.MEDIUM
    return EvidenceQualityTier.WEAK


def _is_broad_carrier_direct_relation(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    if source_id not in graph.source_ids or target_id not in graph.sink_ids:
        return False
    endpoints = _semantic_operator_endpoint_ids(graph, task, "carrier_handoff")
    narrower_sources = endpoints["source_side"] - {source_id, target_id}
    narrower_targets = endpoints["target_side"] - {source_id, target_id}
    return bool(narrower_sources and narrower_targets)


def _allows_exact_corridor_bridge_direct_relation(
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    return (
        gap_operator_for_task(task) == "corridor_bridge"
        and str(task.context.get("candidate_origin") or "") == "phase2_candidate_gap"
        and str(task.context.get("continuity_role") or "") == "source_to_sink_bridge"
        and str(task.context.get("endpoint_policy") or "") == "exact_frontier_pair"
        and uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)
    )


def _is_broad_sink_direct_relation(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    if target_id not in graph.sink_ids:
        return False
    if source_id == target_id:
        return False
    source = graph.nodes.get(source_id)
    target = graph.nodes.get(target_id)
    if source is not None and target is not None and _shares_source_line_with_any(source, [target]):
        return False
    direct_edge = graph.static_edge_between(source_id, target_id)
    if direct_edge is not None and direct_edge.kind == ProgramEdgeKind.DATAFLOW:
        return False
    context_nodes = _context_nodes_for_task(graph, task)
    waypoint_ids = [
        node_id for node_id in _semantic_waypoint_ids_for_validation(graph, context_nodes)
        if node_id not in {source_id, target_id}
    ]
    if not waypoint_ids:
        return False
    task_nodes = set(task.graph_node_ids)
    if task_nodes.intersection(waypoint_ids):
        return True
    return _has_nearby_source_span_waypoint(graph, source_id, waypoint_ids)


def _is_sink_task_without_sink_target(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    if task.kind.value != "implicit_flow":
        return False
    if not set(task.graph_node_ids).intersection(graph.sink_ids):
        return False
    if _is_carrier_endpoint_relation(graph, task, source_id=source_id, target_id=target_id):
        return False
    return target_id not in graph.sink_ids


def _is_carrier_endpoint_relation(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    endpoints = _semantic_operator_endpoint_ids(graph, task, "carrier_handoff")
    return source_id in endpoints["source_side"] and target_id in endpoints["target_side"]


def _semantic_waypoint_ids_for_validation(
    graph: ProgramFactGraph,
    context_nodes: list[str],
) -> list[str]:
    waypoint_ids: list[str] = []
    for node_id in context_nodes:
        node = graph.nodes.get(node_id)
        if node is None or node.id in graph.source_ids or node.id in graph.sink_ids:
            continue
        if _is_validation_semantic_waypoint(graph, node):
            waypoint_ids.append(node_id)
    return waypoint_ids


def _is_validation_semantic_waypoint(graph: ProgramFactGraph, node: Any) -> bool:
    if node.kind in {ProgramNodeKind.RETURN, ProgramNodeKind.PARAMETER, ProgramNodeKind.FIELD}:
        return True
    if node.properties.get("assignment_target"):
        return True
    fact_kinds = {fact.kind for fact in graph.semantic_facts_for_node(node.id)}
    if fact_kinds & {
        SemanticFactKind.ASSIGNMENT,
        SemanticFactKind.PARAMETER,
        SemanticFactKind.FIELD_ACCESS,
        SemanticFactKind.ITERATION,
        SemanticFactKind.CARRIER,
        SemanticFactKind.TEMPLATE,
        SemanticFactKind.DESERIALIZATION,
    }:
        return True
    if node.kind == ProgramNodeKind.CALLSITE and SemanticFactKind.CALL in fact_kinds:
        return True
    return False


def _broad_semantic_operator_direct_rejection(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    operator: str,
    *,
    source_id: str,
    target_id: str | None,
) -> str:
    if operator not in {"template_render", "deserialization"}:
        return ""
    if target_id is None:
        return ""
    if source_id not in graph.source_ids or target_id not in graph.sink_ids:
        return ""
    endpoints = _semantic_operator_endpoint_ids(graph, task, operator)
    narrower_sources = endpoints["source_side"] - {source_id, target_id}
    narrower_targets = endpoints["target_side"] - {source_id}
    if not narrower_sources or target_id not in narrower_targets:
        return ""
    if operator == "template_render":
        return "broad_template_direct_relation"
    return "broad_deserialization_direct_relation"


def _semantic_operator_endpoint_ids(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    operator: str,
) -> dict[str, set[str]]:
    endpoint_kinds = {
        "carrier_handoff": SemanticFactKind.CARRIER,
        "template_render": SemanticFactKind.TEMPLATE,
        "deserialization": SemanticFactKind.DESERIALIZATION,
    }
    fact_kind = endpoint_kinds.get(operator)
    if fact_kind is None:
        return {"source_side": set(), "target_side": set()}
    source_side: set[str] = set()
    target_side: set[str] = set()
    anchors = _semantic_endpoint_anchor_nodes(graph, task)
    for fact in graph.semantic_facts_by_kind(fact_kind):
        for node_id in fact.node_ids:
            node = graph.nodes.get(node_id)
            if node is None or node.source_span is None:
                continue
            if anchors and not _node_near_any_anchor(node, anchors, max_line_distance=800):
                continue
            roles = _semantic_endpoint_roles(fact)
            if _roles_match_operator_source(operator, roles, node_id in graph.source_ids):
                source_side.add(node_id)
            if _roles_match_operator_target(operator, roles, node_id in graph.sink_ids):
                target_side.add(node_id)
    return {"source_side": source_side, "target_side": target_side}


def _semantic_endpoint_anchor_nodes(
    graph: ProgramFactGraph,
    task: ResolutionTask,
) -> list[Any]:
    anchor_ids = [*graph.source_ids, *graph.sink_ids, *task.graph_node_ids]
    anchors = []
    seen: set[str] = set()
    for node_id in anchor_ids:
        if node_id in seen:
            continue
        seen.add(node_id)
        node = graph.nodes.get(node_id)
        if node is not None and node.source_span is not None:
            anchors.append(node)
    return anchors


def _node_near_any_anchor(
    node: Any,
    anchors: list[Any],
    *,
    max_line_distance: int,
) -> bool:
    for anchor in anchors:
        if anchor.source_span is None or node.source_span is None:
            continue
        if anchor.source_span.file_path != node.source_span.file_path:
            continue
        if abs(anchor.source_span.start_line - node.source_span.start_line) <= max_line_distance:
            return True
    return False


def _semantic_endpoint_roles(fact: Any) -> set[str]:
    roles: set[str] = set()
    for key in ("role", "endpoint_role", "operation", "kind"):
        value = fact.properties.get(key)
        if isinstance(value, str) and value.strip():
            roles.add(value.strip().lower())
    for key in ("roles", "categories"):
        values = fact.properties.get(key, [])
        if isinstance(values, str):
            values = [values]
        roles.update(str(value).strip().lower() for value in values if str(value).strip())
    return roles


def _roles_match_operator_source(
    operator: str,
    roles: set[str],
    is_source_anchor: bool,
) -> bool:
    if operator == "carrier_handoff":
        return bool(roles & {"payload", "send", "write", "store"})
    if operator == "template_render":
        return bool(roles & {"construction", "config", "template_value", "template", "input"})
    if operator == "deserialization":
        return bool(roles & {"decode", "decoded", "transform", "serialized_value", "input"})
    return is_source_anchor


def _roles_match_operator_target(
    operator: str,
    roles: set[str],
    is_sink_anchor: bool,
) -> bool:
    if operator == "carrier_handoff":
        return bool(roles & {"received_payload", "receive", "recv", "read", "load"})
    if operator == "template_render":
        return bool(roles & {"render", "renderer", "render_call"}) or is_sink_anchor
    if operator == "deserialization":
        return bool(roles & {"dangerous_load", "load", "loads", "eval", "exec", "deserialize"}) or is_sink_anchor
    return is_sink_anchor


def _is_broad_parameter_direct_relation(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    if task.context.get("gap_pattern") != "call_argument_value_binding":
        return False
    target = graph.nodes.get(target_id)
    source = graph.nodes.get(source_id)
    if target is None or source is None:
        return False
    if target.kind != ProgramNodeKind.PARAMETER and target_id not in graph.sink_ids:
        return False
    task_nodes = [graph.nodes[node_id] for node_id in task.graph_node_ids if node_id in graph.nodes]
    if not task_nodes:
        return False
    if _shares_source_line_with_any(target, task_nodes):
        return False
    if target_id in graph.sink_ids and _shares_source_line_with_any(source, [target]):
        return False
    return True


def _is_invalid_call_argument_endpoint(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if target_id is None:
        return False
    if task.context.get("gap_pattern") != "call_argument_value_binding":
        return False
    target = graph.nodes.get(target_id)
    if target is None:
        return False
    if target.kind == ProgramNodeKind.CALLSITE:
        return True
    task_nodes = [graph.nodes[node_id] for node_id in task.graph_node_ids if node_id in graph.nodes]
    if not task_nodes:
        return False
    if target.kind == ProgramNodeKind.RETURN and _shares_source_line_with_any(target, task_nodes):
        return False
    if target_id in task.graph_node_ids and source_id not in task.graph_node_ids:
        return False
    return False


def _shares_source_line_with_any(node: Any, others: list[Any]) -> bool:
    if node.source_span is None:
        return False
    for other in others:
        if other.source_span is None:
            continue
        if node.source_span.file_path != other.source_span.file_path:
            continue
        if node.source_span.start_line == other.source_span.start_line:
            return True
    return False


def _has_nearby_source_span_waypoint(
    graph: ProgramFactGraph,
    source_id: str,
    waypoint_ids: list[str],
    *,
    max_line_distance: int = 120,
) -> bool:
    source = graph.nodes.get(source_id)
    if source is None or source.source_span is None:
        return False
    for waypoint_id in waypoint_ids:
        waypoint = graph.nodes.get(waypoint_id)
        if waypoint is None or waypoint.source_span is None:
            continue
        if waypoint.source_span.file_path != source.source_span.file_path:
            continue
        if abs(waypoint.source_span.start_line - source.source_span.start_line) <= max_line_distance:
            return True
    return False

_NEGATIVE_DATAFLOW_EVIDENCE_PHRASES = (
    "false positive",
    "no tainted data flow",
    "no tainted data flows",
    "no data flow",
    "no data flows",
    "no value flow",
    "no value flows",
    "does not propagate",
    "doesn't propagate",
    "does not flow",
    "doesn't flow",
    "does not produce",
    "doesn't produce",
    "not a value producer",
    "not produce a value",
    "not a real taint flow",
    "does not represent a real taint flow",
    "not represent a real taint flow",
    "not a direct data flow",
    "not a direct dataflow",
    "not direct data flow",
    "not direct dataflow",
    "not a direct object flow",
    "co-argument relationship",
    "separate concern",
    "does not receive data",
    "doesn't receive data",
    "not the same object",
    "rather than alias propagation",
)
