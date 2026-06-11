from __future__ import annotations

import json
from typing import Any

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ProgramNodeKind, ResolutionTask, SemanticFactKind
from core.phase3_repair.policy import operator_policy_for_task


_CARRIER_SOURCE_TOKENS = (
    "dump",
    "serialize",
    "send",
    "write",
    "store",
    "enqueue",
    "publish",
    "emit",
)

_CARRIER_TARGET_TOKENS = (
    "load",
    "deserialize",
    "recv",
    "receive",
    "read",
    "dequeue",
    "render",
    "eval",
    "exec",
)

_WAYPOINT_TOKENS = (
    "response",
    "result",
    "return",
    "component",
    "provider",
    "config",
    "configuration",
    "code",
    "function",
    "global_imports",
    "globals",
    "imports",
    "load",
    "loader",
    "import",
    "import_module",
    "getattr",
    "resolve",
    "factory",
    "create",
    "build",
    "validate",
    "validation",
    "instantiate",
    "instantiation",
    "tool",
    "plugin",
    "model",
    "render",
    "template",
    "loads",
    "deserialize",
    "eval",
    "exec",
    "compile",
    "run",
    "chat",
    "send",
    "recv",
    "receive",
    "read",
    "write",
)

_DYNAMIC_CONFIG_INPUT_TOKENS = {
    "component",
    "config",
    "configuration",
    "model",
    "payload",
    "plugin",
    "provider",
    "request",
    "tool",
    "validate",
    "validation",
}
_DYNAMIC_CONFIG_LOADER_TOKENS = {
    "build",
    "class",
    "create",
    "factory",
    "from",
    "getattr",
    "import",
    "import_module",
    "importlib",
    "instantiate",
    "instantiation",
    "load",
    "loader",
    "resolve",
}
_DYNAMIC_CONFIG_EXECUTION_TOKENS = {
    "code",
    "compile",
    "eval",
    "exec",
    "function",
    "global",
    "globals",
    "import",
    "imports",
    "lambda",
}

_PROMPT_PROPERTY_KEYS = {
    "argument_index",
    "assignment_source",
    "assignment_target",
    "call_target",
    "callee_name",
    "confidence",
    "context_snippet",
    "enclosing_class",
    "enclosing_function",
    "field_name",
    "key",
    "name",
    "parameter_index",
    "receiver",
    "relation",
    "scope_name",
    "span_text",
    "symbol",
    "tokens",
}


def _context_nodes_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    max_nodes: int = 80,
    radius: int = 2,
) -> list[str]:
    primary_seeds = list(
        dict.fromkeys(
            [
                *task.graph_node_ids,
                *_semantic_fact_node_ids_for_task(graph, task),
                *_support_node_ids_for_task(graph, task),
            ]
        )
    )
    secondary_seeds = [
        node_id
        for node_id in [*graph.source_ids, *graph.sink_ids]
        if node_id not in primary_seeds
    ]
    seeds = [*primary_seeds, *secondary_seeds]
    selected: dict[str, None] = {}
    frontier: list[tuple[str, int]] = []

    for node_id in primary_seeds:
        if node_id in graph.nodes and node_id not in selected:
            selected[node_id] = None
            frontier.append((node_id, 0))

    _add_nearby_span_waypoints(
        graph,
        selected,
        anchor_ids=primary_seeds,
        max_nodes=max_nodes,
    )
    _add_dynamic_config_waypoints(graph, selected, max_nodes=max_nodes)

    for node_id in secondary_seeds:
        if len(selected) >= max_nodes:
            return list(selected)
        if node_id in graph.nodes and node_id not in selected:
            selected[node_id] = None
            frontier.append((node_id, 0))

    cursor = 0
    while cursor < len(frontier):
        node_id, depth = frontier[cursor]
        cursor += 1
        if depth >= radius:
            continue
        for edge in [*graph.incoming_edges(node_id), *graph.outgoing_edges(node_id)]:
            for candidate in (edge.source_id, edge.target_id):
                if candidate in graph.nodes and candidate not in selected:
                    selected[candidate] = None
                    if len(selected) >= max_nodes:
                        return list(selected)
                    frontier.append((candidate, depth + 1))

    _add_nearby_span_waypoints(graph, selected, anchor_ids=seeds, max_nodes=max_nodes)
    return list(selected)


def _context_node_budget(task: ResolutionTask) -> int:
    if _is_generated_handoff_task(task):
        return 16
    if _is_frontier_pair_task(task):
        return 36
    return 18


def _context_radius(task: ResolutionTask) -> int:
    if _is_generated_handoff_task(task):
        return 0
    if _is_frontier_pair_task(task):
        return 1
    return 2


def _is_frontier_pair_task(task: ResolutionTask) -> bool:
    return str(task.context.get("gap_pattern") or "").startswith("frontier_pair_")


def _is_generated_handoff_task(task: ResolutionTask) -> bool:
    diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(diagnostics, dict):
        return False
    return bool(
        diagnostics.get("object_state_handoff")
        or diagnostics.get("dynamic_dispatch_handoff")
        or diagnostics.get("dynamic_config_handoff")
    )


def _semantic_fact_node_ids_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
) -> list[str]:
    node_ids: list[str] = []
    for key in ("semantic_fact_ids", "support_semantic_fact_ids"):
        for fact_id in task.context.get(key, []) or []:
            fact = graph.semantic_facts.get(str(fact_id))
            if fact is None:
                continue
            node_ids.extend(node_id for node_id in fact.node_ids if node_id in graph.nodes)
    return list(dict.fromkeys(node_ids))


def _support_node_ids_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
) -> list[str]:
    return [
        node_id
        for node_id in [str(item) for item in task.context.get("support_node_ids", []) or []]
        if node_id in graph.nodes
    ]


def _add_nearby_span_waypoints(
    graph: ProgramFactGraph,
    selected: dict[str, None],
    *,
    anchor_ids: list[str],
    max_nodes: int,
    max_line_distance: int = 40,
    max_added: int = 12,
) -> None:
    if len(selected) >= max_nodes:
        return
    anchors = [
        graph.nodes[node_id]
        for node_id in anchor_ids
        if node_id in graph.nodes and graph.nodes[node_id].source_span is not None
    ]
    if not anchors:
        return
    candidates: list[tuple[int, int, str]] = []
    for node_id, node in graph.nodes.items():
        if node_id in selected or node.source_span is None:
            continue
        if not _is_graph_semantic_waypoint(graph, node):
            continue
        distance = _nearest_same_file_line_distance(node, anchors)
        if distance is None or distance > max_line_distance:
            continue
        waypoint_rank = 0 if node.kind == ProgramNodeKind.RETURN else 1
        candidates.append((waypoint_rank, distance, node_id))
    added = 0
    for _, _, node_id in sorted(candidates):
        selected[node_id] = None
        added += 1
        if len(selected) >= max_nodes:
            return
        if added >= max_added:
            return


def _nearest_same_file_line_distance(
    node: Any,
    anchors: list[Any],
) -> int | None:
    if node.source_span is None:
        return None
    distances = [
        abs(node.source_span.start_line - anchor.source_span.start_line)
        for anchor in anchors
        if anchor.source_span is not None
        and anchor.source_span.file_path == node.source_span.file_path
    ]
    return min(distances) if distances else None


def _add_dynamic_config_waypoints(
    graph: ProgramFactGraph,
    selected: dict[str, None],
    *,
    max_nodes: int,
    max_added: int = 16,
) -> None:
    if len(selected) >= max_nodes:
        return
    if not _graph_has_dynamic_config_scope(graph):
        return
    candidates: list[tuple[int, int, str]] = []
    for node_id, node in graph.nodes.items():
        if node_id in selected or node.source_span is None:
            continue
        score = _dynamic_config_waypoint_score(_node_text_for_prompt(node))
        if score <= 0:
            continue
        line = node.source_span.start_line
        candidates.append((-score, line, node_id))

    added = 0
    for _, _, node_id in sorted(candidates):
        selected[node_id] = None
        added += 1
        if len(selected) >= max_nodes:
            return
        if added >= max_added:
            return


def _graph_has_dynamic_config_scope(graph: ProgramFactGraph) -> bool:
    if int(graph.metadata.get("bounded_dynamic_config_scope_nodes") or 0) > 0:
        return True
    node_texts = [_node_text_for_prompt(node).lower() for node in graph.nodes.values()]
    token_sets = [set(_split_identifier_like(text)) for text in node_texts]
    has_execution = any(
        bool(tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS) or "exec(" in text or "eval(" in text
        for text, tokens in zip(node_texts, token_sets, strict=True)
    )
    has_config_input = any(bool(tokens & _DYNAMIC_CONFIG_INPUT_TOKENS) for tokens in token_sets)
    has_loader = any(bool(tokens & _DYNAMIC_CONFIG_LOADER_TOKENS) for tokens in token_sets)
    return has_execution and has_config_input and has_loader


def _dynamic_config_waypoint_score(text: str) -> int:
    lowered = text.lower()
    tokens = set(_split_identifier_like(lowered))
    score = 0
    score += 8 * len(tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS)
    score += 5 * len(tokens & _DYNAMIC_CONFIG_INPUT_TOKENS)
    score += 4 * len(tokens & _DYNAMIC_CONFIG_LOADER_TOKENS)
    if "exec(" in lowered or "eval(" in lowered:
        score += 8
    if tokens & _DYNAMIC_CONFIG_INPUT_TOKENS and tokens & _DYNAMIC_CONFIG_LOADER_TOKENS:
        score += 6
    if tokens & _DYNAMIC_CONFIG_INPUT_TOKENS and tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS:
        score += 6
    return score


def _node_payload(graph: ProgramFactGraph, node_id: str) -> dict[str, Any]:
    node = graph.nodes[node_id]
    return {
        "id": node.id,
        "kind": node.kind.value,
        "label": node.label,
        "is_source": node.id in graph.source_ids,
        "is_sink": node.id in graph.sink_ids,
        "confidence": node.confidence,
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
        "context_snippet": node.properties.get("context_snippet", ""),
        "properties": _prompt_properties(node.properties),
    }


def _prompt_properties(properties: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key in sorted(_PROMPT_PROPERTY_KEYS):
        if key not in properties:
            continue
        value = _compact_prompt_value(properties[key])
        if value not in ("", None, [], {}):
            compact[key] = value
    return compact


def _compact_prompt_value(value: Any) -> Any:
    if isinstance(value, str):
        return value[:260]
    if isinstance(value, int | float | bool) or value is None:
        return value
    if isinstance(value, list | tuple):
        result = [_compact_prompt_value(item) for item in value[:12]]
        return [item for item in result if item not in ("", None, [], {})]
    if isinstance(value, dict):
        compact: dict[str, Any] = {}
        for key in sorted(value, key=str)[:12]:
            item = _compact_prompt_value(value[key])
            if item not in ("", None, [], {}):
                compact[str(key)] = item
        return compact
    return str(value)[:160]


def _semantic_fact_cards(
    graph: ProgramFactGraph,
    context_nodes: list[str],
    task: ResolutionTask,
) -> list[dict[str, Any]]:
    wanted_ids = {
        str(item)
        for item in task.context.get("semantic_fact_ids", [])
        if str(item) in graph.semantic_facts
    }
    for node_id in context_nodes:
        for fact in graph.semantic_facts_for_node(node_id):
            wanted_ids.add(fact.id)
    cards: list[dict[str, Any]] = []
    for fact_id in sorted(wanted_ids):
        fact = graph.semantic_facts.get(fact_id)
        if fact is None:
            continue
        cards.append(
            {
                "id": fact.id,
                "kind": fact.kind.value,
                "node_ids": list(fact.node_ids),
                "edge_ids": list(fact.edge_ids),
                "source_span": fact.source_span.model_dump(mode="json") if fact.source_span else None,
                "properties": _prompt_properties(fact.properties),
            }
        )
    return cards[:16]


def _carrier_candidates(
    graph: ProgramFactGraph,
    node_ids: list[str],
) -> dict[str, list[dict[str, str]]]:
    source_candidates: list[dict[str, str]] = []
    target_candidates: list[dict[str, str]] = []
    for node_id in node_ids:
        node = graph.nodes[node_id]
        text = " ".join(
            [
                node.label or "",
                str(node.properties.get("context_snippet") or ""),
            ]
        ).lower()
        item = {
            "id": node.id,
            "snippet": str(node.properties.get("context_snippet") or ""),
        }
        if any(token in text for token in _CARRIER_SOURCE_TOKENS):
            source_candidates.append(item)
        if any(token in text for token in _CARRIER_TARGET_TOKENS):
            target_candidates.append(item)
    return {
        "source_side": source_candidates[:8],
        "target_side": target_candidates[:8],
    }


def _semantic_waypoint_candidates(
    graph: ProgramFactGraph,
    node_ids: list[str],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for node_id in node_ids:
        node = graph.nodes[node_id]
        if node.id in graph.source_ids or node.id in graph.sink_ids:
            continue
        if not _is_graph_semantic_waypoint(graph, node):
            continue
        candidates.append(
            {
                "id": node.id,
                "kind": node.kind.value,
                "label": node.label,
                "assignment_target": str(node.properties.get("assignment_target") or ""),
                "snippet": str(node.properties.get("context_snippet") or ""),
                "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
            }
        )
    candidates.sort(key=lambda item: (str(item["source_span"]), item["id"]))
    return candidates[:12]


def _endpoint_hints(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    context_nodes: list[str],
) -> dict[str, list[dict[str, Any]]]:
    context_set = set(context_nodes)
    task_nodes = [
        _endpoint_payload(graph, node_id)
        for node_id in task.graph_node_ids
        if node_id in graph.nodes
    ]
    same_line_nodes = _nodes_on_reference_lines(
        graph,
        context_set,
        [node_id for node_id in task.graph_node_ids if node_id in graph.nodes],
    )
    sink_argument_candidates = [
        item for item in _nodes_on_reference_lines(graph, context_set, graph.sink_ids)
        if item["id"] not in graph.sink_ids
    ]
    return_binding_candidates = [
        _endpoint_payload(graph, node_id)
        for node_id in context_nodes
        if graph.nodes[node_id].kind == ProgramNodeKind.RETURN
    ][:8]
    parameter_candidates = [
        _endpoint_payload(graph, node_id)
        for node_id in context_nodes
        if graph.nodes[node_id].kind == ProgramNodeKind.PARAMETER
    ][:8]
    mentioned_assignment_candidates = _mentioned_assignment_candidates(
        graph,
        task,
        context_nodes,
    )
    frontier_pair_endpoints = [
        _endpoint_payload(graph, node_id)
        for node_id in task.graph_node_ids[:2]
        if node_id in graph.nodes and str(task.context.get("gap_pattern", "")).startswith("frontier_pair_")
    ]
    return {
        "task_nodes": task_nodes[:8],
        "frontier_pair_endpoints": frontier_pair_endpoints,
        "same_line_nodes": same_line_nodes[:8],
        "return_binding_candidates": return_binding_candidates,
        "parameter_candidates": parameter_candidates,
        "sink_argument_candidates": sink_argument_candidates[:8],
        "mentioned_assignment_candidates": mentioned_assignment_candidates[:8],
    }


def _nodes_on_reference_lines(
    graph: ProgramFactGraph,
    context_set: set[str],
    reference_node_ids: list[str],
) -> list[dict[str, Any]]:
    references = [
        graph.nodes[node_id]
        for node_id in reference_node_ids
        if node_id in graph.nodes and graph.nodes[node_id].source_span is not None
    ]
    result: list[dict[str, Any]] = []
    searchable_ids = set(context_set)
    for node_id, node in graph.nodes.items():
        if node.source_span is None:
            continue
        if any(
            reference.source_span is not None
            and node.source_span.file_path == reference.source_span.file_path
            and node.source_span.start_line == reference.source_span.start_line
            for reference in references
        ):
            searchable_ids.add(node_id)
    for node_id in searchable_ids:
        node = graph.nodes[node_id]
        if node.source_span is None:
            continue
        if any(
            reference.source_span is not None
            and node.source_span.file_path == reference.source_span.file_path
            and node.source_span.start_line == reference.source_span.start_line
            for reference in references
        ):
            result.append(_endpoint_payload(graph, node_id))
    result.sort(key=lambda item: (_span_sort_key(item.get("source_span")), item["id"]))
    return result


def _endpoint_payload(graph: ProgramFactGraph, node_id: str) -> dict[str, Any]:
    node = graph.nodes[node_id]
    return {
        "id": node.id,
        "kind": node.kind.value,
        "label": node.label,
        "is_source": node.id in graph.source_ids,
        "is_sink": node.id in graph.sink_ids,
        "assignment_target": str(node.properties.get("assignment_target") or ""),
        "snippet": str(node.properties.get("context_snippet") or ""),
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
    }


def _mentioned_assignment_candidates(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    context_nodes: list[str],
) -> list[dict[str, Any]]:
    task_text = " ".join(
        _node_text_for_prompt(graph.nodes[node_id])
        for node_id in task.graph_node_ids
        if node_id in graph.nodes
    )
    if not task_text:
        return []
    result: list[dict[str, Any]] = []
    for node_id in context_nodes:
        node = graph.nodes[node_id]
        if node.kind != ProgramNodeKind.RETURN:
            continue
        assignment_target = str(node.properties.get("assignment_target") or "").strip()
        if not assignment_target:
            continue
        if _contains_identifier_like_token(task_text, assignment_target):
            result.append(_endpoint_payload(graph, node_id))
    result.sort(key=lambda item: (_span_sort_key(item.get("source_span")), item["id"]))
    return result


def _contains_identifier_like_token(text: str, token: str) -> bool:
    lowered = text.lower()
    token = token.lower()
    if not token:
        return False
    return any(part == token for part in _split_identifier_like(lowered))


def _split_identifier_like(text: str) -> list[str]:
    current: list[str] = []
    parts: list[str] = []
    for char in text:
        if char.isalnum():
            current.append(char)
            continue
        if current:
            parts.append("".join(current))
            current = []
    if current:
        parts.append("".join(current))
    return parts


def _span_sort_key(span: Any) -> tuple[str, int, int, int, int]:
    if not isinstance(span, dict):
        return ("", 0, 0, 0, 0)
    return (
        str(span.get("file_path") or ""),
        int(span.get("start_line") or 0),
        int(span.get("start_column") or 0),
        int(span.get("end_line") or 0),
        int(span.get("end_column") or 0),
    )


def _is_semantic_waypoint(
    kind: ProgramNodeKind,
    text: str,
    properties: dict[str, Any],
) -> bool:
    if kind in {ProgramNodeKind.RETURN, ProgramNodeKind.PARAMETER, ProgramNodeKind.FIELD}:
        return True
    if properties.get("assignment_target"):
        return True
    if kind != ProgramNodeKind.CALLSITE and "(" not in text and "." not in text:
        return False
    if kind == ProgramNodeKind.CALLSITE:
        return _contains_waypoint_token(text)
    return any(_contains_identifier_like_token(text, token) for token in _WAYPOINT_TOKENS)


def _contains_waypoint_token(text: str) -> bool:
    tokens = set(_split_identifier_like(text.lower()))
    return bool(tokens & set(_WAYPOINT_TOKENS))


def _is_graph_semantic_waypoint(graph: ProgramFactGraph, node: Any) -> bool:
    if _is_semantic_waypoint(node.kind, _node_text_for_prompt(node), node.properties):
        return True
    fact_kinds = {fact.kind for fact in graph.semantic_facts_for_node(node.id)}
    return bool(
        fact_kinds
        & {
            SemanticFactKind.ASSIGNMENT,
            SemanticFactKind.CALL,
            SemanticFactKind.FIELD_ACCESS,
            SemanticFactKind.PARAMETER,
            SemanticFactKind.CARRIER,
            SemanticFactKind.TEMPLATE,
            SemanticFactKind.DESERIALIZATION,
            SemanticFactKind.ITERATION,
        }
    )


def _retryable_rejection(reason: str) -> bool:
    return reason in {
        "invalid_json",
        "missing_relation",
        "missing_source_spans",
        "unknown_relation_source",
        "unknown_relation_target",
        "broad_carrier_direct_relation",
        "broad_sink_direct_relation",
        "broad_template_direct_relation",
        "broad_deserialization_direct_relation",
        "sink_task_must_target_sink",
        "broad_parameter_direct_relation",
        "invalid_call_argument_endpoint",
        "corridor_bridge_endpoint_mismatch",
        "invalid_evidence_schema",
        "missing_intermediate_support_spans",
    }


def _retry_instruction(reason: str) -> str:
    if reason == "invalid_json":
        return (
            "Return only one valid JSON object matching required_output. Do not "
            "include markdown fences, prose before the JSON, or extra keys."
        )
    if reason == "missing_source_spans":
        return "Include non-empty source_spans for every code span used by the evidence."
    if reason in {"unknown_relation_source", "unknown_relation_target"}:
        return "Use only node ids that appear in bounded_context.nodes or bounded_context.endpoint_hints."
    if reason == "broad_carrier_direct_relation":
        return (
            "Replace the broad end-to-end relation with a relation between "
            "carrier endpoint candidates, such as send/write/store to recv/read/load."
        )
    if reason == "broad_sink_direct_relation":
        return (
            "Replace the broad sink relation with the narrowest waypoint relation. "
            "Use semantic_waypoint_candidates and endpoint_hints; only connect to "
            "the sink when the source is the immediate same-line sink argument/value."
        )
    if reason == "broad_template_direct_relation":
        return (
            "Replace the broad end-to-end template relation with the narrow "
            "template construction/config endpoint to render endpoint relation."
        )
    if reason == "broad_deserialization_direct_relation":
        return (
            "Replace the broad end-to-end deserialization relation with the "
            "narrow decode/transform endpoint to dangerous load/eval/exec relation."
        )
    if reason == "sink_task_must_target_sink":
        return "For this sink task, set relation.target_id to the sink callsite and use the immediate sink argument/value as source."
    if reason == "broad_parameter_direct_relation":
        return (
            "For this call-argument task, do not jump to a far parameter or sink. "
            "Use same-line return/call-result endpoints or connect the upstream "
            "object/value to the task argument node."
        )
    if reason == "invalid_call_argument_endpoint":
        return (
            "For this call-argument task, do not use a callsite as the target. "
            "Target the same-line RETURN/call-result, or target the task argument "
            "from an upstream object/value."
        )
    if reason == "corridor_bridge_endpoint_mismatch":
        return (
            "This is a corridor bridge task. Use the selected "
            "frontier_pair endpoints exactly as relation.source_id and "
            "relation.target_id; do not substitute nearby local endpoints."
        )
    if reason == "missing_intermediate_support_spans":
        return (
            "The prior answer mentioned intermediate steps but omitted their "
            "support spans. Either split the task into adjacent narrow relations, "
            "or include source_spans copied from existing graph nodes for every "
            "intermediate variable, assignment, parameter, call handoff, and sink "
            "argument referenced by the evidence."
        )
    return "Repair the evidence so it satisfies required_output and uses existing graph node ids."


def _node_text_for_prompt(node: Any) -> str:
    return " ".join(
        [
            str(getattr(node, "label", "") or ""),
            str(getattr(node, "properties", {}).get("context_snippet") or ""),
            str(getattr(node, "properties", {}).get("span_text") or ""),
        ]
    ).lower()


def build_messages_for_task(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    prompt_template_version: str,
    feedback: Any | None = None,
) -> list[dict[str, str]]:
    context_nodes = _context_nodes_for_task(
        graph,
        task,
        max_nodes=_context_node_budget(task),
        radius=_context_radius(task),
    )
    neighborhood = [_node_payload(graph, node_id) for node_id in context_nodes]
    semantic_facts = _semantic_fact_cards(graph, context_nodes, task)
    relevant_edges = [
        {
            "id": edge.id,
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "kind": edge.kind.value,
            "confidence": edge.confidence,
        }
        for edge in graph.edges
        if edge.source_id in context_nodes and edge.target_id in context_nodes
    ][:20]
    carrier_candidates = _carrier_candidates(graph, context_nodes)
    waypoint_candidates = _semantic_waypoint_candidates(graph, context_nodes)
    endpoint_hints = _endpoint_hints(graph, task, context_nodes)
    policy = operator_policy_for_task(task)
    prompt = {
        "prompt_template_version": prompt_template_version,
        "goal": "Repair exactly one bounded static-analysis semantic gap.",
        "task": {
            "id": task.id,
            "language": task.language,
            "reason": task.reason,
            "gap_operator": policy.name,
            "kind": task.kind.value,
            "graph_node_ids": list(task.graph_node_ids),
            "priority_score": task.priority_score,
            "context": task.context,
        },
        "output_contract": {
            "status_values": ["resolved", "partial", "rejected"],
            "resolved_means": (
                "The missing relation is supported by existing graph node ids, "
                "semantic facts, and source spans. A missing static dataflow or "
                "call edge is expected here and is not by itself a reason for partial."
            ),
            "partial_means": (
                "The source context supports only part of the bounded relation, "
                "or the needed endpoint/waypoint node is absent from allowed_node_ids."
            ),
            "rejected_means": "The gap is noise, unsupported, or outside the provided bounded context.",
            "allowed_relation_kinds": sorted(kind.value for kind in policy.allowed_relation_kinds),
            "exact_endpoint_required": policy.exact_endpoint_required,
            "max_relations": policy.max_relations,
            "required_source_id": task.graph_node_ids[0] if policy.exact_endpoint_required and task.graph_node_ids else "",
            "required_target_id": (
                task.graph_node_ids[1]
                if policy.exact_endpoint_required and len(task.graph_node_ids) > 1
                else ""
            ),
        },
        "source_anchor_ids": list(graph.source_ids),
        "sink_anchor_ids": list(graph.sink_ids),
        "allowed_node_ids": sorted(context_nodes),
        "bounded_context": {
            "nodes": neighborhood,
            "static_edges": relevant_edges,
            "semantic_facts": semantic_facts,
            "carrier_endpoint_candidates": carrier_candidates,
            "semantic_waypoint_candidates": waypoint_candidates,
            "endpoint_hints": endpoint_hints,
        },
        "resolution_guidance": _resolution_guidance(task, policy),
        "required_output": {
            "status": "resolved|partial|rejected",
            "relation": {
                "kind": "call_resolution|dataflow|control|alias|lifecycle_entry|sanitizer|guard|framework_binding",
                "source_id": "existing graph node id",
                "target_id": "existing graph node id or null",
                "support_node_ids": "optional existing graph node ids for intermediate support",
            },
            "relations": _relations_output_instruction(policy.max_relations),
            "support_node_ids": "optional existing graph node ids shared by all returned relations",
            "confidence": "0.0..1.0",
            "evidence_text": "short source-grounded explanation",
            "source_spans": (
                "mandatory non-empty list of source spans copied from the "
                "endpoint nodes used by the relation; include every source, "
                "sink, and carrier endpoint span used in the evidence text"
            ),
            "limitations": "list of uncertainty notes",
            "missing_segments": "list required when status=partial",
            "boundary_notes": "list required when status=rejected",
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You repair one bounded static-analysis gap. Follow the "
                "instructions strictly: use only allowed node ids and "
                "provided semantic facts, return one JSON object, and do not "
                "treat the absence of an existing graph edge as failure when "
                "the provided source context supports the missing bounded "
                "relation. Reject or mark partial only when endpoint, waypoint, "
                "or source-span support is missing. Do not invent node ids, "
                "source code, edges, paths, or final finding conclusions."
            ),
        },
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    if feedback is not None:
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "previous_rejection": {
                            "reason": feedback.reason,
                            "details": feedback.details,
                        },
                        "retry_instruction": _retry_instruction(feedback.reason),
                    },
                    ensure_ascii=False,
                ),
            }
        )
    return messages


def _resolution_guidance(task: ResolutionTask, policy: Any) -> str:
    candidate_diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(candidate_diagnostics, dict):
        candidate_diagnostics = {}
    guidance = (
        "Resolve the narrowest missing semantic gap using only bounded_context. "
        "The graph edge is missing because this is a repair task; do not require "
        "an existing static edge if the provided nodes, semantic facts, and source "
        "spans support the relation. "
        "Do not output a full end-to-end chain. Prefer assignment/call-result "
        "waypoints, parameter bindings, carrier endpoints, and target argument "
        "candidates over broad shortcuts. source_spans is mandatory for every "
        "resolved relation."
    )
    exact_endpoint_guidance = ""
    if policy.exact_endpoint_required and len(task.graph_node_ids) >= 2:
        exact_endpoint_guidance = (
            " This task requires exact endpoints: relation.source_id must be "
            + f"{task.graph_node_ids[0]!r} and relation.target_id must be {task.graph_node_ids[1]!r}. "
            + "Return resolved when the source context supports this missing relation between those exact endpoints. "
            + "Return partial or rejected only when those exact endpoints are not semantically supportable or needed support nodes are absent."
        )
    if policy.name == "argument_parameter":
        return (
            guidance
            + " For frontier_pair_* tasks, use the two frontier endpoints exactly unless the output contract allows multiple relations."
            + " This task is about value/parameter binding. Use relation.kind=dataflow "
            "or alias. If the explanation involves an abstract/interface method and "
            "an overriding implementation, still encode the selected parameter-to-"
            "parameter handoff as dataflow between the two endpoint ids, not as "
            "call_resolution."
        )
    if policy.name == "state_carrier_handoff" and candidate_diagnostics.get("object_state_handoff"):
        return (
            guidance
            + exact_endpoint_guidance
            + " This task is about object state carried by a mutable receiver. "
            "The source endpoint is a value written through a receiver method; "
            "the target endpoint is the same receiver object passed to a later call. "
            "Use relation.kind=dataflow or alias between the exact endpoints, and "
            "use support_node_ids/source_spans to cite the receiver write and later receiver argument."
            " Return one compact JSON object only."
        )
    if policy.name == "dynamic_dispatch" and (
        task.context.get("support_node_ids")
        or candidate_diagnostics.get("dynamic_dispatch_handoff")
    ):
        return (
            guidance
            + exact_endpoint_guidance
            + " This task is about a framework/dynamic-dispatch handoff. Use relation.kind=call_resolution "
            "or framework_binding between the exact frontier endpoints. If the source endpoint is a wrapper-call "
            "argument and the target endpoint is the selected method parameter, relation.kind=dataflow is also valid. "
            "Include the provided support_node_ids when they show the wrapper call, implementation method, "
            "reflective lookup, or invoke site."
            " Return one compact JSON object only."
        )
    if policy.name in {"input_config_handoff", "execution_config_handoff"} and candidate_diagnostics.get("dynamic_config_handoff"):
        return (
            guidance
            + exact_endpoint_guidance
            + " This task is about a dynamic configuration-loading handoff. "
            "The source endpoint is externally controlled configuration/input; "
            "the target endpoint is a code execution or execution-configuration use. "
            "Use relation.kind=dataflow or alias between the exact endpoints and "
            "include support_node_ids/source_spans for validation, loader/factory/import, "
            "configuration object, and execution nodes when they are provided."
            " Return one compact JSON object only."
        )
    if exact_endpoint_guidance:
        return guidance + exact_endpoint_guidance
    if _is_frontier_pair_task(task):
        return (
            guidance
            + " For frontier_pair_* tasks, use the two frontier endpoints exactly unless the output contract allows multiple relations."
        )
    return guidance


def _relations_output_instruction(max_relations: int) -> str:
    if max_relations <= 1:
        return "Do not use relations; return exactly one relation object."
    return (
        f"optional list of at most {max_relations} narrow relation objects; use this "
        "instead of relation only when one task needs adjacent semantic hops"
    )
