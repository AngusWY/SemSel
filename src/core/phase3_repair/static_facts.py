from __future__ import annotations

from typing import Any

from core.phase2_selection.operator_registry import operator_spec_for_gap_operator
from core.phase3_repair.proof import uses_exact_task_endpoints
from core.phase1_pfg_extraction.pfg import OperatorEndpointPolicy, ProgramEdgeKind, ProgramFactGraph, ProgramNodeKind, ResolutionTask, SemanticFactKind


_LEGACY_REQUIRED_FACT_KINDS: dict[str, set[SemanticFactKind]] = {
    "assignment_update": {SemanticFactKind.ASSIGNMENT},
    "parameter_read": {SemanticFactKind.PARAMETER, SemanticFactKind.IDENTIFIER},
    "parameter_sink_argument": {SemanticFactKind.PARAMETER, SemanticFactKind.IDENTIFIER},
    "identifier_read": {SemanticFactKind.IDENTIFIER},
    "expression_operand": {SemanticFactKind.IDENTIFIER},
    "template_render": {SemanticFactKind.TEMPLATE},
    "deserialization": {SemanticFactKind.DESERIALIZATION},
}
_LEGACY_EXACT_PAIR_OPERATORS = {"sink_argument"}

_SOURCE_ROLES = set("argument arg callsite config construction decode decoded dispatch dispatch_site dynamic_call input iterable lhs payload producer result return resolved_resource send source store target template template_value transform write".split())
_TARGET_ROLES = set("argument callsite consume execute implementation load method_call parameter read receive received_payload render sink target use variable".split())
_LOW_VALUE_TOKENS = set("a an and arg args call data def get id in input item kwargs none obj return self str value values".split())


def semantic_facts_support_operator(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    operator: str,
    semantic_fact_ids: list[str],
) -> bool:
    facts = [graph.semantic_facts[fact_id] for fact_id in semantic_fact_ids if fact_id in graph.semantic_facts]
    kinds = {fact.kind for fact in facts}
    spec = operator_spec_for_gap_operator(operator)
    if spec is not None:
        required = set(spec.required_fact_kinds)
        return not required or bool(kinds & required)
    required = _LEGACY_REQUIRED_FACT_KINDS.get(operator)
    return True if required is None else bool(kinds & required)


def valid_static_semantic_fact_relation(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    operator: str,
    source: Any,
    target: Any,
) -> bool:
    if _exact_corridor_pair(task, source, target):
        return _operator_pair_is_supported(graph, operator, source, target)
    if _operator_requires_exact_pair(task, operator) and not _has_explicit_static_support(
        graph,
        operator,
        str(source.id),
        str(target.id),
    ):
        return False
    return _operator_pair_is_supported(graph, operator, source, target)


def _operator_requires_exact_pair(task: ResolutionTask, operator: str) -> bool:
    if str(task.context.get("endpoint_policy") or "") == "exact_frontier_pair":
        return True
    if not str(task.context.get("gap_pattern") or "").startswith("frontier_pair_"):
        return False
    spec = operator_spec_for_gap_operator(operator)
    if spec is not None:
        return spec.proof.endpoint_policy == OperatorEndpointPolicy.EXACT_FRONTIER_PAIR
    return operator in _LEGACY_EXACT_PAIR_OPERATORS


def _exact_corridor_pair(task: ResolutionTask, source: Any, target: Any) -> bool:
    return (
        str(task.context.get("candidate_origin") or "") == "phase2_candidate_gap"
        and source.id != target.id
        and uses_exact_task_endpoints(task, source_id=str(source.id), target_id=str(target.id))
        and source.source_span is not None
        and target.source_span is not None
    )


def _operator_pair_is_supported(
    graph: ProgramFactGraph,
    operator: str,
    source: Any,
    target: Any,
) -> bool:
    source_kinds = _fact_kinds(graph, source.id)
    target_kinds = _fact_kinds(graph, target.id)
    tokens_overlap = bool(_tokens_for_node(graph, source.id) & _tokens_for_node(graph, target.id))
    same_line_or_ordered = _same_file_ordered(source, target) or _same_source_line(source, target)

    if operator == "assignment_read":
        return _assignment_target_tokens(graph, source.id) & _tokens_for_node(graph, target.id) and same_line_or_ordered
    if operator == "assignment_update":
        return SemanticFactKind.ASSIGNMENT in source_kinds and same_line_or_ordered
    if operator == "call_argument_bridge":
        return SemanticFactKind.CALL in source_kinds and SemanticFactKind.PARAMETER in target_kinds
    if operator == "argument_parameter":
        if SemanticFactKind.CALL in source_kinds and SemanticFactKind.PARAMETER in target_kinds:
            return True
        if SemanticFactKind.PARAMETER in source_kinds and SemanticFactKind.PARAMETER in target_kinds:
            return _parameter_pair_matches(graph, source, target)
        if SemanticFactKind.PARAMETER in source_kinds and (
            SemanticFactKind.IDENTIFIER in target_kinds
            or SemanticFactKind.CALL in target_kinds
            or target.id in graph.sink_ids
        ):
            return (tokens_overlap or same_line_or_ordered) and (
                _has_source_role(graph, source.id)
                or _has_target_role(graph, target.id)
                or source.id in graph.source_ids
                or target.id in graph.sink_ids
            )
        return False
    if operator == "call_result":
        return SemanticFactKind.CALL in source_kinds and target.kind == ProgramNodeKind.RETURN and _same_source_line(source, target)
    if operator == "return_assignment":
        return SemanticFactKind.CALL in source_kinds and SemanticFactKind.ASSIGNMENT in target_kinds
    if operator in {"parameter_read", "parameter_sink_argument"}:
        return SemanticFactKind.PARAMETER in source_kinds and (
            SemanticFactKind.IDENTIFIER in target_kinds or target.id in graph.sink_ids
        ) and (tokens_overlap or same_line_or_ordered)
    if operator in {"identifier_read", "expression_operand"}:
        return SemanticFactKind.IDENTIFIER in source_kinds and (
            SemanticFactKind.IDENTIFIER in target_kinds or _same_source_line(source, target)
        ) and (tokens_overlap or _same_source_line(source, target))
    if operator == "iteration_flow":
        return _has_role(graph, source.id, {"iterable"}) and _has_role(graph, target.id, {"variable"})
    if operator in {"carrier_handoff", "state_carrier_handoff"}:
        return bool(_channels(graph, source.id) & _channels(graph, target.id)) or tokens_overlap
    if operator in {"dynamic_dispatch", "receiver_method_dispatch"}:
        return tokens_overlap or bool(_dispatch_keys(graph, source.id) & _dispatch_keys(graph, target.id))
    if operator in {
        "helper_result_continuity",
        "resource_use_continuity",
        "resource_path_derivation",
        "method_argument_passthrough",
        "callable_argument_passthrough",
        "wrapper_call_passthrough",
    }:
        return tokens_overlap or (_has_source_role(graph, source.id) and _has_target_role(graph, target.id))
    if operator in {"template_provenance", "template_render"}:
        return (
            SemanticFactKind.TEMPLATE in source_kinds
            and SemanticFactKind.TEMPLATE in target_kinds
            and (tokens_overlap or _has_source_role(graph, source.id) and _has_target_role(graph, target.id))
        )
    if operator in {"execution_config_handoff", "input_config_handoff", "artifact_slot_materialization", "deserialization"}:
        return tokens_overlap or bool(
            (source_kinds | target_kinds)
            & {SemanticFactKind.DESERIALIZATION, SemanticFactKind.TEMPLATE, SemanticFactKind.CARRIER}
        )
    if operator == "object_state":
        return SemanticFactKind.FIELD_ACCESS in source_kinds and SemanticFactKind.FIELD_ACCESS in target_kinds and tokens_overlap
    if operator == "sink_argument":
        return target.id in graph.sink_ids or _same_source_line(source, target)
    if operator in {"corridor_bridge", "sink_semantics"}:
        return _has_source_role(graph, source.id) and _has_target_role(graph, target.id)
    return tokens_overlap or _has_source_role(graph, source.id) and _has_target_role(graph, target.id)


def _has_explicit_static_support(
    graph: ProgramFactGraph,
    operator: str,
    source_id: str,
    target_id: str,
) -> bool:
    expected_families = {
        "call_argument_bridge": {"call_argument_to_parameter"},
        "argument_parameter": {"call_argument_to_parameter"},
    }.get(operator)
    if not expected_families:
        return False
    for edge in graph.edges:
        if edge.source_id != source_id or edge.target_id != target_id:
            continue
        if edge.kind != ProgramEdgeKind.DATAFLOW:
            continue
        if str(edge.properties.get("edge_family") or "") in expected_families:
            return True
    return False


def _parameter_pair_matches(graph: ProgramFactGraph, source: Any, target: Any) -> bool:
    source_names, source_indexes = _parameter_names_and_indexes(graph, source)
    target_names, target_indexes = _parameter_names_and_indexes(graph, target)
    if source_names and target_names and source_names & target_names:
        return True
    if source_indexes and target_indexes and source_indexes & target_indexes:
        source_scope = str(source.properties.get("scope_name") or "")
        target_scope = str(target.properties.get("scope_name") or "")
        return not source_scope or not target_scope or source_scope == target_scope
    return False


def _parameter_names_and_indexes(graph: ProgramFactGraph, node: Any) -> tuple[set[str], set[int]]:
    names: set[str] = set()
    indexes: set[int] = set()
    for value in (
        node.properties.get("parameter_name"),
        node.properties.get("symbol"),
        node.label,
    ):
        text = str(value or "").strip()
        if text:
            parts = _tokens_from_value(text)
            names.update(part for part in parts if part not in _LOW_VALUE_TOKENS)
    index = _optional_int(node.properties.get("parameter_index"))
    if index is not None:
        indexes.add(index)
    for fact in graph.semantic_facts_for_node(node.id, kind=SemanticFactKind.PARAMETER):
        for key in ("parameter_name", "name"):
            text = str(fact.properties.get(key) or "").strip()
            if text:
                names.update(part for part in _tokens_from_value(text) if part not in _LOW_VALUE_TOKENS)
        fact_index = _optional_int(fact.properties.get("parameter_index"))
        if fact_index is not None:
            indexes.add(fact_index)
    return names, indexes


def _fact_kinds(graph: ProgramFactGraph, node_id: str) -> set[SemanticFactKind]:
    return {fact.kind for fact in graph.semantic_facts_for_node(node_id)}


def _tokens_for_node(graph: ProgramFactGraph, node_id: str) -> set[str]:
    tokens: set[str] = set()
    for fact in graph.semantic_facts_for_node(node_id):
        tokens.update(_tokens_from_value(fact.properties))
    node = graph.nodes.get(node_id)
    if node is not None:
        tokens.update(_tokens_from_value(node.label))
        tokens.update(_tokens_from_value(node.properties.get("span_text")))
    return {token for token in tokens if len(token) >= 2 and token not in _LOW_VALUE_TOKENS}


def _tokens_from_value(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        tokens: set[str] = set()
        for item in value.values():
            tokens.update(_tokens_from_value(item))
        return tokens
    if isinstance(value, (list, tuple, set, frozenset)):
        tokens: set[str] = set()
        for item in value:
            tokens.update(_tokens_from_value(item))
        return tokens
    text = str(value)
    token = []
    tokens: set[str] = set()
    for char in text:
        if char.isalnum() or char == "_":
            token.append(char)
        elif token:
            raw_token = "".join(token)
            tokens.add(raw_token.lower())
            tokens.update(_camel_case_parts(raw_token))
            token.clear()
    if token:
        raw_token = "".join(token)
        tokens.add(raw_token.lower())
        tokens.update(_camel_case_parts(raw_token))
    return tokens


def _camel_case_parts(token: str) -> set[str]:
    parts: set[str] = set()
    current = []
    for index, char in enumerate(token):
        if index > 0 and char.isupper() and current:
            parts.add("".join(current).lower())
            current = [char]
        else:
            current.append(char)
    if current:
        parts.add("".join(current).lower())
    return {part for part in parts if len(part) >= 2}


def _assignment_target_tokens(graph: ProgramFactGraph, node_id: str) -> set[str]:
    tokens: set[str] = set()
    for fact in graph.semantic_facts_for_node(node_id, kind=SemanticFactKind.ASSIGNMENT):
        tokens.update(_tokens_from_value(fact.properties.get("target")))
        tokens.update(_tokens_from_value(fact.properties.get("lhs_tokens")))
    return tokens


def _roles(graph: ProgramFactGraph, node_id: str) -> set[str]:
    roles: set[str] = set()
    for fact in graph.semantic_facts_for_node(node_id):
        for key in ("role", "resource_role", "semantic_role", "side"):
            value = fact.properties.get(key)
            if value:
                roles.add(str(value).strip().lower())
    return roles


def _has_role(graph: ProgramFactGraph, node_id: str, roles: set[str]) -> bool:
    return bool(_roles(graph, node_id) & roles)


def _has_source_role(graph: ProgramFactGraph, node_id: str) -> bool:
    return bool(_roles(graph, node_id) & _SOURCE_ROLES) or node_id in graph.source_ids


def _has_target_role(graph: ProgramFactGraph, node_id: str) -> bool:
    return bool(_roles(graph, node_id) & _TARGET_ROLES) or node_id in graph.sink_ids


def _channels(graph: ProgramFactGraph, node_id: str) -> set[str]:
    values: set[str] = set()
    for fact in graph.semantic_facts_for_node(node_id):
        for key in ("channel", "channels", "key", "keys"):
            values.update(_tokens_from_value(fact.properties.get(key)))
    return values


def _dispatch_keys(graph: ProgramFactGraph, node_id: str) -> set[str]:
    values: set[str] = set()
    for fact in graph.semantic_facts_for_node(node_id, kind=SemanticFactKind.CALL):
        values.update(_tokens_from_value(fact.properties.get("dispatch_key")))
        values.update(_tokens_from_value(fact.properties.get("receiver_tokens")))
    return values


def _same_source_line(source: Any, target: Any) -> bool:
    return (
        source.source_span is not None
        and target.source_span is not None
        and source.source_span.file_path == target.source_span.file_path
        and source.source_span.start_line == target.source_span.start_line
    )


def _same_file_ordered(source: Any, target: Any) -> bool:
    return (
        source.source_span is not None
        and target.source_span is not None
        and source.source_span.file_path == target.source_span.file_path
        and source.source_span.start_line <= target.source_span.start_line
    )


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
