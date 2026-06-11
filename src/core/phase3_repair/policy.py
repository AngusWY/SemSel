from __future__ import annotations

from dataclasses import dataclass

from core.phase2_selection.operator_registry import operator_spec_for_gap_operator
from core.phase1_pfg_extraction.pfg import EvidenceRelationKind, OperatorEndpointPolicy, ResolutionTask


@dataclass(frozen=True)
class OperatorPolicy:
    name: str
    allowed_relation_kinds: set[EvidenceRelationKind]
    exact_endpoint_required: bool = False
    max_relations: int = 3
    strict_allowed: bool = True


_DATAFLOW_LIKE = {EvidenceRelationKind.DATAFLOW, EvidenceRelationKind.ALIAS}

_LEGACY_DATAFLOW_OPERATORS = {
    "assignment_update",
    "expression_operand",
    "identifier_read",
    "parameter_read",
    "parameter_sink_argument",
}


def operator_policy_for_task(task: ResolutionTask) -> OperatorPolicy:
    operator = gap_operator_for_task(task)
    spec = operator_spec_for_gap_operator(operator)
    if spec is not None:
        return OperatorPolicy(
            name=spec.gap_operator,
            allowed_relation_kinds=set(spec.proof.allowed_relation_kinds),
            exact_endpoint_required=(
                spec.proof.endpoint_policy == OperatorEndpointPolicy.EXACT_FRONTIER_PAIR
            ),
            max_relations=spec.proof.max_relations,
            strict_allowed=spec.strict_allowed,
        )
    return _legacy_operator_policy(task, operator)


def _legacy_operator_policy(task: ResolutionTask, operator: str) -> OperatorPolicy:
    if operator == "sink_argument":
        return OperatorPolicy(operator, _DATAFLOW_LIKE, exact_endpoint_required=True, max_relations=1)
    if operator in _LEGACY_DATAFLOW_OPERATORS:
        return OperatorPolicy(operator, _DATAFLOW_LIKE)
    if operator == "call_resolution":
        return OperatorPolicy(operator, {EvidenceRelationKind.CALL_RESOLUTION, EvidenceRelationKind.DATAFLOW})
    if operator == "framework_binding":
        return OperatorPolicy(operator, {EvidenceRelationKind.FRAMEWORK_BINDING, EvidenceRelationKind.DATAFLOW})
    if operator == "lifecycle_entry":
        return OperatorPolicy(operator, {EvidenceRelationKind.LIFECYCLE_ENTRY, EvidenceRelationKind.CONTROL})
    if operator == "low_confidence_static_relation":
        return OperatorPolicy(operator, _DATAFLOW_LIKE | {EvidenceRelationKind.CALL_RESOLUTION})
    if str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return OperatorPolicy(operator, _DATAFLOW_LIKE, exact_endpoint_required=True, max_relations=1)
    return OperatorPolicy(
        operator,
        _DATAFLOW_LIKE | {EvidenceRelationKind.CALL_RESOLUTION, EvidenceRelationKind.CONTROL},
    )


def gap_operator_for_task(task: ResolutionTask) -> str:
    operator = task.context.get("gap_operator")
    if operator:
        return str(operator)
    pattern = str(task.context.get("gap_pattern") or task.kind.value)
    mapping = {
        "frontier_pair_assignment_read": "assignment_read",
        "return_to_assignee_binding": "assignment_read",
        "frontier_pair_field_write_read": "object_state",
        "frontier_pair_expression_operand": "expression_operand",
        "frontier_pair_identifier_to_read": "identifier_read",
        "frontier_pair_parameter_to_read": "parameter_read",
        "frontier_pair_iteration_to_element": "iteration_flow",
        "frontier_pair_assignment_update": "assignment_update",
        "frontier_pair_argument_to_return": "call_result",
        "call_argument_value_binding": "call_result",
        "frontier_pair_call_argument_bridge": "call_argument_bridge",
        "frontier_pair_return_assignment": "return_assignment",
        "frontier_pair_argument_to_parameter": "argument_parameter",
        "argument_to_parameter_binding": "argument_parameter",
        "frontier_pair_parameter_to_sink_argument": "parameter_sink_argument",
        "frontier_pair_sink_argument_to_sink": "sink_argument",
        "frontier_pair_state_carrier_handoff": "state_carrier_handoff",
        "frontier_pair_dynamic_dispatch": "dynamic_dispatch",
        "frontier_pair_callable_argument_passthrough": "callable_argument_passthrough",
        "frontier_pair_wrapper_call_passthrough": "wrapper_call_passthrough",
        "frontier_pair_receiver_method_dispatch": "receiver_method_dispatch",
        "frontier_pair_resource_path_derivation": "resource_path_derivation",
        "frontier_pair_method_argument_passthrough": "method_argument_passthrough",
        "frontier_pair_helper_result_continuity": "helper_result_continuity",
        "frontier_pair_resource_use_continuity": "resource_use_continuity",
        "frontier_pair_template_provenance": "template_provenance",
        "frontier_pair_artifact_slot_materialization": "artifact_slot_materialization",
        "frontier_pair_execution_config_handoff": "execution_config_handoff",
        "frontier_pair_input_config_handoff": "input_config_handoff",
        "frontier_pair_corridor_bridge": "corridor_bridge",
        "template_or_deserialization_semantics": "sink_semantics",
        "unresolved_call_target": "call_resolution",
    }
    if pattern in mapping:
        return mapping[pattern]
    if any(token in pattern for token in ("carrier", "handoff", "send_receive")):
        return "carrier_handoff"
    if "template" in pattern:
        return "template_render"
    if "deserialize" in pattern or "deserialization" in pattern:
        return "deserialization"
    return pattern
