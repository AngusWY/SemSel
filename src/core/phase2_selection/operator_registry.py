from __future__ import annotations

from typing import Any

from core.phase1_pfg_extraction.pfg import (
    EndpointMatchSpec,
    EvidenceAdmissionTier,
    EvidenceProofGranularity,
    EvidenceRelationKind,
    OperatorEndpointPolicy,
    OperatorProofSpec,
    OperatorSelectionSpec,
    OperatorSpec,
    ResolutionTaskKind,
    SemanticFactKind,
    SemanticRelationFamily,
)

_DATAFLOW_LIKE = (EvidenceRelationKind.DATAFLOW, EvidenceRelationKind.ALIAS)

_OPERATOR_FAMILIES: tuple[str, ...] = (
    "assignment_binding",
    "call_binding",
    "call_argument_bridge",
    "return_assignment_bridge",
    "parameter_binding",
    "field_state",
    "carrier_handoff",
    "state_carrier_handoff",
    "dynamic_dispatch_binding",
    "callable_argument_passthrough",
    "wrapper_call_passthrough",
    "receiver_method_dispatch",
    "resource_path_derivation",
    "method_argument_passthrough",
    "helper_result_continuity",
    "resource_use_continuity",
    "template_provenance",
    "artifact_slot_materialization",
    "execution_config_handoff",
    "input_config_handoff",
    "iteration_binding",
    "semantic_marker",
    "guard_or_sanitizer",
    "generic_corridor_bridge",
    "diagnostic_missing_fact",
)

_RELATION_FAMILIES: dict[str, SemanticRelationFamily] = {
    "assignment_binding": SemanticRelationFamily.VALUE_FLOW,
    "call_binding": SemanticRelationFamily.RETURN_BINDING,
    "call_argument_bridge": SemanticRelationFamily.ARGUMENT_BINDING,
    "return_assignment_bridge": SemanticRelationFamily.RETURN_BINDING,
    "parameter_binding": SemanticRelationFamily.ARGUMENT_BINDING,
    "field_state": SemanticRelationFamily.STATE_TRANSFER,
    "carrier_handoff": SemanticRelationFamily.VALUE_FLOW,
    "state_carrier_handoff": SemanticRelationFamily.STATE_TRANSFER,
    "dynamic_dispatch_binding": SemanticRelationFamily.DISPATCH_BINDING,
    "callable_argument_passthrough": SemanticRelationFamily.ARGUMENT_BINDING,
    "wrapper_call_passthrough": SemanticRelationFamily.ARGUMENT_BINDING,
    "receiver_method_dispatch": SemanticRelationFamily.RETURN_BINDING,
    "resource_path_derivation": SemanticRelationFamily.RESOURCE_BINDING,
    "method_argument_passthrough": SemanticRelationFamily.ARGUMENT_BINDING,
    "helper_result_continuity": SemanticRelationFamily.RETURN_BINDING,
    "resource_use_continuity": SemanticRelationFamily.RESOURCE_BINDING,
    "template_provenance": SemanticRelationFamily.TEMPLATE_BINDING,
    "artifact_slot_materialization": SemanticRelationFamily.RESOURCE_BINDING,
    "execution_config_handoff": SemanticRelationFamily.CONFIG_BINDING,
    "input_config_handoff": SemanticRelationFamily.CONFIG_BINDING,
    "iteration_binding": SemanticRelationFamily.VALUE_FLOW,
    "semantic_marker": SemanticRelationFamily.VALUE_FLOW,
    "guard_or_sanitizer": SemanticRelationFamily.VALUE_FLOW,
    "generic_corridor_bridge": SemanticRelationFamily.VALUE_FLOW,
    "diagnostic_missing_fact": SemanticRelationFamily.VALUE_FLOW,
}

_GAP_OPERATORS: dict[str, str] = {
    "assignment_binding": "assignment_read",
    "call_binding": "call_result",
    "call_argument_bridge": "call_argument_bridge",
    "return_assignment_bridge": "return_assignment",
    "parameter_binding": "argument_parameter",
    "field_state": "object_state",
    "carrier_handoff": "carrier_handoff",
    "state_carrier_handoff": "state_carrier_handoff",
    "dynamic_dispatch_binding": "dynamic_dispatch",
    "callable_argument_passthrough": "callable_argument_passthrough",
    "wrapper_call_passthrough": "wrapper_call_passthrough",
    "receiver_method_dispatch": "receiver_method_dispatch",
    "resource_path_derivation": "resource_path_derivation",
    "method_argument_passthrough": "method_argument_passthrough",
    "helper_result_continuity": "helper_result_continuity",
    "resource_use_continuity": "resource_use_continuity",
    "template_provenance": "template_provenance",
    "artifact_slot_materialization": "artifact_slot_materialization",
    "execution_config_handoff": "execution_config_handoff",
    "input_config_handoff": "input_config_handoff",
    "iteration_binding": "iteration_flow",
    "semantic_marker": "sink_semantics",
    "guard_or_sanitizer": "guard",
    "generic_corridor_bridge": "corridor_bridge",
    "diagnostic_missing_fact": "missing_semantic_fact",
}

_GAP_PATTERNS: dict[str, str] = {
    family: f"frontier_pair_{_GAP_OPERATORS[family]}"
    for family in _OPERATOR_FAMILIES
}
_GAP_PATTERNS.update(
    {
        "call_binding": "frontier_pair_argument_to_return",
        "parameter_binding": "frontier_pair_argument_to_parameter",
        "field_state": "frontier_pair_field_write_read",
        "dynamic_dispatch_binding": "frontier_pair_dynamic_dispatch",
        "iteration_binding": "frontier_pair_iteration_to_element",
        "semantic_marker": "frontier_pair_semantic_marker",
        "guard_or_sanitizer": "frontier_pair_guard_or_sanitizer",
        "generic_corridor_bridge": "frontier_pair_corridor_bridge",
        "diagnostic_missing_fact": "frontier_pair_diagnostic_missing_fact",
    }
)

_PRIORITIES: dict[str, float] = {
    "carrier_handoff": 1.0,
    "state_carrier_handoff": 1.0,
    "semantic_marker": 0.98,
    "field_state": 0.95,
    "callable_argument_passthrough": 0.955,
    "wrapper_call_passthrough": 0.952,
    "receiver_method_dispatch": 0.948,
    "input_config_handoff": 0.945,
    "helper_result_continuity": 0.94,
    "method_argument_passthrough": 0.938,
    "resource_use_continuity": 0.935,
    "resource_path_derivation": 0.933,
    "dynamic_dispatch_binding": 0.93,
    "template_provenance": 0.925,
    "artifact_slot_materialization": 0.923,
    "execution_config_handoff": 0.925,
    "call_argument_bridge": 0.92,
    "parameter_binding": 0.9,
    "return_assignment_bridge": 0.88,
    "call_binding": 0.85,
    "assignment_binding": 0.8,
    "iteration_binding": 0.75,
    "generic_corridor_bridge": 0.35,
    "guard_or_sanitizer": 0.25,
    "diagnostic_missing_fact": 0.05,
}

_CAPS: dict[str, int] = {
    "call_argument_bridge": 3,
    "return_assignment_bridge": 3,
    "input_config_handoff": 4,
    "dynamic_dispatch_binding": 4,
    "state_carrier_handoff": 4,
}

_EXACT_ENDPOINT_OPERATORS = {
    "generic_corridor_bridge",
    "carrier_handoff",
    "state_carrier_handoff",
    "field_state",
    "call_argument_bridge",
    "return_assignment_bridge",
    "dynamic_dispatch_binding",
    "callable_argument_passthrough",
    "wrapper_call_passthrough",
    "receiver_method_dispatch",
    "resource_path_derivation",
    "method_argument_passthrough",
    "helper_result_continuity",
    "resource_use_continuity",
    "template_provenance",
    "artifact_slot_materialization",
    "execution_config_handoff",
    "input_config_handoff",
}

_REQUIRED_FACT_KINDS: dict[str, tuple[SemanticFactKind, ...]] = {
    "assignment_binding": (SemanticFactKind.ASSIGNMENT, SemanticFactKind.IDENTIFIER),
    "call_binding": (SemanticFactKind.CALL,),
    "call_argument_bridge": (SemanticFactKind.CALL, SemanticFactKind.PARAMETER),
    "return_assignment_bridge": (SemanticFactKind.CALL, SemanticFactKind.ASSIGNMENT),
    "parameter_binding": (SemanticFactKind.PARAMETER,),
    "field_state": (SemanticFactKind.FIELD_ACCESS,),
    "carrier_handoff": (SemanticFactKind.CARRIER,),
    "state_carrier_handoff": (SemanticFactKind.CARRIER,),
    "dynamic_dispatch_binding": (SemanticFactKind.CALL,),
    "helper_result_continuity": (SemanticFactKind.CALL,),
    "resource_use_continuity": (SemanticFactKind.CALL, SemanticFactKind.IDENTIFIER),
    "template_provenance": (SemanticFactKind.TEMPLATE,),
    "artifact_slot_materialization": (
        SemanticFactKind.CALL,
        SemanticFactKind.PARAMETER,
        SemanticFactKind.IDENTIFIER,
        SemanticFactKind.TEMPLATE,
    ),
    "execution_config_handoff": (
        SemanticFactKind.CALL,
        SemanticFactKind.PARAMETER,
        SemanticFactKind.IDENTIFIER,
        SemanticFactKind.TEMPLATE,
        SemanticFactKind.DESERIALIZATION,
    ),
    "input_config_handoff": (
        SemanticFactKind.CALL,
        SemanticFactKind.PARAMETER,
        SemanticFactKind.IDENTIFIER,
        SemanticFactKind.CARRIER,
        SemanticFactKind.TEMPLATE,
        SemanticFactKind.DESERIALIZATION,
    ),
    "iteration_binding": (SemanticFactKind.ITERATION,),
}


def operator_spec_for_candidate_operator(operator: Any) -> OperatorSpec:
    return DEFAULT_OPERATOR_SPECS[_family_key(operator)]


def operator_spec_for_gap_operator(gap_operator: str) -> OperatorSpec | None:
    return _SPECS_BY_GAP_OPERATOR.get(gap_operator.strip())


def operator_priority_for_candidate_operator(operator: Any, default: float = 0.1) -> float:
    spec = DEFAULT_OPERATOR_SPECS.get(_family_key(operator))
    return spec.selection.priority if spec is not None else default


def operator_cap_for_candidate_operator(operator: Any) -> int | None:
    spec = DEFAULT_OPERATOR_SPECS.get(_family_key(operator))
    return spec.selection.cap if spec is not None else None


def _build_default_specs() -> dict[str, OperatorSpec]:
    return {
        family: _make_spec(family)
        for family in _OPERATOR_FAMILIES
    }


def _make_spec(family: str) -> OperatorSpec:
    candidate_only = family == "generic_corridor_bridge"
    diagnostic_only = family == "diagnostic_missing_fact"
    return OperatorSpec(
        family=family,
        gap_operator=_GAP_OPERATORS[family],
        gap_pattern=_GAP_PATTERNS[family],
        reason=_reason_for_operator(family),
        relation_family=_RELATION_FAMILIES[family],
        task_kind=_task_kind_for_operator(family),
        source=_endpoint_spec(family, side="source"),
        target=_endpoint_spec(family, side="target"),
        required_fact_kinds=_REQUIRED_FACT_KINDS.get(family, ()),
        selection=OperatorSelectionSpec(
            priority=_PRIORITIES.get(family, 0.1),
            cap=_CAPS.get(family),
            candidate_only=candidate_only,
        ),
        proof=OperatorProofSpec(
            endpoint_policy=_endpoint_policy(family),
            expected_granularity=(
                EvidenceProofGranularity.GENERIC_SUMMARY
                if candidate_only
                else EvidenceProofGranularity.EXACT_STEP
            ),
            expected_admission_tier=(
                EvidenceAdmissionTier.CANDIDATE
                if candidate_only
                else EvidenceAdmissionTier.STRICT
            ),
            residual_gap_policy="candidate_only" if candidate_only else "must_be_empty",
            max_relations=1,
            allowed_relation_kinds=_allowed_relation_kinds(family),
        ),
        validator_name=_GAP_OPERATORS[family],
        strict_allowed=not candidate_only and not diagnostic_only,
    )


def _task_kind_for_operator(family: str) -> ResolutionTaskKind:
    if family == "guard_or_sanitizer":
        return ResolutionTaskKind.SANITIZER_OR_GUARD
    if family == "dynamic_dispatch_binding":
        return ResolutionTaskKind.FRAMEWORK_BINDING
    if family in {"semantic_marker", "diagnostic_missing_fact"}:
        return ResolutionTaskKind.IMPLICIT_FLOW
    if family == "call_binding":
        return ResolutionTaskKind.UNRESOLVED_CALL
    return ResolutionTaskKind.ALIAS_OR_OBJECT_FLOW


def _endpoint_policy(family: str) -> OperatorEndpointPolicy:
    if family == "diagnostic_missing_fact":
        return OperatorEndpointPolicy.DIAGNOSTIC_ONLY
    if family in _EXACT_ENDPOINT_OPERATORS:
        return OperatorEndpointPolicy.EXACT_FRONTIER_PAIR
    return OperatorEndpointPolicy.FRONTIER_WITH_WAYPOINT


def _allowed_relation_kinds(family: str) -> tuple[EvidenceRelationKind, ...]:
    if family == "dynamic_dispatch_binding":
        return (
            EvidenceRelationKind.FRAMEWORK_BINDING,
            EvidenceRelationKind.CALL_RESOLUTION,
            EvidenceRelationKind.DATAFLOW,
        )
    if family == "guard_or_sanitizer":
        return (
            EvidenceRelationKind.GUARD,
            EvidenceRelationKind.SANITIZER,
            EvidenceRelationKind.DATAFLOW,
        )
    return _DATAFLOW_LIKE


def _reason_for_operator(family: str) -> str:
    if family == "generic_corridor_bridge":
        return "resolve generic source-to-sink corridor bridge"
    if family == "diagnostic_missing_fact":
        return "diagnose missing semantic facts for corridor cut"
    return f"resolve {family.replace('_', ' ')} corridor cut"


def _endpoint_spec(family: str, *, side: str) -> EndpointMatchSpec:
    roles_by_operator = {
        "callable_argument_passthrough": (
            ("callable_argument", "callback_argument", "callback"),
            ("callable_invocation", "callback_invocation", "invocation", "call"),
            ("callable", "semantic"),
        ),
        "wrapper_call_passthrough": (
            ("wrapper_input", "wrapped_argument", "input", "request_payload"),
            ("wrapper_invocation", "callback_invocation", "callable_invocation", "invoke"),
            ("callable", "semantic"),
        ),
        "receiver_method_dispatch": (
            ("receiver_property", "receiver", "property", "field"),
            ("method_call", "delegated_call", "call", "invoke"),
            ("receiver",),
        ),
        "method_argument_passthrough": (
            ("argument", "parameter", "method_argument", "input"),
            ("delegated_call", "method_call", "sink", "argument", "use", "consume"),
            ("method_argument", "semantic"),
        ),
        "resource_path_derivation": (
            ("resource_name", "resource_identifier", "path_input", "parameter", "input", "iteration_variable", "variable"),
            ("path_derivation", "resolved_resource", "resource_path", "path", "sink", "use"),
            ("resource",),
        ),
        "resource_use_continuity": (
            ("resolve", "resolver", "resolved_resource"),
            ("sink", "sink_call", "dangerous_call", "argument", "receiver", "read", "use", "consume"),
            ("resource",),
        ),
        "template_provenance": (
            ("template_value",),
            ("template_value", "render", "sink", "argument", "use", "consume"),
            ("template",),
        ),
        "artifact_slot_materialization": (
            ("input", "request_payload", "template_value", "config", "execution_config", "artifact_slot", "parameter"),
            ("path_input", "resource_identifier", "resource_name", "resolved_resource", "sink", "use", "consume"),
            ("artifact", "semantic"),
        ),
        "execution_config_handoff": (
            ("code_value", "template_value", "serialized_value", "config", "execution_config"),
            ("sink", "dangerous_call", "execute", "render", "deserialize", "load"),
            ("semantic", "config"),
        ),
        "input_config_handoff": (
            ("input", "request", "request_payload", "payload", "body", "form", "upload", "parameter", "user_input", "node_input", "config"),
            ("config", "execution_config", "execute", "dispatch", "invoke", "sink", "sink_call", "dangerous_call", "use", "consume", "request"),
            ("config", "semantic"),
        ),
    }
    roles = roles_by_operator.get(family)
    if roles is None:
        return EndpointMatchSpec()
    source_roles, target_roles, token_spaces = roles
    categories = {
        "artifact_slot_materialization": (
            ("external_input_value", "request_payload", "execution_config", "mapping_like_container", "template_value"),
            ("resource_value", "template_value"),
        ),
        "execution_config_handoff": (
            ("code_value", "template_value", "serialized_value"),
            ("code_value", "template_value", "execution_config", "deserialization_config"),
        ),
        "input_config_handoff": (
            ("request_payload", "user_input", "input_object", "uploaded_file"),
            ("execution_config", "request_config", "tool_config", "model_config", "template_config", "resource_config"),
        ),
    }.get(family, ((), ()))
    return EndpointMatchSpec(
        roles=source_roles if side == "source" else target_roles,
        categories=categories[0] if side == "source" else categories[1],
        token_spaces=token_spaces,
    )


def _family_key(operator: Any) -> str:
    return str(getattr(operator, "value", operator)).strip()


DEFAULT_OPERATOR_SPECS: dict[str, OperatorSpec] = _build_default_specs()
_SPECS_BY_GAP_OPERATOR: dict[str, OperatorSpec] = {
    spec.gap_operator: spec
    for spec in DEFAULT_OPERATOR_SPECS.values()
}
