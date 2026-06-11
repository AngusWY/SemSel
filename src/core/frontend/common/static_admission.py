from __future__ import annotations

from core.phase1_pfg_extraction.pfg.raw_graph import Edge, EdgeType


STRICT_STATIC_EDGE_FAMILIES = {
    "assignment_rhs_to_lhs",
    "binding_pattern_to_declaration",
    "call_argument_to_parameter",
    "call_result",
    "call_result_assignment",
    "constructor_receiver",
    "constructor_result",
    "declaration_initializer",
    "definition_use",
    "field_state",
    "local_data_flow",
    "resolved_return_to_call_result",
    "resolved_return_to_callsite",
}

CANDIDATE_ONLY_STATIC_EDGE_FAMILIES = {
    "call_argument_to_call",
    "cross_method_field_state",
    "receiver_to_call",
}


def static_admission_properties(edge: Edge) -> dict[str, object]:
    if edge.type != EdgeType.DATA_FLOW:
        return {}
    family = str(edge.properties.get("edge_family") or "").strip()
    if not family:
        return {
            "strict_static": False,
            "static_admission_tier": "candidate",
            "static_admission_reason": "missing_edge_family",
        }
    if family in CANDIDATE_ONLY_STATIC_EDGE_FAMILIES:
        return {
            "strict_static": False,
            "static_admission_tier": "candidate",
            "static_admission_reason": f"candidate_edge_family:{family}",
        }
    if family in STRICT_STATIC_EDGE_FAMILIES:
        return {
            "strict_static": True,
            "static_admission_tier": "strict",
            "static_admission_reason": f"strict_edge_family:{family}",
        }
    return {
        "strict_static": False,
        "static_admission_tier": "candidate",
        "static_admission_reason": f"unknown_edge_family:{family}",
    }
