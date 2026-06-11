from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FrontierRegionRole(str, Enum):
    SOURCE = "source_region"
    SINK = "sink_region"
    OVERLAP = "overlap_region"
    DISCONNECTED = "disconnected_region"


class CandidateGapOperator(str, Enum):
    ASSIGNMENT_BINDING = "assignment_binding"
    CALL_BINDING = "call_binding"
    CALL_ARGUMENT_BRIDGE = "call_argument_bridge"
    RETURN_ASSIGNMENT_BRIDGE = "return_assignment_bridge"
    PARAMETER_BINDING = "parameter_binding"
    FIELD_STATE = "field_state"
    CARRIER_HANDOFF = "carrier_handoff"
    STATE_CARRIER_HANDOFF = "state_carrier_handoff"
    DYNAMIC_DISPATCH_BINDING = "dynamic_dispatch_binding"
    CALLABLE_ARGUMENT_PASSTHROUGH = "callable_argument_passthrough"
    WRAPPER_CALL_PASSTHROUGH = "wrapper_call_passthrough"
    RECEIVER_METHOD_DISPATCH = "receiver_method_dispatch"
    RESOURCE_PATH_DERIVATION = "resource_path_derivation"
    METHOD_ARGUMENT_PASSTHROUGH = "method_argument_passthrough"
    HELPER_RESULT_CONTINUITY = "helper_result_continuity"
    RESOURCE_USE_CONTINUITY = "resource_use_continuity"
    TEMPLATE_PROVENANCE = "template_provenance"
    ARTIFACT_SLOT_MATERIALIZATION = "artifact_slot_materialization"
    EXECUTION_CONFIG_HANDOFF = "execution_config_handoff"
    INPUT_CONFIG_HANDOFF = "input_config_handoff"
    ITERATION_BINDING = "iteration_binding"
    SEMANTIC_MARKER = "semantic_marker"
    GUARD_OR_SANITIZER = "guard_or_sanitizer"
    GENERIC_CORRIDOR_BRIDGE = "generic_corridor_bridge"
    DIAGNOSTIC_MISSING_FACT = "diagnostic_missing_fact"


class CandidateGapRole(str, Enum):
    SOURCE_TO_SINK = "source_to_sink_bridge"
    REVERSED = "reversed_bridge_candidate"
    OVERLAP = "overlapping_static_corridor"
    SOURCE_SIDE = "source_side_local"
    SINK_SIDE = "sink_side_local"
    OFF_CORRIDOR = "off_corridor"


@dataclass(frozen=True)
class FrontierRegion:
    region_id: str
    role: FrontierRegionRole
    node_ids: tuple[str, ...] = ()
    anchor_ids: tuple[str, ...] = ()
    boundary_node_ids: tuple[str, ...] = ()
    edge_kinds: tuple[str, ...] = ()
    diagnostics: dict[str, int | float | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateGap:
    candidate_id: str
    source_region_id: str
    sink_region_id: str
    source_frontier_node_id: str
    sink_frontier_node_id: str
    operator_family: CandidateGapOperator
    semantic_fact_ids: tuple[str, ...] = ()
    static_support_edge_ids: tuple[str, ...] = ()
    missing_fact_kinds: tuple[str, ...] = ()
    confidence_gap: float = 0.0
    estimated_cost: float = 1.0
    selection_role: CandidateGapRole = CandidateGapRole.SOURCE_TO_SINK
    diagnostics: dict[str, int | float | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class FrontierContext:
    source_region: tuple[str, ...]
    sink_region: tuple[str, ...]
    overlap_region: tuple[str, ...]
    source_frontier_node_ids: tuple[str, ...]
    sink_frontier_node_ids: tuple[str, ...]
    disconnected_components: tuple[tuple[str, ...], ...] = ()
    source_anchor_ids: tuple[str, ...] = ()
    sink_anchor_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrontierBuildResult:
    regions: tuple[FrontierRegion, ...]
    context: FrontierContext
    stats: dict[str, int | float | str | bool] = field(default_factory=dict)
