from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from core.phase2_selection.operator_registry import operator_cap_for_candidate_operator, operator_priority_for_candidate_operator
from core.phase2_selection.profiles import is_broad_typed, is_no_semantic_ranking, is_raw_static
from core.phase2_selection.types import CandidateGap, CandidateGapOperator, CandidateGapRole


DEFAULT_OPERATOR_PRIORITIES: dict[CandidateGapOperator, float] = {
    operator: operator_priority_for_candidate_operator(operator)
    for operator in CandidateGapOperator
}
DEFAULT_OPERATOR_CAPS: dict[CandidateGapOperator, int] = {
    operator: cap
    for operator in CandidateGapOperator
    if (cap := operator_cap_for_candidate_operator(operator)) is not None
}

_STATIC_FACT_REQUIRED_OPERATORS = {
    CandidateGapOperator.ASSIGNMENT_BINDING,
    CandidateGapOperator.RETURN_ASSIGNMENT_BRIDGE,
    CandidateGapOperator.PARAMETER_BINDING,
    CandidateGapOperator.FIELD_STATE,
    CandidateGapOperator.CARRIER_HANDOFF,
    CandidateGapOperator.STATE_CARRIER_HANDOFF,
    CandidateGapOperator.RESOURCE_USE_CONTINUITY,
    CandidateGapOperator.TEMPLATE_PROVENANCE,
    CandidateGapOperator.EXECUTION_CONFIG_HANDOFF,
    CandidateGapOperator.INPUT_CONFIG_HANDOFF,
}


@dataclass(frozen=True)
class CandidateSelectionConfig:
    max_cost: float = 20.0
    max_candidates: int = 80
    max_candidates_per_operator: int = 8
    disable_operator_caps: bool = False
    min_generic_bridge_candidates: int = 0
    excluded_candidate_ids: frozenset[str] = frozenset()
    excluded_gap_ids: frozenset[str] = frozenset()
    selection_profile: str = "semantic"
    operator_priorities: Mapping[CandidateGapOperator, float] = field(
        default_factory=lambda: dict(DEFAULT_OPERATOR_PRIORITIES)
    )


@dataclass(frozen=True)
class CandidateSelectionResult:
    candidates: list[CandidateGap]
    stats: dict[str, int | float | str | bool]


class CandidateSelector:
    def __init__(self, config: CandidateSelectionConfig | None = None) -> None:
        self.config = config or CandidateSelectionConfig()

    def select(self, candidates: list[CandidateGap]) -> CandidateSelectionResult:
        merged, merge_stats = merge_candidate_gaps(candidates)
        excluded_gap_ids = set(self.config.excluded_gap_ids) | set(self.config.excluded_candidate_ids)
        selectable = [
            candidate for candidate in merged
            if not _candidate_excluded(candidate, excluded_gap_ids)
            and candidate.operator_family != CandidateGapOperator.DIAGNOSTIC_MISSING_FACT
        ]
        diagnostics = [
            candidate for candidate in merged
            if candidate.operator_family == CandidateGapOperator.DIAGNOSTIC_MISSING_FACT
        ]
        excluded_count = len(merged) - len(selectable) - len(diagnostics)
        readiness_rejected: dict[str, int] = {}
        ready_selectable: list[CandidateGap] = []
        for candidate in selectable:
            reason = _readiness_rejection_reason(candidate)
            if reason is None:
                ready_selectable.append(candidate)
            else:
                readiness_rejected[reason] = readiness_rejected.get(reason, 0) + 1
        selectable = ready_selectable
        selected: list[CandidateGap] = []
        covered: set[str] = set()
        operator_counts: dict[CandidateGapOperator, int] = {}
        rejected: dict[str, int] = {
            "duplicate_coverage": 0,
            "budget_blocked": 0,
            "operator_cap_blocked": 0,
            "ranked_out": 0,
            "excluded_gap": excluded_count,
        }
        total_cost = 0.0
        for candidate in sorted(selectable, key=lambda item: _selection_sort_key(item, self.config), reverse=True):
            reason = _rejection_reason(candidate, selected, covered, operator_counts, total_cost, self.config)
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            selected.append(candidate)
            covered.add(_coverage_key(candidate))
            operator_counts[candidate.operator_family] = operator_counts.get(candidate.operator_family, 0) + 1
            total_cost += max(candidate.estimated_cost, 0.1)
        if not selected and diagnostics:
            selected = diagnostics[: max(0, self.config.max_candidates)]
        selected_ids = {candidate.candidate_id for candidate in selected}
        rejected["ranked_out"] += sum(1 for candidate in selectable if candidate.candidate_id not in selected_ids)
        stats = {
            **merge_stats,
            "selected_candidates": len(selected),
            "selected_gap_count": len(selected),
            "selected_continuous_gap_count": sum(1 for candidate in selected if _is_continuous_gap(candidate)),
            "selected_payload_corridor_count": sum(1 for candidate in selected if _payload_priority(candidate) > 0.0),
            "selected_non_product_path_count": sum(1 for candidate in selected if _non_product_penalty(candidate) > 0),
            "selected_shortcut_line_pair_count": 0,
            "dropped_off_corridor_gap_count": sum(1 for candidate in merged if candidate.selection_role == CandidateGapRole.OFF_CORRIDOR),
            "critical_candidates": sum(1 for candidate in merged if _is_critical(candidate)),
            "covered_critical_candidates": sum(1 for candidate in selected if _is_critical(candidate)),
            "uncovered_critical_candidates": max(0, sum(1 for candidate in merged if _is_critical(candidate)) - sum(1 for candidate in selected if _is_critical(candidate))),
            "missing_fact_candidate_count": len(diagnostics),
            "rejected_by_zero_gain": rejected["duplicate_coverage"],
            "rejected_by_budget": rejected["budget_blocked"],
            "rejected_by_operator_cap": rejected["operator_cap_blocked"],
            "rejected_by_excluded_gap": rejected["excluded_gap"],
            "rejected_by_readiness": sum(readiness_rejected.values()),
            "selected_cost": round(sum(max(candidate.estimated_cost, 0.1) for candidate in selected), 4),
            "cost_budget": self.config.max_cost,
            "max_candidates": self.config.max_candidates,
            "max_candidates_per_operator": self.config.max_candidates_per_operator,
            "operator_caps_disabled": self.config.disable_operator_caps,
            "min_generic_bridge_candidates": self.config.min_generic_bridge_candidates,
            "phase2_selection_profile": self.config.selection_profile,
            "stop_reason": _stop_reason(selectable, selected),
            "generic_bridge_reserve_target": 0,
            "generic_bridge_reserve_added": 0,
            "generic_bridge_reserve_replaced": 0,
            "generic_bridge_reserve_available": 0,
            **_selected_relation_stats(selected),
            **_operator_priority_stats(self.config.operator_priorities),
            **_operator_cap_stats(
                self.config.max_candidates_per_operator,
                self.config.disable_operator_caps,
            ),
            **{
                f"rejected_reason_{reason}": count
                for reason, count in sorted(readiness_rejected.items())
                if count
            },
            **{f"rejected_reason_{reason}": count for reason, count in sorted(rejected.items()) if count},
        }
        return CandidateSelectionResult(candidates=selected, stats=stats)


def merge_candidate_gaps(candidates: list[CandidateGap]) -> tuple[list[CandidateGap], dict[str, int]]:
    representatives: dict[str, CandidateGap] = {}
    cluster_sizes: dict[str, int] = {}
    for candidate in candidates:
        key = _merge_key(candidate)
        cluster_sizes[key] = cluster_sizes.get(key, 0) + 1
        current = representatives.get(key)
        if current is None or _representative_key(candidate) > _representative_key(current):
            representatives[key] = candidate

    merged: list[CandidateGap] = []
    for key, candidate in representatives.items():
        merged.append(
            _with_diagnostics(
                candidate,
                {
                    "candidate_cluster_key": key,
                    "candidate_cluster_size": cluster_sizes.get(key, 1),
                    "cluster_representative": True,
                },
            )
        )
    merged.sort(key=_stable_candidate_sort_key)
    return merged, {
        "raw_candidates": len(candidates),
        "merged_candidates": len(merged),
        "rejected_by_merge": max(0, len(candidates) - len(merged)),
    }


def _merge_key(candidate: CandidateGap) -> str:
    endpoints = f"{candidate.source_frontier_node_id}->{candidate.sink_frontier_node_id}"
    if candidate.operator_family == CandidateGapOperator.DIAGNOSTIC_MISSING_FACT:
        missing = ",".join(candidate.missing_fact_kinds)
        return f"{candidate.operator_family.value}:{missing}:{endpoints}"
    signature = str(candidate.diagnostics.get("semantic_signature") or "")
    if signature and signature != "semantic-unknown":
        return f"{candidate.operator_family.value}:{signature}:{endpoints}"
    semantic = ",".join(candidate.semantic_fact_ids)
    if semantic:
        return f"{candidate.operator_family.value}:{semantic}:{endpoints}"
    return f"{candidate.operator_family.value}:{endpoints}"


def _representative_key(candidate: CandidateGap) -> tuple[int, float, float, float, int, str]:
    corridor_distance = float(candidate.diagnostics.get("corridor_anchor_distance") or 999_999)
    return (
        len(candidate.semantic_fact_ids),
        -corridor_distance,
        -candidate.estimated_cost,
        candidate.confidence_gap,
        -len(candidate.missing_fact_kinds),
        candidate.candidate_id,
    )


def _stable_candidate_sort_key(candidate: CandidateGap) -> tuple[str, str, str]:
    return (candidate.operator_family.value, candidate.source_frontier_node_id, candidate.sink_frontier_node_id)


def _with_diagnostics(
    candidate: CandidateGap,
    diagnostics: dict[str, int | float | str | bool],
) -> CandidateGap:
    return CandidateGap(
        candidate_id=candidate.candidate_id,
        source_region_id=candidate.source_region_id,
        sink_region_id=candidate.sink_region_id,
        source_frontier_node_id=candidate.source_frontier_node_id,
        sink_frontier_node_id=candidate.sink_frontier_node_id,
        operator_family=candidate.operator_family,
        semantic_fact_ids=candidate.semantic_fact_ids,
        static_support_edge_ids=candidate.static_support_edge_ids,
        missing_fact_kinds=candidate.missing_fact_kinds,
        confidence_gap=candidate.confidence_gap,
        estimated_cost=candidate.estimated_cost,
        selection_role=candidate.selection_role,
        diagnostics={**candidate.diagnostics, **diagnostics},
    )


def _rejection_reason(
    candidate: CandidateGap,
    selected: list[CandidateGap],
    covered: set[str],
    operator_counts: dict[CandidateGapOperator, int],
    total_cost: float,
    config: CandidateSelectionConfig,
) -> str | None:
    if len(selected) >= config.max_candidates:
        return "ranked_out"
    if _coverage_key(candidate) in covered:
        return "duplicate_coverage"
    cap = _operator_cap(
        candidate.operator_family,
        config.max_candidates_per_operator,
        config.disable_operator_caps,
    )
    if not config.disable_operator_caps and operator_counts.get(candidate.operator_family, 0) >= cap:
        return "operator_cap_blocked"
    if total_cost + max(candidate.estimated_cost, 0.1) > config.max_cost:
        return "budget_blocked"
    return None


def _readiness_rejection_reason(candidate: CandidateGap) -> str | None:
    if _is_llm_validated_handoff_candidate(candidate):
        return None
    has_static_support = bool(candidate.semantic_fact_ids or candidate.static_support_edge_ids)
    if candidate.missing_fact_kinds and not has_static_support:
        return "missing_static_support_fact"
    if candidate.operator_family in _STATIC_FACT_REQUIRED_OPERATORS and not has_static_support:
        return "missing_static_support_fact"
    return None


def _selection_sort_key(
    candidate: CandidateGap,
    config: CandidateSelectionConfig,
) -> tuple:
    corridor_distance = float(candidate.diagnostics.get("corridor_anchor_distance") or 999_999)
    if is_raw_static(config.selection_profile) or is_broad_typed(config.selection_profile):
        return (
            -corridor_distance,
            candidate.source_frontier_node_id,
            candidate.sink_frontier_node_id,
            candidate.candidate_id,
        )
    if is_no_semantic_ranking(config.selection_profile):
        return (
            _path_quality_priority(candidate),
            _role_priority(candidate),
            _payload_priority(candidate),
            _continuity_priority(candidate),
            -corridor_distance,
            -candidate.estimated_cost,
            candidate.candidate_id,
        )
    return (
        _path_quality_priority(candidate),
        _semantic_frontier_priority(candidate),
        _role_priority(candidate),
        _payload_priority(candidate),
        _operator_priority(candidate.operator_family, config.operator_priorities),
        _continuity_priority(candidate),
        len(candidate.semantic_fact_ids),
        -corridor_distance,
        -candidate.estimated_cost,
        candidate.candidate_id,
    )


def _candidate_excluded(candidate: CandidateGap, excluded_gap_ids: set[str]) -> bool:
    if not excluded_gap_ids:
        return False
    return bool(_candidate_gap_ids(candidate) & excluded_gap_ids)


def _candidate_gap_ids(candidate: CandidateGap) -> set[str]:
    result = {candidate.candidate_id}
    for key in ("semantic_gap_id", "semantic_gap_ids", "covered_gap_ids"):
        value = candidate.diagnostics.get(key)
        if isinstance(value, str) and value:
            result.add(value)
        elif isinstance(value, list | tuple | set):
            result.update(str(item) for item in value if str(item))
    return result


def _semantic_frontier_priority(candidate: CandidateGap) -> float:
    value = candidate.diagnostics.get("semantic_frontier_score")
    return float(value) if isinstance(value, int | float) else 0.0


def _role_priority(candidate: CandidateGap) -> float:
    if (
        candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
        and not candidate.semantic_fact_ids
        and not candidate.static_support_edge_ids
    ):
        return 1.0
    return {
        CandidateGapRole.SOURCE_TO_SINK: 3.0,
        CandidateGapRole.SOURCE_SIDE: 2.0,
        CandidateGapRole.SINK_SIDE: 2.0,
        CandidateGapRole.OVERLAP: 1.5,
        CandidateGapRole.REVERSED: 0.5,
        CandidateGapRole.OFF_CORRIDOR: 0.0,
    }.get(candidate.selection_role, 0.0)


def _payload_priority(candidate: CandidateGap) -> float:
    tokens = _candidate_tokens(candidate)
    return 1.0 if tokens & _PAYLOAD_TOKENS else 0.0


def _path_quality_priority(candidate: CandidateGap) -> float:
    if _is_llm_validated_handoff_candidate(candidate):
        return 0.85
    if candidate.operator_family == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE:
        return -1.0
    if (
        candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
        and not candidate.semantic_fact_ids
        and not candidate.static_support_edge_ids
    ):
        return -0.75
    quality = 0.0
    if _is_local_handoff_operator(candidate.operator_family):
        quality += 0.35
    if (
        candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
        and candidate.operator_family in {
            CandidateGapOperator.CALL_ARGUMENT_BRIDGE,
            CandidateGapOperator.CALL_BINDING,
            CandidateGapOperator.RECEIVER_METHOD_DISPATCH,
            CandidateGapOperator.WRAPPER_CALL_PASSTHROUGH,
        }
    ):
        quality -= 0.4
    if _non_product_penalty(candidate):
        quality -= 0.5
    return quality


def _is_local_handoff_operator(operator: CandidateGapOperator) -> bool:
    return operator in {
        CandidateGapOperator.ASSIGNMENT_BINDING,
        CandidateGapOperator.RETURN_ASSIGNMENT_BRIDGE,
        CandidateGapOperator.PARAMETER_BINDING,
        CandidateGapOperator.FIELD_STATE,
        CandidateGapOperator.CARRIER_HANDOFF,
        CandidateGapOperator.STATE_CARRIER_HANDOFF,
        CandidateGapOperator.RESOURCE_PATH_DERIVATION,
        CandidateGapOperator.RESOURCE_USE_CONTINUITY,
        CandidateGapOperator.TEMPLATE_PROVENANCE,
        CandidateGapOperator.EXECUTION_CONFIG_HANDOFF,
        CandidateGapOperator.INPUT_CONFIG_HANDOFF,
    }


def _continuity_priority(candidate: CandidateGap) -> float:
    if _is_llm_validated_handoff_candidate(candidate):
        return 1.0
    if candidate.operator_family in {
        CandidateGapOperator.CALL_ARGUMENT_BRIDGE,
        CandidateGapOperator.RETURN_ASSIGNMENT_BRIDGE,
        CandidateGapOperator.HELPER_RESULT_CONTINUITY,
        CandidateGapOperator.RESOURCE_USE_CONTINUITY,
    }:
        return 1.0
    return 0.0


def _is_llm_validated_handoff_candidate(candidate: CandidateGap) -> bool:
    return bool(
        candidate.diagnostics.get("object_state_handoff")
        or candidate.diagnostics.get("dynamic_dispatch_handoff")
        or candidate.diagnostics.get("dynamic_config_handoff")
    )


def _operator_priority(
    operator: CandidateGapOperator,
    priorities: Mapping[CandidateGapOperator, float],
) -> float:
    return float(priorities.get(operator, 0.0))


def _operator_cap(
    operator: CandidateGapOperator,
    default_cap: int,
    disable_operator_caps: bool = False,
) -> int:
    if disable_operator_caps:
        return max(1, default_cap)
    return DEFAULT_OPERATOR_CAPS.get(operator, max(1, default_cap))


def _coverage_key(candidate: CandidateGap) -> str:
    return f"{candidate.source_frontier_node_id}->{candidate.sink_frontier_node_id}"


def _is_continuous_gap(candidate: CandidateGap) -> bool:
    return bool(candidate.static_support_edge_ids or candidate.semantic_fact_ids)


def _is_critical(candidate: CandidateGap) -> bool:
    return candidate.selection_role in {CandidateGapRole.SOURCE_TO_SINK, CandidateGapRole.SOURCE_SIDE, CandidateGapRole.SINK_SIDE}


def _non_product_penalty(candidate: CandidateGap) -> int:
    return int(_is_non_product_endpoint(candidate.source_frontier_node_id) or _is_non_product_endpoint(candidate.sink_frontier_node_id))


def _is_non_product_endpoint(node_id: str) -> bool:
    lowered = node_id.lower()
    return "/test/" in lowered or lowered.startswith("test/") or "/tests/" in lowered


def _candidate_tokens(candidate: CandidateGap) -> set[str]:
    tokens: set[str] = set()
    for key in ("semantic_signature", "operator_reason", "continuity_tokens"):
        value = candidate.diagnostics.get(key)
        if isinstance(value, str):
            tokens.update(_text_tokens(value))
        elif isinstance(value, list | tuple | set):
            for item in value:
                tokens.update(_text_tokens(str(item)))
    return tokens


def _text_tokens(value: str) -> set[str]:
    normalized = "".join(char.lower() if char.isalnum() else " " for char in value)
    return {part for part in normalized.split() if len(part) >= 2}


def _selected_relation_stats(candidates: list[CandidateGap]) -> dict[str, int]:
    stats: dict[str, int] = {}
    for candidate in candidates:
        key = f"selected_relation_{candidate.operator_family.value}"
        stats[key] = stats.get(key, 0) + 1
    return stats


def _operator_priority_stats(
    priorities: Mapping[CandidateGapOperator, float],
) -> dict[str, int]:
    return {
        f"operator_priority_{operator.value}": int(priority * 100)
        for operator, priority in priorities.items()
    }


def _operator_cap_stats(
    default_cap: int,
    disable_operator_caps: bool = False,
) -> dict[str, int]:
    return {
        f"operator_cap_{operator.value}": _operator_cap(operator, default_cap, disable_operator_caps)
        for operator in CandidateGapOperator
    }


def _stop_reason(selectable: list[CandidateGap], selected: list[CandidateGap]) -> str:
    if not selectable:
        return "no_selectable_candidates"
    if not selected:
        return "budget_exhausted"
    if len(selected) < len(selectable):
        return "budget_or_cap_exhausted"
    return "all_selectable_candidates_selected"


_PAYLOAD_TOKENS = {
    "arg",
    "argument",
    "body",
    "cmd",
    "code",
    "command",
    "content",
    "data",
    "file",
    "filename",
    "host",
    "input",
    "json",
    "model",
    "param",
    "parameter",
    "params",
    "path",
    "payload",
    "prompt",
    "query",
    "request",
    "response",
    "result",
    "return",
    "sql",
    "template",
    "text",
    "uri",
    "url",
    "value",
}
