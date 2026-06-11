from __future__ import annotations

from core.phase1_pfg_extraction.pfg import CorridorGap, ProgramFactGraph, Provenance, ResolutionTask, ResolutionTaskKind, SemanticRelationFamily
from core.phase2_selection.operator_registry import operator_spec_for_candidate_operator
from core.phase2_selection.profiles import suppresses_semantic_selection
from core.phase2_selection.types import CandidateGap, CandidateGapOperator, CandidateGapRole


def build_tasks_from_candidate_gaps(
    graph: ProgramFactGraph,
    candidates: list[CandidateGap],
) -> list[ResolutionTask]:
    return [_task_for_candidate(graph, candidate) for candidate in candidates]


def _task_for_candidate(graph: ProgramFactGraph, candidate: CandidateGap) -> ResolutionTask:
    node_ids = [candidate.source_frontier_node_id, candidate.sink_frontier_node_id]
    nodes = [graph.nodes[node_id] for node_id in node_ids if node_id in graph.nodes]
    language = nodes[0].language if nodes else graph.language
    frontend = nodes[0].frontend if nodes else graph.frontend
    provenance = [prov for node in nodes for prov in node.provenance]
    source_spans = [node.source_span for node in nodes if node.source_span is not None]
    gap = gap_from_candidate(graph, candidate)
    spec = operator_spec_for_candidate_operator(candidate.operator_family)
    structural_only = _is_structural_candidate(candidate)
    return ResolutionTask(
        id=f"task:{_task_kind_for_operator(candidate.operator_family).value}:{candidate.candidate_id}",
        kind=_task_kind_for_operator(candidate.operator_family),
        graph_node_ids=node_ids,
        language=language,
        frontend=frontend,
        reason=spec.reason,
        priority_score=_priority_for_candidate(candidate),
        selection_features=_selection_features(candidate),
        budget_hint=max(1, int(round(candidate.estimated_cost))),
        source_spans=source_spans,
        provenance=provenance,
        context=_task_context(candidate, spec, gap, structural_only=structural_only),
    )


def _selection_features(candidate: CandidateGap) -> dict[str, float]:
    features = {
        "candidate_gap": 1.0,
        "estimated_cost": candidate.estimated_cost,
        "confidence_gap": candidate.confidence_gap,
    }
    if _is_structural_candidate(candidate):
        features.update(
            {
                "source_anchor_distance": _diagnostic_float(candidate, "source_anchor_distance"),
                "sink_anchor_distance": _diagnostic_float(candidate, "sink_anchor_distance"),
                "corridor_anchor_distance": _diagnostic_float(candidate, "corridor_anchor_distance"),
            }
        )
        return features
    features.update(
        {
            "semantic_fact_support": float(len(candidate.semantic_fact_ids)),
            "semantic_frontier_score": _diagnostic_float(candidate, "semantic_frontier_score"),
            "semantic_frontier_relevance": _diagnostic_float(candidate, "semantic_frontier_relevance"),
            "semantic_frontier_chain_utility": _diagnostic_float(candidate, "semantic_frontier_chain_utility"),
            "semantic_frontier_risk_penalty": _diagnostic_float(candidate, "semantic_frontier_risk_penalty"),
        }
    )
    return features


def _task_context(
    candidate: CandidateGap,
    spec,
    gap: CorridorGap,
    *,
    structural_only: bool,
) -> dict:
    context = {
        "candidate_id": candidate.candidate_id,
        "operator_family": candidate.operator_family.value,
        "selection_role": candidate.selection_role.value,
        "left_frontier_ids": [candidate.source_frontier_node_id],
        "right_frontier_ids": [candidate.sink_frontier_node_id],
        "source_frontier_ids": [candidate.source_frontier_node_id],
        "sink_frontier_ids": [candidate.sink_frontier_node_id],
        "endpoint_policy": spec.proof.endpoint_policy.value,
        "corridor_region_ids": [candidate.source_region_id, candidate.sink_region_id],
        "estimated_cost": candidate.estimated_cost,
        "candidate_diagnostics": candidate.diagnostics,
        "phase3_readiness_fallback": bool(candidate.diagnostics.get("phase3_readiness_fallback")),
        "phase3_readiness_initial_reject_reason": str(
            candidate.diagnostics.get("phase3_readiness_initial_reject_reason") or ""
        ),
        "gap_operator": spec.gap_operator,
        "gap_pattern": spec.gap_pattern,
        "continuity_role": candidate.selection_role.value,
        "covered_gap_ids": [candidate.candidate_id],
        "gap_importance": "critical",
        "candidate_origin": "phase2_candidate_gap",
        "expected_relation_family": gap.expected_relation.value,
        "source_unit_id": gap.source_unit_id,
        "target_unit_id": gap.target_unit_id,
        "obligation_id": candidate.candidate_id,
        "obligation_operator": spec.gap_operator,
        "obligation_source_id": candidate.source_frontier_node_id,
        "obligation_target_id": candidate.sink_frontier_node_id,
        "obligation_endpoint_policy": spec.proof.endpoint_policy.value,
        "expected_proof_granularity": spec.proof.expected_granularity.value,
        "expected_admission_tier": spec.proof.expected_admission_tier.value,
        "residual_gap_policy": spec.proof.residual_gap_policy,
        "selection_profile": str(candidate.diagnostics.get("selection_profile") or "semantic"),
    }
    support_node_ids = [
        item.strip()
        for item in str(candidate.diagnostics.get("support_node_ids") or "").split(",")
        if item.strip()
    ]
    if support_node_ids:
        context["support_node_ids"] = support_node_ids
    if structural_only:
        context["corridor_gap"] = _gap_context(gap, include_semantic_fields=False)
        return context
    context.update(
        {
            "semantic_fact_ids": list(candidate.semantic_fact_ids),
            "missing_fact_kinds": list(candidate.missing_fact_kinds),
            "semantic_gap_ids": [candidate.candidate_id],
            "support_semantic_fact_ids": list(candidate.semantic_fact_ids),
        }
    )
    context["corridor_gap"] = _gap_context(gap, include_semantic_fields=True)
    return context


def _task_kind_for_operator(operator: CandidateGapOperator) -> ResolutionTaskKind:
    return operator_spec_for_candidate_operator(operator).task_kind


def gap_from_candidate(graph: ProgramFactGraph, candidate: CandidateGap) -> CorridorGap:
    node_ids = [candidate.source_frontier_node_id, candidate.sink_frontier_node_id]
    nodes = [graph.nodes[node_id] for node_id in node_ids if node_id in graph.nodes]
    language = nodes[0].language if nodes else graph.language
    frontend = nodes[0].frontend if nodes else graph.frontend
    provenance = [prov for node in nodes for prov in node.provenance]
    if not provenance:
        provenance = [Provenance(frontend=frontend, language=language, raw_ids=[candidate.candidate_id])]
    relation = relation_family_for_operator(candidate.operator_family)
    return CorridorGap(
        id=f"gap:{relation.value}:{candidate.candidate_id}",
        source_unit_id=_diagnostic_unit_id(candidate, "source_unit_id")
        or _unit_id(candidate.source_frontier_node_id, relation, side="source"),
        target_unit_id=_diagnostic_unit_id(candidate, "target_unit_id")
        or _unit_id(candidate.sink_frontier_node_id, relation, side="target"),
        source_node_id=candidate.source_frontier_node_id,
        target_node_id=candidate.sink_frontier_node_id,
        expected_relation=relation,
        graph_node_ids=node_ids,
        semantic_fact_ids=list(candidate.semantic_fact_ids),
        replaces_candidate_evidence_id=(
            candidate.candidate_id
            if candidate.operator_family == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE
            else None
        ),
        priority_score=_gap_priority(candidate),
        source_reachable=_source_reachable(candidate.selection_role),
        target_reaches_sink=_target_reaches_sink(candidate.selection_role),
        language=language,
        frontend=frontend,
        reason=_gap_reason(candidate),
        provenance=provenance,
        properties={
            "candidate_id": candidate.candidate_id,
            "operator_family": candidate.operator_family.value,
            "selection_role": candidate.selection_role.value,
            "confidence_gap": candidate.confidence_gap,
            "estimated_cost": candidate.estimated_cost,
            "diagnostics": candidate.diagnostics,
        },
    )


def relation_family_for_operator(operator: CandidateGapOperator) -> SemanticRelationFamily:
    return operator_spec_for_candidate_operator(operator).relation_family


def _unit_id(node_id: str, relation: SemanticRelationFamily, *, side: str) -> str:
    return f"unit:{relation.value}:{side}:{node_id}"


def _diagnostic_unit_id(candidate: CandidateGap, key: str) -> str:
    value = candidate.diagnostics.get(key)
    return str(value).strip() if value else ""


def _gap_priority(candidate: CandidateGap) -> float:
    continuity = 1.0 if (
        _source_reachable(candidate.selection_role) and _target_reaches_sink(candidate.selection_role)
    ) else 0.0
    generic_penalty = 0.25 if candidate.operator_family == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE else 0.0
    return round(max(0.0, 1.0 + continuity + candidate.confidence_gap - generic_penalty), 4)


def _source_reachable(role: CandidateGapRole) -> bool:
    return role in {
        CandidateGapRole.SOURCE_TO_SINK,
        CandidateGapRole.SOURCE_SIDE,
        CandidateGapRole.OVERLAP,
    }


def _target_reaches_sink(role: CandidateGapRole) -> bool:
    return role in {
        CandidateGapRole.SOURCE_TO_SINK,
        CandidateGapRole.SINK_SIDE,
        CandidateGapRole.OVERLAP,
    }


def _gap_reason(candidate: CandidateGap) -> str:
    if candidate.operator_family == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE:
        return "replace candidate generic bridge with typed semantic relation"
    return f"prove {relation_family_for_operator(candidate.operator_family).value} corridor relation"


def _gap_context(
    gap: CorridorGap,
    *,
    include_semantic_fields: bool,
) -> dict[str, str | bool | float | list[str] | None]:
    context: dict[str, str | bool | float | list[str] | None] = {
        "id": gap.id,
        "source_unit_id": gap.source_unit_id,
        "target_unit_id": gap.target_unit_id,
        "source_node_id": gap.source_node_id,
        "target_node_id": gap.target_node_id,
        "expected_relation": gap.expected_relation.value,
        "graph_node_ids": list(gap.graph_node_ids),
        "replaces_candidate_evidence_id": gap.replaces_candidate_evidence_id,
        "priority_score": gap.priority_score,
        "source_reachable": gap.source_reachable,
        "target_reaches_sink": gap.target_reaches_sink,
    }
    if include_semantic_fields:
        context["semantic_fact_ids"] = list(gap.semantic_fact_ids)
    return context


def _is_structural_candidate(candidate: CandidateGap) -> bool:
    return suppresses_semantic_selection(str(candidate.diagnostics.get("selection_profile") or ""))


def _priority_for_candidate(candidate: CandidateGap) -> float:
    return max(0.01, 1.0 - min(candidate.estimated_cost, 20.0) / 20.0)


def _diagnostic_float(candidate: CandidateGap, key: str) -> float:
    value = candidate.diagnostics.get(key)
    return float(value) if isinstance(value, int | float) else 0.0
