

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ResolutionTask
from core.phase2_selection.frontier import FrontierBuilder
from core.phase2_selection.candidate_generator import CandidateGenerationConfig, CandidateGenerator
from core.phase2_selection.profiles import suppresses_semantic_selection, uses_semantic_selection
from core.phase2_selection.types import FrontierBuildResult, CandidateGap, CandidateGapOperator
from core.phase2_selection.selector import CandidateSelectionConfig, CandidateSelector
from core.phase2_selection.signals import annotate_candidate_signals
from core.phase2_selection.task_builder import build_tasks_from_candidate_gaps
from core.phase2_selection.breakpoint_seeds import summarize_breakpoint_seeds
from core.phase3_repair.static_facts import (
    semantic_facts_support_operator,
    valid_static_semantic_fact_relation,
)


@dataclass(frozen=True)
class TaskSelectionConfig:
    max_tasks: int = 20
    min_priority_score: float = 0.05
    max_safety_tasks: int = 80
    distance_decay_factor: float = 2.0
    max_pair_candidate_product: int = 100_000
    max_candidates_per_operator: int = 8
    disable_operator_caps: bool = False
    excluded_candidate_ids: frozenset[str] = frozenset()
    excluded_gap_ids: frozenset[str] = frozenset()
    selection_profile: str = "semantic"


@dataclass(frozen=True)
class TaskSelectionResult:
    tasks: list[ResolutionTask]
    stats: dict[str, int | float | str | bool]
    llm_tasks: list[ResolutionTask]


class ResolutionTaskSelector:
    def __init__(self, config: TaskSelectionConfig | None = None) -> None:
        self.config = config or TaskSelectionConfig()

    def select(self, graph: ProgramFactGraph) -> TaskSelectionResult:
        corridor_started = perf_counter()
        corridor = FrontierBuilder().build(graph)
        corridor_seconds = perf_counter() - corridor_started
        extraction_started = perf_counter()
        extraction = CandidateGenerator(
            CandidateGenerationConfig(
                max_frontier_pairs=max(
                    self.config.max_safety_tasks,
                    self.config.max_tasks * 20,
                    0,
                ),
                max_pair_candidate_product=self.config.max_pair_candidate_product,
                selection_profile=self.config.selection_profile,
            )
        ).extract_with_stats(graph, corridor)
        extraction_seconds = perf_counter() - extraction_started
        raw_candidates, semantic_frontier_stats = annotate_candidate_signals(
            graph,
            corridor,
            extraction.candidates,
            enabled=uses_semantic_selection(self.config.selection_profile),
        )
        raw_candidates, phase3_readiness_stats = _filter_phase3_ready_candidates(
            graph,
            raw_candidates,
        )
        selection_started = perf_counter()
        selection = CandidateSelector(
            CandidateSelectionConfig(
                max_cost=float(max(self.config.max_tasks, 0)),
                max_candidates=max(self.config.max_safety_tasks, 0),
                max_candidates_per_operator=self.config.max_candidates_per_operator,
                disable_operator_caps=self.config.disable_operator_caps,
                excluded_candidate_ids=self.config.excluded_candidate_ids,
                excluded_gap_ids=self.config.excluded_gap_ids,
                selection_profile=self.config.selection_profile,
            )
        ).select(raw_candidates)
        selection_seconds = perf_counter() - selection_started
        selected_candidates = [
            candidate for candidate in selection.candidates
            if candidate.operator_family != CandidateGapOperator.DIAGNOSTIC_MISSING_FACT
        ]
        emission_started = perf_counter()
        tasks = build_tasks_from_candidate_gaps(graph, selected_candidates)
        llm_tasks = [
            task for task in tasks
            if float(task.priority_score) >= self.config.min_priority_score
        ]
        emission_seconds = perf_counter() - emission_started
        phase2_timing_stats = {
            "phase2_frontier_build_seconds": corridor_seconds,
            "phase2_candidate_generation_seconds": extraction_seconds,
            "phase2_candidate_selection_seconds": selection_seconds,
            "phase2_task_emission_seconds": emission_seconds,
            "phase2_total_select_seconds": (
                corridor_seconds
                + extraction_seconds
                + selection_seconds
                + emission_seconds
            ),
        }
        stats = _selection_stats(
            graph,
            corridor,
            corridor.stats,
            {
                **extraction.stats,
                **semantic_frontier_stats,
                **phase3_readiness_stats,
                **phase2_timing_stats,
            },
            raw_candidates,
            selected_candidates,
            selection.stats,
            llm_tasks,
        )
        return TaskSelectionResult(
            tasks=llm_tasks,
            stats=stats,
            llm_tasks=llm_tasks,
        )


def _selection_stats(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    corridor_stats: dict[str, int | float | str | bool],
    extraction_stats: dict[str, int | float | str | bool],
    raw_candidates: list[CandidateGap],
    selected_candidates: list[CandidateGap],
    candidate_stats: dict[str, int | float | str | bool],
    llm_tasks: list[ResolutionTask],
) -> dict[str, int | float | str | bool]:
    bridge_candidates = [
        candidate for candidate in raw_candidates
        if candidate.selection_role.value == "source_to_sink_bridge"
        and candidate.operator_family != CandidateGapOperator.DIAGNOSTIC_MISSING_FACT
    ]
    selected_per_frontier: dict[tuple[str, str], int] = {}
    for candidate in selected_candidates:
        key = (candidate.source_region_id, candidate.sink_region_id)
        selected_per_frontier[key] = selected_per_frontier.get(key, 0) + 1
    operator_counts: dict[str, int] = {}
    for task in llm_tasks:
        operator = str(task.context.get("operator_family") or task.context.get("gap_operator") or "")
        if operator:
            operator_counts[f"selected_operator_{operator}"] = (
                operator_counts.get(f"selected_operator_{operator}", 0) + 1
            )
    selected_candidate_operator_counts: dict[str, int] = {}
    for candidate in selected_candidates:
        key = f"selected_candidate_operator_{candidate.operator_family.value}"
        selected_candidate_operator_counts[key] = selected_candidate_operator_counts.get(key, 0) + 1
    selected_candidate_ids = [str(task.context.get("candidate_id")) for task in llm_tasks if task.context.get("candidate_id")]
    stats: dict[str, int | float | str | bool] = {
        **summarize_breakpoint_seeds(graph),
        **corridor_stats,
        **extraction_stats,
        **candidate_stats,
        "corridor_candidate_gap_count": int(extraction_stats.get("phase2_raw_candidates") or 0),
        "hard_filtered_candidate_gap_count": len(raw_candidates),
        "llm_visible_candidate_count": len(llm_tasks),
        "selected_task_count": len(llm_tasks),
        "candidate_tasks": len(raw_candidates),
        "candidate_task_clusters": int(candidate_stats.get("merged_candidates") or 0),
        "raw_candidate_tasks": len(raw_candidates),
        "raw_candidate_gaps": len(raw_candidates),
        "merged_gaps": int(candidate_stats.get("merged_candidates") or 0),
        "selected_tasks": len(llm_tasks),
        "covered_gaps": len(selected_candidates),
        "selected_total_tasks": len(llm_tasks),
        "llm_selected_tasks": len(llm_tasks),
        "bridge_gaps": len(bridge_candidates),
        "selected_bridge_gaps": sum(
            1 for candidate in selected_candidates
            if candidate.selection_role.value == "source_to_sink_bridge"
        ),
        "selected_tasks_per_frontier_max": max(selected_per_frontier.values(), default=0),
        "rejected_by_duplicate_semantic_gap": int(candidate_stats.get("rejected_by_zero_gain") or 0),
        "selected_candidate_ids": ",".join(selected_candidate_ids),
        "phase2_pipeline": "candidate_gap",
        **_selected_anchor_coverage_stats(graph, corridor, selected_candidates),
        **operator_counts,
        **selected_candidate_operator_counts,
    }
    return stats


def _filter_phase3_ready_candidates(
    graph: ProgramFactGraph,
    candidates: list[CandidateGap],
) -> tuple[list[CandidateGap], dict[str, int | float | str | bool]]:
    ready: list[CandidateGap] = []
    rejection_by_id: dict[str, str] = {}
    for candidate in candidates:
        reason = _phase3_readiness_rejection(graph, candidate)
        if reason is None:
            ready.append(candidate)
        else:
            rejection_by_id[candidate.candidate_id] = reason
    initial_ready_count = len(ready)
    fallback_ready: list[CandidateGap] = []
    if not ready and candidates:
        for candidate in candidates:
            reason = _phase3_readiness_rejection(
                graph,
                candidate,
                allow_unbacked_bounded_candidate=True,
            )
            if reason is None:
                fallback_ready.append(
                    replace(
                        candidate,
                        diagnostics={
                            **candidate.diagnostics,
                            "phase3_readiness_fallback": True,
                            "phase3_readiness_initial_reject_reason": rejection_by_id.get(
                                candidate.candidate_id,
                                "",
                            ),
                        },
                    )
                )
        if fallback_ready:
            ready = fallback_ready
    ready_ids = {candidate.candidate_id for candidate in ready}
    final_rejected: dict[str, int] = {}
    for candidate in candidates:
        if candidate.candidate_id in ready_ids:
            continue
        reason = rejection_by_id.get(candidate.candidate_id) or "not_selected_by_readiness"
        final_rejected[reason] = final_rejected.get(reason, 0) + 1
    stats: dict[str, int | float | str | bool] = {
        "phase2_phase3_readiness_input_candidates": len(candidates),
        "phase2_phase3_readiness_initial_ready_candidates": initial_ready_count,
        "phase2_phase3_readiness_initial_rejected": len(candidates) - initial_ready_count,
        "phase2_phase3_readiness_ready_candidates": len(ready),
        "phase2_phase3_readiness_rejected": len(candidates) - len(ready),
        "phase2_phase3_readiness_fallback_candidates": len(fallback_ready),
    }
    stats.update(
        {
            f"phase2_phase3_readiness_rejected_{reason}": count
            for reason, count in sorted(final_rejected.items())
        }
    )
    return ready, stats


def _phase3_readiness_rejection(
    graph: ProgramFactGraph,
    candidate: CandidateGap,
    *,
    allow_unbacked_bounded_candidate: bool = False,
) -> str | None:
    if candidate.operator_family == CandidateGapOperator.DIAGNOSTIC_MISSING_FACT:
        return "diagnostic_only"
    if candidate.operator_family == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE:
        if suppresses_semantic_selection(str(candidate.diagnostics.get("selection_profile") or "")):
            return None
        return "generic_bridge_not_ready"
    if (
        candidate.source_frontier_node_id not in graph.nodes
        or candidate.sink_frontier_node_id not in graph.nodes
    ):
        return "unknown_endpoint"
    if _is_llm_validated_handoff_candidate(candidate):
        return None
    if allow_unbacked_bounded_candidate:
        return None

    task = build_tasks_from_candidate_gaps(graph, [candidate])[0]
    operator = str(task.context.get("gap_operator") or "")
    fact_ids = [
        str(item)
        for item in task.context.get("semantic_fact_ids", [])
        if str(item) in graph.semantic_facts
    ]
    if not fact_ids:
        if allow_unbacked_bounded_candidate:
            return None
        return "missing_static_support_fact"
    if not semantic_facts_support_operator(graph, task, operator, fact_ids):
        return "missing_static_support_fact"
    endpoint_policy = str(task.context.get("endpoint_policy") or "")
    should_validate_exact_endpoints = (
        endpoint_policy == "exact_frontier_pair"
        or operator == "assignment_read"
    )
    if not should_validate_exact_endpoints:
        return None
    source = graph.nodes[candidate.source_frontier_node_id]
    target = graph.nodes[candidate.sink_frontier_node_id]
    if not valid_static_semantic_fact_relation(graph, task, operator, source, target):
        return "missing_static_support_fact"
    return None


def _is_llm_validated_handoff_candidate(candidate: CandidateGap) -> bool:
    return bool(
        candidate.diagnostics.get("object_state_handoff")
        or candidate.diagnostics.get("dynamic_dispatch_handoff")
        or candidate.diagnostics.get("dynamic_config_handoff")
    )


def _selected_anchor_coverage_stats(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    selected_candidates: list[CandidateGap],
) -> dict[str, int | float | str | bool]:
    selected_left_ids = {candidate.source_frontier_node_id for candidate in selected_candidates}
    selected_right_ids = {candidate.sink_frontier_node_id for candidate in selected_candidates}
    source_frontier = set(corridor.context.source_frontier_node_ids)
    sink_frontier = set(corridor.context.sink_frontier_node_ids)
    source_region = set(corridor.context.source_region)
    sink_region = set(corridor.context.sink_region)
    return {
        "phase2_selected_source_anchor_endpoint_coverage": len(selected_left_ids & set(graph.source_ids)),
        "phase2_selected_sink_anchor_endpoint_coverage": len(selected_right_ids & set(graph.sink_ids)),
        "phase2_selected_source_frontier_coverage": len(selected_left_ids & source_frontier),
        "phase2_selected_sink_frontier_coverage": len(selected_right_ids & sink_frontier),
        "phase2_selected_source_region_coverage": len(selected_left_ids & source_region),
        "phase2_selected_sink_region_coverage": len(selected_right_ids & sink_region),
        "phase2_source_anchor_count": len(graph.source_ids),
        "phase2_sink_anchor_count": len(graph.sink_ids),
        "phase2_source_frontier_count": len(source_frontier),
        "phase2_sink_frontier_count": len(sink_frontier),
    }
