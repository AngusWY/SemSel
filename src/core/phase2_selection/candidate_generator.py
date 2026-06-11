from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ProgramNodeKind, SemanticFact, SemanticFactKind
from core.phase2_selection.frontier import FrontierBuilder
from core.phase2_selection.profiles import suppresses_semantic_selection, uses_semantic_selection
from core.phase2_selection.types import (
    FrontierBuildResult,
    CandidateGap,
    CandidateGapOperator,
    CandidateGapRole,
)

@dataclass(frozen=True)
class CandidateGenerationConfig:
    max_candidates_per_pair: int = 3
    max_frontier_pairs: int = 1_000
    max_candidate_endpoints_per_side: int = 256
    max_pair_candidate_product: int = 100_000
    selection_profile: str = "semantic"


@dataclass(frozen=True)
class CandidateGenerationResult:
    candidates: list[CandidateGap]
    stats: dict[str, int | float | str | bool]


class CandidateGenerator:
    def __init__(self, config: CandidateGenerationConfig | None = None) -> None:
        self.config = config or CandidateGenerationConfig()

    def extract(
        self,
        graph: ProgramFactGraph,
        corridor: FrontierBuildResult | None = None,
    ) -> list[CandidateGap]:
        return self.extract_with_stats(graph, corridor).candidates

    def extract_with_stats(
        self,
        graph: ProgramFactGraph,
        corridor: FrontierBuildResult | None = None,
    ) -> CandidateGenerationResult:
        corridor = corridor or FrontierBuilder().build(graph)
        left_ids = _candidate_endpoint_ids(
            graph,
            corridor,
            side="source",
            max_endpoints=self.config.max_candidate_endpoints_per_side,
            selection_profile=self.config.selection_profile,
        )
        right_ids = _candidate_endpoint_ids(
            graph,
            corridor,
            side="sink",
            max_endpoints=self.config.max_candidate_endpoints_per_side,
            selection_profile=self.config.selection_profile,
        )
        left_ids, right_ids, budget_stats = _cap_pair_product(
            left_ids,
            right_ids,
            self.config.max_pair_candidate_product,
        )
        pairs = _frontier_pairs(
            graph,
            left_ids,
            right_ids,
            max_pairs=self.config.max_frontier_pairs,
            selection_profile=self.config.selection_profile,
        )
        state_candidates: list[CandidateGap] = []
        dispatch_candidates: list[CandidateGap] = []
        if uses_semantic_selection(self.config.selection_profile):
            state_candidates = _object_state_handoff_candidates(
                graph,
                corridor,
                left_ids,
                selection_profile=self.config.selection_profile,
            )
            dispatch_candidates = _dynamic_handoff_candidates(
                graph,
                corridor,
                source_ids=[candidate.sink_frontier_node_id for candidate in state_candidates],
                target_ids=right_ids,
                selection_profile=self.config.selection_profile,
            )
            config_candidates = _dynamic_config_handoff_candidates(
                graph,
                corridor,
                source_ids=left_ids,
                target_ids=right_ids,
                selection_profile=self.config.selection_profile,
            )
        else:
            config_candidates = []
        candidates = _dedupe_candidates([
            *state_candidates,
            *dispatch_candidates,
            *config_candidates,
            *[
                candidate
                for left_id, right_id in pairs
                if (
                    candidate := _candidate_for_pair(
                        graph,
                        corridor,
                        left_id,
                        right_id,
                        selection_profile=self.config.selection_profile,
                    )
                )
                is not None
            ],
        ])
        stats = {
            **budget_stats,
            "phase2_candidate_generation_profile": self.config.selection_profile,
            "phase2_pair_candidates_total": len(left_ids) * len(right_ids),
            "phase2_pair_rejected_same_node": sum(1 for left, right in pairs if left == right),
            "phase2_pair_rejected_static_edge": 0,
            "phase2_pair_rejected_same_file_order": 0,
            "phase2_pair_rejected_low_signal": 0,
            "phase2_pair_ranked_before_per_left_cap": len(left_ids) * len(right_ids),
            "phase2_pair_ranked_after_per_left_cap": len(pairs),
            "phase2_pairs_selected": len(pairs),
            "phase2_pair_global_cap": max(self.config.max_frontier_pairs, 0),
            "phase2_pair_per_left_cap": 0,
            "phase2_object_state_handoff_candidates": len(state_candidates),
            "phase2_dynamic_handoff_seed_candidates": len(dispatch_candidates),
            "phase2_dynamic_config_handoff_candidates": len(config_candidates),
            "phase2_raw_candidates": len(candidates),
            "phase2_deduped_candidates": len(candidates),
            **_operator_count_stats(candidates, prefix="phase2_deduped_candidate_operator"),
        }
        return CandidateGenerationResult(candidates=candidates, stats=stats)


def _candidate_endpoint_ids(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    *,
    side: str,
    max_endpoints: int,
    selection_profile: str = "semantic",
) -> list[str]:
    context = corridor.context
    if side == "source":
        seeds = [
            *context.source_frontier_node_ids,
            *context.source_region,
            *context.source_anchor_ids,
            *graph.source_ids,
        ]
    else:
        seeds = [
            *context.sink_frontier_node_ids,
            *context.sink_region,
            *context.sink_anchor_ids,
            *graph.sink_ids,
        ]
    if not seeds:
        seeds = list(graph.nodes)
    ordered = sorted(
        dict.fromkeys(node_id for node_id in seeds if node_id in graph.nodes),
        key=lambda node_id: _endpoint_rank(
            graph,
            node_id,
            side=side,
            selection_profile=selection_profile,
        ),
    )
    return ordered[: max(max_endpoints, 0)] if max_endpoints else ordered


def _cap_pair_product(
    left_ids: list[str],
    right_ids: list[str],
    budget: int,
) -> tuple[list[str], list[str], dict[str, int | bool]]:
    before = len(left_ids) * len(right_ids)
    if budget <= 0 or before <= budget:
        return left_ids, right_ids, {
            "phase2_pair_candidate_budget": budget,
            "phase2_pair_candidate_budget_applied": False,
            "phase2_pair_candidates_before_pair_budget": before,
            "phase2_pair_candidate_budget_dropped_estimate": 0,
        }
    while left_ids and right_ids and len(left_ids) * len(right_ids) > budget:
        if len(left_ids) >= len(right_ids):
            left_ids = left_ids[:-1]
        else:
            right_ids = right_ids[:-1]
    after = len(left_ids) * len(right_ids)
    return left_ids, right_ids, {
        "phase2_pair_candidate_budget": budget,
        "phase2_pair_candidate_budget_applied": True,
        "phase2_pair_candidates_before_pair_budget": before,
        "phase2_pair_candidate_budget_dropped_estimate": max(0, before - after),
    }


def _frontier_pairs(
    graph: ProgramFactGraph,
    left_ids: list[str],
    right_ids: list[str],
    *,
    max_pairs: int,
    selection_profile: str = "semantic",
) -> list[tuple[str, str]]:
    pairs = [
        (left_id, right_id)
        for left_id in left_ids
        for right_id in right_ids
        if left_id != right_id
    ]
    pairs.sort(
        key=lambda pair: _pair_rank(
            graph,
            pair[0],
            pair[1],
            selection_profile=selection_profile,
        )
    )
    return pairs[: max(max_pairs, 0)] if max_pairs else pairs


def _candidate_for_pair(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    left_id: str,
    right_id: str,
    *,
    selection_profile: str = "semantic",
) -> CandidateGap | None:
    suppress_semantic = suppresses_semantic_selection(selection_profile)
    left_facts = [] if suppress_semantic else graph.semantic_facts_for_node(left_id)
    right_facts = [] if suppress_semantic else graph.semantic_facts_for_node(right_id)
    operator = _operator_for_facts(left_facts, right_facts)
    fact_ids = tuple(fact.id for fact in [*left_facts, *right_facts])
    diagnostics = {
        "selection_profile": selection_profile,
        "reason": (
            "structural_frontier_pair"
            if suppress_semantic
            else "frontier_missing_typed_fact" if not fact_ids else "semantic_fact_candidate"
        ),
        "source_anchor_distance": _anchor_distance(graph, left_id, graph.source_ids),
        "sink_anchor_distance": _anchor_distance(graph, right_id, graph.sink_ids),
        "corridor_anchor_distance": min(
            _anchor_distance(graph, left_id, graph.source_ids),
            _anchor_distance(graph, right_id, graph.sink_ids),
        ),
    }
    if not suppress_semantic:
        diagnostics.update(
            {
                "left_label": _node_label(graph, left_id),
                "right_label": _node_label(graph, right_id),
                "semantic_signature": _semantic_signature(left_facts, right_facts),
                "semantic_token_overlap": len(
                    _semantic_tokens(left_facts) & _semantic_tokens(right_facts)
                ),
            }
        )
    return CandidateGap(
        candidate_id=f"candidate:{operator.value}:{left_id}->{right_id}",
        source_region_id="region:source",
        sink_region_id="region:sink",
        source_frontier_node_id=left_id,
        sink_frontier_node_id=right_id,
        operator_family=operator,
        semantic_fact_ids=fact_ids,
        missing_fact_kinds=() if fact_ids or suppress_semantic else ("semantic_fact",),
        confidence_gap=_confidence_gap(operator, fact_ids),
        estimated_cost=_estimated_cost(operator, fact_ids),
        selection_role=_role_for_pair(corridor, left_id, right_id),
        diagnostics=diagnostics,
    )


_RECEIVER_CALL_RE = re.compile(
    r"\b(?P<receiver>[A-Za-z_$][A-Za-z0-9_$]*)\s*\.\s*(?P<method>[A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)


def _object_state_handoff_candidates(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    source_ids: list[str],
    *,
    selection_profile: str,
) -> list[CandidateGap]:
    candidates: list[CandidateGap] = []
    seen: set[tuple[str, int, str, str]] = set()
    for source_id in source_ids:
        source = graph.nodes.get(source_id)
        if source is None or source.source_span is None:
            continue
        if _has_semantic_fact_kind(graph, source_id, SemanticFactKind.GUARD):
            continue
        call = _receiver_call_for_node(source)
        if call is None:
            continue
        receiver, method = call
        if not _looks_like_state_write(method):
            continue
        if _node_text_contains_only_receiver(source, receiver):
            continue
        target_id = _later_receiver_argument_node(
            graph,
            source_id=source_id,
            receiver=receiver,
            excluded_method=method,
        )
        if target_id is None:
            continue
        key = (
            source.source_span.file_path,
            source.source_span.start_line,
            _normalize_identifier(receiver),
            target_id,
        )
        if key in seen:
            continue
        seen.add(key)
        support_node_ids = _same_line_support_node_ids(graph, source_id, call_name=method)
        target_call = _same_line_callsite_node_id(graph, target_id)
        if target_call:
            support_node_ids.append(target_call)
        candidates.append(
            _special_candidate(
                graph,
                corridor,
                source_id,
                target_id,
                CandidateGapOperator.STATE_CARRIER_HANDOFF,
                selection_profile=selection_profile,
                reason="object_state_argument_handoff",
                diagnostics={
                    "object_state_handoff": True,
                    "state_receiver": receiver,
                    "state_write_method": method,
                    "state_consumer_call": _node_call_name(graph.nodes[target_id]),
                    "semantic_signature": (
                        f"object_state_argument_handoff:"
                        f"{_normalize_identifier(method)}:{_normalize_identifier(receiver)}"
                    ),
                    "support_node_ids": ",".join(dict.fromkeys(support_node_ids)),
                },
                estimated_cost=0.35,
                confidence_gap=0.15,
            )
        )
    return candidates


def _dynamic_handoff_candidates(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    *,
    source_ids: list[str],
    target_ids: list[str],
    selection_profile: str,
) -> list[CandidateGap]:
    candidates: list[CandidateGap] = []
    seen: set[tuple[str, str]] = set()
    for source_id in dict.fromkeys(source_ids):
        source = graph.nodes.get(source_id)
        if source is None or source.source_span is None:
            continue
        source_call = _node_call_name(source)
        if not source_call:
            continue
        for target_id in target_ids:
            target = graph.nodes.get(target_id)
            if target is None or target.source_span is None or source_id == target_id:
                continue
            target_call = _node_call_name(target)
            if not target_call:
                continue
            if not _call_name_prefix_handoff(source_call, target_call):
                continue
            if not _argument_shape_matches(graph, source_id, target_id):
                continue
            key = (source_id, target_id)
            if key in seen:
                continue
            seen.add(key)
            support_node_ids = _same_line_support_node_ids(graph, source_id, call_name=source_call)
            support_node_ids.extend(
                _implementation_scope_support_node_ids(
                    graph,
                    source_id=source_id,
                    target_id=target_id,
                    source_call=source_call,
                    target_call=target_call,
                )
            )
            support_node_ids.extend(_same_line_support_node_ids(graph, target_id, call_name=target_call))
            candidates.append(
                _special_candidate(
                    graph,
                    corridor,
                    source_id,
                    target_id,
                    CandidateGapOperator.DYNAMIC_DISPATCH_BINDING,
                    selection_profile=selection_profile,
                    reason="call_to_method_name_prefix_handoff",
                    diagnostics={
                        "dynamic_dispatch_handoff": True,
                        "source_call_name": source_call,
                        "target_call_name": target_call,
                        "name_prefix_match": True,
                        "semantic_signature": (
                            f"dynamic_dispatch_handoff:"
                            f"{_normalize_identifier(source_call)}:{_normalize_identifier(target_call)}"
                        ),
                        "support_node_ids": ",".join(dict.fromkeys(support_node_ids)),
                    },
                    estimated_cost=0.35,
                    confidence_gap=0.15,
                )
            )
    return candidates


def _dynamic_config_handoff_candidates(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    *,
    source_ids: list[str],
    target_ids: list[str],
    selection_profile: str,
) -> list[CandidateGap]:
    candidates: list[CandidateGap] = []
    seen: set[tuple[str, str]] = set()
    for source_id in dict.fromkeys(source_ids):
        source = graph.nodes.get(source_id)
        if source is None or source.source_span is None:
            continue
        if not _is_dynamic_config_input_node(graph, source_id):
            continue
        for target_id in dict.fromkeys(target_ids):
            target = graph.nodes.get(target_id)
            if target is None or target.source_span is None or source_id == target_id:
                continue
            if not _is_dynamic_config_execution_node(graph, target_id):
                continue
            support_node_ids = _dynamic_config_support_node_ids(
                graph,
                source_id=source_id,
                target_id=target_id,
                exclude={source_id, target_id},
            )
            if not _has_dynamic_config_support_shape(graph, support_node_ids):
                continue
            key = (source_id, target_id)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                _special_candidate(
                    graph,
                    corridor,
                    source_id,
                    target_id,
                    CandidateGapOperator.INPUT_CONFIG_HANDOFF,
                    selection_profile=selection_profile,
                    reason="dynamic_config_handoff",
                    diagnostics={
                        "dynamic_config_handoff": True,
                        "semantic_signature": "dynamic_config_handoff",
                        "support_node_ids": ",".join(support_node_ids),
                    },
                    estimated_cost=0.35,
                    confidence_gap=0.15,
                )
            )
    return candidates


_DYNAMIC_CONFIG_INPUT_CATEGORIES = {
    "external_input_value",
    "input_object",
    "request_payload",
    "user_input",
}
_DYNAMIC_CONFIG_TARGET_CATEGORIES = {
    "code_value",
    "execution_config",
}
_DYNAMIC_CONFIG_INPUT_TOKENS = {
    "body",
    "component",
    "config",
    "configuration",
    "input",
    "model",
    "payload",
    "plugin",
    "provider",
    "request",
    "tool",
}
_DYNAMIC_CONFIG_LOADER_TOKENS = {
    "build",
    "class",
    "create",
    "factory",
    "from",
    "getattr",
    "import",
    "importlib",
    "instantiate",
    "instantiation",
    "load",
    "loader",
    "resolve",
    "schema",
    "validate",
    "validation",
}
_DYNAMIC_CONFIG_EXECUTION_TOKENS = {
    "code",
    "compile",
    "eval",
    "exec",
    "function",
    "global",
    "globals",
    "imports",
    "lambda",
}


def _is_dynamic_config_input_node(graph: ProgramFactGraph, node_id: str) -> bool:
    node = graph.nodes[node_id]
    categories = _node_value_categories(node)
    if categories & _DYNAMIC_CONFIG_INPUT_CATEGORIES:
        return True
    tokens = _node_text_tokens(node)
    return bool(tokens & _DYNAMIC_CONFIG_INPUT_TOKENS) and bool(
        tokens & {"config", "configuration", "component", "model", "tool", "plugin", "provider"}
    )


def _is_dynamic_config_execution_node(graph: ProgramFactGraph, node_id: str) -> bool:
    node = graph.nodes[node_id]
    categories = _node_value_categories(node)
    if categories & _DYNAMIC_CONFIG_TARGET_CATEGORIES:
        return True
    tokens = _node_text_tokens(node)
    call_name = _normalize_identifier(_node_call_name(node))
    if call_name in {"exec", "eval", "compile"}:
        return True
    return bool(tokens & {"exec", "eval", "compile"})


def _dynamic_config_support_node_ids(
    graph: ProgramFactGraph,
    *,
    source_id: str,
    target_id: str,
    exclude: set[str],
    max_nodes: int = 14,
) -> list[str]:
    source = graph.nodes.get(source_id)
    target = graph.nodes.get(target_id)
    candidates: list[tuple[int, int, int, str]] = []
    for node_id, node in graph.nodes.items():
        if node_id in exclude or node.source_span is None:
            continue
        score = _dynamic_config_support_score(node) + _dynamic_config_support_bonus(
            node,
            source=source,
            target=target,
        )
        if score <= 0:
            continue
        candidates.append((
            _dynamic_config_support_stage(node, source=source, target=target),
            -score,
            node.source_span.start_line,
            node_id,
        ))
    selected: list[str] = []
    selected_locations: set[tuple[str, int]] = set()
    stage_quotas = {0: 6, 1: 3, 2: 1, 3: 4}
    for stage, quota in stage_quotas.items():
        stage_added = 0
        for _, _, _, node_id in sorted(item for item in candidates if item[0] == stage):
            before = len(selected)
            _append_dynamic_support_node(graph, selected, selected_locations, node_id)
            if len(selected) > before:
                stage_added += 1
            if len(selected) >= max_nodes:
                return selected
            if stage_added >= quota:
                break
    for _, _, _, node_id in sorted(candidates):
        _append_dynamic_support_node(graph, selected, selected_locations, node_id)
        if len(selected) >= max_nodes:
            break
    return selected


def _has_dynamic_config_support_shape(graph: ProgramFactGraph, support_node_ids: list[str]) -> bool:
    has_loader = False
    has_config = False
    for node_id in support_node_ids:
        node = graph.nodes[node_id]
        tokens = _node_text_tokens(node)
        categories = _node_value_categories(node)
        has_loader = has_loader or bool(tokens & _DYNAMIC_CONFIG_LOADER_TOKENS)
        has_config = has_config or bool(
            tokens & _DYNAMIC_CONFIG_INPUT_TOKENS
            or categories & (_DYNAMIC_CONFIG_INPUT_CATEGORIES | _DYNAMIC_CONFIG_TARGET_CATEGORIES)
        )
    return has_loader and has_config


def _dynamic_config_support_score(node: Any) -> int:
    tokens = _node_text_tokens(node)
    categories = _node_value_categories(node)
    score = 0
    score += 8 * len(tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS)
    score += 6 * len(categories & _DYNAMIC_CONFIG_TARGET_CATEGORIES)
    score += 5 * len(tokens & _DYNAMIC_CONFIG_INPUT_TOKENS)
    score += 4 * len(tokens & _DYNAMIC_CONFIG_LOADER_TOKENS)
    score += 4 * len(categories & _DYNAMIC_CONFIG_INPUT_CATEGORIES)
    if tokens & _DYNAMIC_CONFIG_INPUT_TOKENS and tokens & _DYNAMIC_CONFIG_LOADER_TOKENS:
        score += 6
    if tokens & _DYNAMIC_CONFIG_INPUT_TOKENS and tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS:
        score += 6
    return score


def _append_dynamic_support_node(
    graph: ProgramFactGraph,
    selected: list[str],
    selected_locations: set[tuple[str, int]],
    node_id: str,
) -> None:
    if node_id in selected:
        return
    node = graph.nodes.get(node_id)
    span = getattr(node, "source_span", None)
    if span is not None:
        key = (str(span.file_path), int(span.start_line))
        if key in selected_locations:
            return
        selected_locations.add(key)
    selected.append(node_id)


def _dynamic_config_support_bonus(
    node: Any,
    *,
    source: Any | None,
    target: Any | None,
) -> int:
    tokens = _node_text_tokens(node)
    categories = _node_value_categories(node)
    score = 0
    source_common = _source_path_common_prefix_len(node, source)
    target_common = _source_path_common_prefix_len(node, target)
    if source_common >= 4 and _looks_like_config_validation(tokens):
        score += 32
    if target_common >= 5 and _looks_like_component_loader(tokens):
        score += 30
    if _looks_like_nested_config_loader(tokens):
        score += 34
        if tokens & {"tool", "tools"}:
            score += 14
    if _same_source_file(node, target) and (
        tokens & _DYNAMIC_CONFIG_EXECUTION_TOKENS or categories & _DYNAMIC_CONFIG_TARGET_CATEGORIES
    ):
        score += 28
    if tokens & {"executor", "execution"} and not _same_source_file(node, target):
        score -= 18
    return score


def _dynamic_config_support_stage(
    node: Any,
    *,
    source: Any | None,
    target: Any | None,
) -> int:
    tokens = _node_text_tokens(node)
    if _source_path_common_prefix_len(node, source) >= 4 and _looks_like_config_validation(tokens):
        return 0
    if _source_path_common_prefix_len(node, target) >= 5 and _looks_like_component_loader(tokens):
        return 1
    if _looks_like_nested_config_loader(tokens):
        return 2
    if _same_source_file(node, target):
        return 3
    return 4


def _looks_like_config_validation(tokens: set[str]) -> bool:
    return bool(tokens & {"validate", "validation", "instantiate", "instantiation"}) and bool(
        tokens & {"component", "config", "configuration", "model", "plugin", "provider", "tool"}
    )


def _looks_like_component_loader(tokens: set[str]) -> bool:
    return bool(tokens & {"load", "loaded", "loader", "provider", "class"}) and bool(
        tokens & {"component", "config", "configuration", "model", "plugin", "provider", "tool"}
    )


def _looks_like_nested_config_loader(tokens: set[str]) -> bool:
    return (
        bool(tokens & {"load", "loaded", "loader"})
        and bool(tokens & {"component", "config", "configuration"})
        and bool(tokens & {"tool", "tools", "plugin", "provider"})
        and not bool(tokens & {"executor", "execution"})
    )


def _source_path_common_prefix_len(left: Any | None, right: Any | None) -> int:
    left_parts = _source_path_parts(left)
    right_parts = _source_path_parts(right)
    count = 0
    for left_part, right_part in zip(left_parts, right_parts):
        if left_part != right_part:
            break
        count += 1
    return count


def _same_source_file(left: Any | None, right: Any | None) -> bool:
    left_span = getattr(left, "source_span", None)
    right_span = getattr(right, "source_span", None)
    if left_span is None or right_span is None:
        return False
    return str(left_span.file_path) == str(right_span.file_path)


def _source_path_parts(node: Any | None) -> list[str]:
    span = getattr(node, "source_span", None)
    if span is None:
        return []
    parts = [
        part.lower()
        for part in str(span.file_path).replace("\\", "/").split("/")
        if part and part != "."
    ]
    for marker in ("python",):
        indexes = [index for index, part in enumerate(parts) if part == marker]
        if indexes:
            return parts[indexes[-1]:]
    for marker in ("src", "source", "lib", "app", "packages"):
        indexes = [index for index, part in enumerate(parts) if part == marker]
        if indexes:
            return parts[indexes[-1]:]
    return parts[-8:]


def _node_value_categories(node: Any) -> set[str]:
    raw = node.properties.get("value_categories", [])
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list | tuple | set):
        return set()
    return {str(item) for item in raw if str(item)}


def _implementation_scope_support_node_ids(
    graph: ProgramFactGraph,
    *,
    source_id: str,
    target_id: str,
    source_call: str,
    target_call: str,
    max_scopes: int = 3,
    max_nodes_per_scope: int = 14,
    max_line_window: int = 40,
) -> list[str]:
    source = graph.nodes.get(source_id)
    target = graph.nodes.get(target_id)
    if source is None or target is None:
        return []
    source_call_key = _normalize_identifier(source_call)
    target_call_key = _normalize_identifier(target_call)
    if not source_call_key or not target_call_key:
        return []

    source_arg_index = _optional_int(source.properties.get("argument_index"))
    target_call_tokens = _call_match_tokens(target_call)
    target_tokens = _support_match_tokens(graph, target_id, target_call)
    source_tokens = _support_match_tokens(graph, source_id, source_call)

    method_scopes: list[tuple[tuple[int, int, str], str, str, int]] = []
    for node_id, node in graph.nodes.items():
        if node.kind != ProgramNodeKind.METHOD or node.source_span is None:
            continue
        if _normalize_identifier(_node_call_name(node)) != source_call_key:
            continue
        scope_name = str(node.properties.get("scope_name") or node.label or "")
        scope_start = _optional_int(node.properties.get("scope_start_line")) or node.source_span.start_line
        scope_nodes = _nodes_in_scope(graph, node.source_span.file_path, scope_name, scope_start)
        if not _scope_mentions_target(scope_nodes, target_call_key, target_call_tokens):
            continue
        method_scopes.append((
            _implementation_scope_rank(scope_nodes, source_arg_index, target_tokens),
            node_id,
            scope_name,
            scope_start,
        ))

    support: list[str] = []
    for _, method_id, scope_name, scope_start in sorted(method_scopes)[:max_scopes]:
        method = graph.nodes[method_id]
        if method.source_span is None:
            continue
        _append_unique(support, method_id)
        scope_nodes = _nodes_in_scope(graph, method.source_span.file_path, scope_name, scope_start)
        ranked_nodes: list[tuple[tuple[int, int, int, str], str]] = []
        for node in scope_nodes:
            if node.id == method_id or node.id in {source_id, target_id} or node.source_span is None:
                continue
            if node.source_span.start_line - method.source_span.start_line > max_line_window:
                continue
            if not _is_implementation_support_node(
                graph,
                node.id,
                source_arg_index=source_arg_index,
                source_tokens=source_tokens,
                target_tokens=target_tokens,
            ):
                continue
            ranked_nodes.append((_implementation_support_rank(node, source_arg_index), node.id))
        for _, node_id in sorted(ranked_nodes)[:max_nodes_per_scope]:
            _append_unique(support, node_id)
    return support


def _nodes_in_scope(
    graph: ProgramFactGraph,
    file_path: str,
    scope_name: str,
    scope_start: int,
) -> list[Any]:
    nodes: list[Any] = []
    for node in graph.nodes.values():
        if node.source_span is None or node.source_span.file_path != file_path:
            continue
        node_scope_start = _optional_int(node.properties.get("scope_start_line"))
        if node_scope_start != scope_start:
            continue
        node_scope_name = str(node.properties.get("scope_name") or "")
        if scope_name and node_scope_name and node_scope_name != scope_name:
            continue
        nodes.append(node)
    return sorted(
        nodes,
        key=lambda node: (
            node.source_span.start_line if node.source_span else 999_999,
            node.source_span.start_column if node.source_span and node.source_span.start_column is not None else 999_999,
            node.id,
        ),
    )


def _scope_mentions_target(nodes: list[Any], target_call_key: str, target_tokens: set[str]) -> bool:
    for node in nodes:
        if node.kind in {ProgramNodeKind.METHOD, ProgramNodeKind.PARAMETER}:
            continue
        text_key = _normalize_identifier(" ".join(_node_texts(node)))
        if target_call_key and target_call_key in text_key:
            return True
        if _node_text_tokens(node) & target_tokens:
            return True
    return False


def _implementation_scope_rank(
    nodes: list[Any],
    source_arg_index: int | None,
    target_tokens: set[str],
) -> tuple[int, int, str]:
    has_matching_parameter = any(
        node.kind == ProgramNodeKind.PARAMETER
        and (
            source_arg_index is not None
            and _optional_int(node.properties.get("argument_index")) == source_arg_index
        )
        for node in nodes
    )
    target_hits = sum(1 for node in nodes if _node_text_tokens(node) & target_tokens)
    first_line = min((node.source_span.start_line for node in nodes if node.source_span), default=999_999)
    return (-int(has_matching_parameter), -target_hits, str(first_line))


def _is_implementation_support_node(
    graph: ProgramFactGraph,
    node_id: str,
    *,
    source_arg_index: int | None,
    source_tokens: set[str],
    target_tokens: set[str],
) -> bool:
    node = graph.nodes[node_id]
    if node.kind == ProgramNodeKind.PARAMETER:
        if source_arg_index is not None and _optional_int(node.properties.get("argument_index")) == source_arg_index:
            return True
        return bool(_node_text_tokens(node) & (source_tokens | target_tokens))
    if node.kind not in {ProgramNodeKind.CALLSITE, ProgramNodeKind.RETURN, ProgramNodeKind.VALUE}:
        return False
    node_tokens = _node_text_tokens(node)
    if node_tokens & (source_tokens | target_tokens):
        return True
    call_name = _normalize_identifier(_node_call_name(node))
    return call_name in {"invoke"} or "invoke" in call_name


def _implementation_support_rank(node: Any, source_arg_index: int | None) -> tuple[int, int, int, str]:
    if node.kind == ProgramNodeKind.METHOD:
        kind_rank = 0
    elif node.kind == ProgramNodeKind.PARAMETER:
        kind_rank = 1
    elif node.kind == ProgramNodeKind.RETURN:
        kind_rank = 2
    elif node.kind == ProgramNodeKind.CALLSITE:
        kind_rank = 3
    else:
        kind_rank = 4
    argument_match = int(
        source_arg_index is None
        or _optional_int(node.properties.get("argument_index")) != source_arg_index
    )
    line = node.source_span.start_line if node.source_span is not None else 999_999
    column = (
        node.source_span.start_column
        if node.source_span is not None and node.source_span.start_column is not None
        else 999_999
    )
    return (line, argument_match, kind_rank, f"{column}:{node.id}")


def _support_match_tokens(graph: ProgramFactGraph, node_id: str, call_name: str) -> set[str]:
    tokens = _call_match_tokens(call_name)
    tokens.update(_node_semantic_tokens(graph, node_id))
    node = graph.nodes.get(node_id)
    if node is not None:
        tokens.update(_node_text_tokens(node))
    return _meaningful_support_tokens(tokens)


def _call_match_tokens(call_name: str) -> set[str]:
    tokens = set(_identifier_tokens(call_name))
    normalized = _normalize_identifier(call_name)
    if normalized:
        tokens.add(normalized)
    return _meaningful_support_tokens(tokens, min_length=4)


def _node_text_tokens(node: Any) -> set[str]:
    tokens: set[str] = set()
    for text in _node_texts(node):
        tokens.update(_string_tokens(text))
        tokens.update(_identifier_tokens(text))
    return _meaningful_support_tokens(tokens)


def _meaningful_support_tokens(tokens: set[str], *, min_length: int = 3) -> set[str]:
    stop_tokens = {
        "argument",
        "call",
        "callsite",
        "context",
        "data",
        "dataflow",
        "edge",
        "false",
        "flow",
        "frontend",
        "index",
        "name",
        "node",
        "parameter",
        "propagation",
        "role",
        "source",
        "target",
        "text",
        "token",
        "tokens",
        "true",
        "value",
    }
    return {
        token
        for token in {_normalize_identifier(token) for token in tokens}
        if len(token) >= min_length and token not in stop_tokens
    }


def _append_unique(items: list[str], item: str) -> None:
    if item not in items:
        items.append(item)


def _special_candidate(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    source_id: str,
    target_id: str,
    operator: CandidateGapOperator,
    *,
    selection_profile: str,
    reason: str,
    diagnostics: dict[str, int | float | str | bool],
    estimated_cost: float,
    confidence_gap: float,
) -> CandidateGap:
    fact_ids = _semantic_fact_ids_for_nodes(graph, [source_id, target_id])
    source_distance = _anchor_distance(graph, source_id, graph.source_ids)
    sink_distance = _anchor_distance(graph, target_id, graph.sink_ids)
    return CandidateGap(
        candidate_id=f"candidate:{operator.value}:{source_id}->{target_id}",
        source_region_id="region:source",
        sink_region_id="region:sink",
        source_frontier_node_id=source_id,
        sink_frontier_node_id=target_id,
        operator_family=operator,
        semantic_fact_ids=fact_ids,
        missing_fact_kinds=() if fact_ids else ("semantic_fact",),
        confidence_gap=confidence_gap,
        estimated_cost=estimated_cost,
        selection_role=_role_for_pair(corridor, source_id, target_id),
        diagnostics={
            "selection_profile": selection_profile,
            "reason": reason,
            "source_anchor_distance": source_distance,
            "sink_anchor_distance": sink_distance,
            "corridor_anchor_distance": min(source_distance, sink_distance),
            "left_label": _node_label(graph, source_id),
            "right_label": _node_label(graph, target_id),
            **diagnostics,
        },
    )


def _receiver_call_for_node(node: Any) -> tuple[str, str] | None:
    for text in _node_texts(node):
        match = _RECEIVER_CALL_RE.search(text)
        if match:
            return match.group("receiver"), match.group("method")
    return None


def _looks_like_state_write(method_name: str) -> bool:
    method = method_name.strip()
    if not method:
        return False
    lowered = method.lower()
    return (
        lowered.startswith(("set", "add", "put", "with"))
        or lowered in {"append", "bind", "configure", "merge", "replace", "update"}
    )


def _later_receiver_argument_node(
    graph: ProgramFactGraph,
    *,
    source_id: str,
    receiver: str,
    excluded_method: str,
    max_line_distance: int = 24,
) -> str | None:
    source = graph.nodes[source_id]
    if source.source_span is None:
        return None
    receiver_key = _normalize_identifier(receiver)
    candidates: list[tuple[int, int, int, str]] = []
    for node_id, node in graph.nodes.items():
        if node_id == source_id or node.source_span is None:
            continue
        if node.source_span.file_path != source.source_span.file_path:
            continue
        line_distance = node.source_span.start_line - source.source_span.start_line
        if line_distance <= 0 or line_distance > max_line_distance:
            continue
        call_name = _node_call_name(node)
        if call_name and _normalize_identifier(call_name) == _normalize_identifier(excluded_method):
            continue
        if not _receiver_is_passed_as_argument(node, receiver_key):
            continue
        exact_receiver_rank = 0 if _node_text_contains_only_receiver(node, receiver) else 1
        argument_rank = 0 if _optional_int(node.properties.get("argument_index")) is not None else 1
        callsite_rank = 1 if node.kind == ProgramNodeKind.CALLSITE else 0
        candidates.append((line_distance, exact_receiver_rank, argument_rank + callsite_rank, node_id))
    if not candidates:
        return None
    return sorted(candidates)[0][3]


def _receiver_is_passed_as_argument(node: Any, receiver_key: str) -> bool:
    span_text = str(node.properties.get("span_text") or node.label or "")
    if _normalize_identifier(span_text) == receiver_key and _optional_int(node.properties.get("argument_index")) is not None:
        return True
    for text in _node_texts(node):
        call_start = text.find("(")
        call_end = text.rfind(")")
        if call_start < 0 or call_end <= call_start:
            continue
        arguments = text[call_start + 1:call_end]
        if _contains_identifier(arguments, receiver_key):
            return True
    return False


def _node_text_contains_only_receiver(node: Any, receiver: str) -> bool:
    span_text = str(node.properties.get("span_text") or node.label or "").strip()
    return _normalize_identifier(span_text) == _normalize_identifier(receiver)


def _same_line_support_node_ids(
    graph: ProgramFactGraph,
    node_id: str,
    *,
    call_name: str,
) -> list[str]:
    node = graph.nodes.get(node_id)
    if node is None or node.source_span is None:
        return []
    support: list[str] = []
    call_key = _normalize_identifier(call_name)
    for candidate_id, candidate in graph.nodes.items():
        if candidate_id == node_id or candidate.source_span is None:
            continue
        if candidate.source_span.file_path != node.source_span.file_path:
            continue
        if candidate.source_span.start_line != node.source_span.start_line:
            continue
        if candidate.kind == ProgramNodeKind.CALLSITE and _normalize_identifier(_node_call_name(candidate)) == call_key:
            support.append(candidate_id)
    return support


def _same_line_callsite_node_id(graph: ProgramFactGraph, node_id: str) -> str | None:
    node = graph.nodes.get(node_id)
    if node is None or node.source_span is None:
        return None
    for candidate_id, candidate in graph.nodes.items():
        if candidate_id == node_id or candidate.source_span is None:
            continue
        if candidate.source_span.file_path != node.source_span.file_path:
            continue
        if candidate.source_span.start_line == node.source_span.start_line and candidate.kind == ProgramNodeKind.CALLSITE:
            return candidate_id
    return None


def _call_name_prefix_handoff(source_call: str, target_call: str) -> bool:
    source = _normalize_identifier(source_call)
    target = _normalize_identifier(target_call)
    if not source or not target or source == target:
        return False
    if source.startswith(target) and len(source) > len(target):
        return True
    source_tokens = _identifier_tokens(source_call)
    target_tokens = _identifier_tokens(target_call)
    if not source_tokens or not target_tokens or len(source_tokens) <= len(target_tokens):
        return False
    return source_tokens[: len(target_tokens)] == target_tokens


def _argument_shape_matches(graph: ProgramFactGraph, source_id: str, target_id: str) -> bool:
    source_tokens = _node_semantic_tokens(graph, source_id)
    target_tokens = _node_semantic_tokens(graph, target_id)
    if (source_tokens & target_tokens) - {"arg", "argument", "parameter", "value"}:
        return True
    source = graph.nodes[source_id]
    target = graph.nodes[target_id]
    return (
        _optional_int(source.properties.get("argument_index")) is not None
        and (
            target.kind == ProgramNodeKind.PARAMETER
            or _has_semantic_fact_kind(graph, target_id, SemanticFactKind.PARAMETER)
        )
    )


def _semantic_fact_ids_for_nodes(graph: ProgramFactGraph, node_ids: list[str]) -> tuple[str, ...]:
    fact_ids: list[str] = []
    for node_id in node_ids:
        for fact in graph.semantic_facts_for_node(node_id):
            fact_ids.append(fact.id)
    return tuple(dict.fromkeys(fact_ids))


def _has_semantic_fact_kind(
    graph: ProgramFactGraph,
    node_id: str,
    kind: SemanticFactKind,
) -> bool:
    return bool(graph.semantic_facts_for_node(node_id, kind=kind))


def _node_call_name(node: Any) -> str:
    value = node.properties.get("call_name")
    if value:
        return str(value)
    for fact in getattr(node, "semantic_facts", []) or []:
        call_name = fact.properties.get("call_name")
        if call_name:
            return str(call_name)
    return str(node.label or "")


def _node_semantic_tokens(graph: ProgramFactGraph, node_id: str) -> set[str]:
    node = graph.nodes.get(node_id)
    tokens: set[str] = set()
    if node is not None:
        tokens.update(_string_tokens(node.label))
        tokens.update(_string_tokens(node.properties.get("span_text")))
        tokens.update(_string_tokens(node.properties.get("context_snippet")))
    for fact in graph.semantic_facts_for_node(node_id):
        tokens.update(_string_tokens(fact.properties))
    return tokens


def _node_texts(node: Any) -> tuple[str, ...]:
    return (
        str(node.properties.get("span_text") or ""),
        str(node.properties.get("context_snippet") or ""),
        str(node.label or ""),
    )


def _contains_identifier(text: str, normalized_identifier: str) -> bool:
    return normalized_identifier in {
        _normalize_identifier(token)
        for token in re.findall(r"[A-Za-z_$][A-Za-z0-9_$]*", text)
    }


def _normalize_identifier(value: str) -> str:
    return "".join(char.lower() for char in str(value) if char.isalnum() or char == "_")


def _identifier_tokens(value: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value))
    return [
        token.lower()
        for token in re.split(r"[^A-Za-z0-9]+", text)
        if token
    ]


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _operator_for_facts(
    left_facts: list[SemanticFact],
    right_facts: list[SemanticFact],
) -> CandidateGapOperator:
    left_kinds = {fact.kind for fact in left_facts}
    right_kinds = {fact.kind for fact in right_facts}
    if SemanticFactKind.ASSIGNMENT in left_kinds and SemanticFactKind.IDENTIFIER in right_kinds:
        return CandidateGapOperator.ASSIGNMENT_BINDING
    if SemanticFactKind.CALL in left_kinds and SemanticFactKind.PARAMETER in right_kinds:
        return CandidateGapOperator.CALL_ARGUMENT_BRIDGE
    if SemanticFactKind.PARAMETER in left_kinds and SemanticFactKind.IDENTIFIER in right_kinds:
        return CandidateGapOperator.PARAMETER_BINDING
    if SemanticFactKind.CALL in left_kinds and SemanticFactKind.ASSIGNMENT in right_kinds:
        return CandidateGapOperator.RETURN_ASSIGNMENT_BRIDGE
    if SemanticFactKind.FIELD_ACCESS in left_kinds and SemanticFactKind.FIELD_ACCESS in right_kinds:
        return CandidateGapOperator.FIELD_STATE
    if SemanticFactKind.CARRIER in left_kinds and SemanticFactKind.CARRIER in right_kinds:
        return CandidateGapOperator.CARRIER_HANDOFF
    if SemanticFactKind.CALL in left_kinds and SemanticFactKind.CALL in right_kinds:
        return CandidateGapOperator.DYNAMIC_DISPATCH_BINDING
    if SemanticFactKind.TEMPLATE in left_kinds or SemanticFactKind.TEMPLATE in right_kinds:
        return CandidateGapOperator.TEMPLATE_PROVENANCE
    if SemanticFactKind.DESERIALIZATION in left_kinds or SemanticFactKind.DESERIALIZATION in right_kinds:
        return CandidateGapOperator.EXECUTION_CONFIG_HANDOFF
    if _semantic_tokens(left_facts) & _semantic_tokens(right_facts):
        return CandidateGapOperator.SEMANTIC_MARKER
    return CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE


def _role_for_pair(
    corridor: FrontierBuildResult,
    left_id: str,
    right_id: str,
) -> CandidateGapRole:
    context = corridor.context
    if left_id in context.source_region and right_id in context.sink_region:
        return CandidateGapRole.SOURCE_TO_SINK
    if left_id in context.source_region:
        return CandidateGapRole.SOURCE_SIDE
    if right_id in context.sink_region:
        return CandidateGapRole.SINK_SIDE
    if left_id in context.overlap_region or right_id in context.overlap_region:
        return CandidateGapRole.OVERLAP
    return CandidateGapRole.OFF_CORRIDOR


def _dedupe_candidates(candidates: list[CandidateGap]) -> list[CandidateGap]:
    seen: set[tuple[str, str, str]] = set()
    result: list[CandidateGap] = []
    for candidate in candidates:
        key = (candidate.operator_family.value, candidate.source_frontier_node_id, candidate.sink_frontier_node_id)
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def _operator_count_stats(
    candidates: list[CandidateGap],
    *,
    prefix: str,
) -> dict[str, int]:
    stats: dict[str, int] = {}
    for candidate in candidates:
        key = f"{prefix}_{candidate.operator_family.value}"
        stats[key] = stats.get(key, 0) + 1
    return stats


def _endpoint_rank(
    graph: ProgramFactGraph,
    node_id: str,
    *,
    side: str,
    selection_profile: str = "semantic",
) -> tuple[int, int, int, str]:
    node = graph.nodes[node_id]
    facts = graph.semantic_facts_for_node(node_id)
    anchor_rank = 0 if (node_id in graph.source_ids if side == "source" else node_id in graph.sink_ids) else 1
    fact_rank = (
        0
        if not uses_semantic_selection(selection_profile)
        else -sum(_fact_weight(fact.kind) for fact in facts)
    )
    line = node.source_span.start_line if node.source_span is not None else 999_999
    return (anchor_rank, fact_rank, line, node_id)


def _pair_rank(
    graph: ProgramFactGraph,
    left_id: str,
    right_id: str,
    *,
    selection_profile: str = "semantic",
) -> tuple[int, int, int, str, str]:
    left = graph.nodes[left_id]
    right = graph.nodes[right_id]
    same_file = int(
        left.source_span is None
        or right.source_span is None
        or left.source_span.file_path != right.source_span.file_path
    )
    left_line = left.source_span.start_line if left.source_span is not None else 0
    right_line = right.source_span.start_line if right.source_span is not None else 999_999
    line_distance = abs(right_line - left_line)
    overlap = 0
    if uses_semantic_selection(selection_profile):
        overlap = len(
            _semantic_tokens(graph.semantic_facts_for_node(left_id))
            & _semantic_tokens(graph.semantic_facts_for_node(right_id))
        )
    return (same_file, -overlap, line_distance, left_id, right_id)


def _fact_weight(kind: SemanticFactKind) -> int:
    return {
        SemanticFactKind.CALL: 8,
        SemanticFactKind.PARAMETER: 8,
        SemanticFactKind.ASSIGNMENT: 7,
        SemanticFactKind.FIELD_ACCESS: 7,
        SemanticFactKind.DESERIALIZATION: 7,
        SemanticFactKind.TEMPLATE: 7,
        SemanticFactKind.ITERATION: 5,
        SemanticFactKind.CARRIER: 5,
        SemanticFactKind.IDENTIFIER: 2,
    }.get(kind, 1)


def _confidence_gap(operator: CandidateGapOperator, fact_ids: tuple[str, ...]) -> float:
    if operator == CandidateGapOperator.DIAGNOSTIC_MISSING_FACT:
        return 1.0
    if operator == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE:
        return 0.6
    return 0.2 if fact_ids else 0.8


def _estimated_cost(operator: CandidateGapOperator, fact_ids: tuple[str, ...]) -> float:
    if operator == CandidateGapOperator.DIAGNOSTIC_MISSING_FACT:
        return 0.5
    if operator == CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE:
        return 1.0
    return max(0.5, 1.0 - min(len(fact_ids), 4) * 0.1)


def _anchor_distance(graph: ProgramFactGraph, node_id: str, anchor_ids: list[str]) -> int:
    node = graph.nodes.get(node_id)
    if node is None or node.source_span is None:
        return 999_999
    distances = []
    for anchor_id in anchor_ids:
        anchor = graph.nodes.get(anchor_id)
        if anchor is None or anchor.source_span is None:
            continue
        if anchor.source_span.file_path == node.source_span.file_path:
            distances.append(abs(anchor.source_span.start_line - node.source_span.start_line))
    return min(distances, default=999_999)


def _node_label(graph: ProgramFactGraph, node_id: str) -> str:
    node = graph.nodes.get(node_id)
    return str(node.label if node is not None else node_id)


def _semantic_signature(
    left_facts: list[SemanticFact],
    right_facts: list[SemanticFact],
) -> str:
    tokens = sorted(_semantic_tokens(left_facts) | _semantic_tokens(right_facts))
    return ",".join(tokens[:16]) if tokens else "semantic-unknown"


def _semantic_tokens(facts: list[SemanticFact]) -> set[str]:
    tokens: set[str] = set()
    for fact in facts:
        for value in fact.properties.values():
            tokens.update(_string_tokens(value))
    return tokens


def _string_tokens(value: object) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, list | tuple | set):
        result: set[str] = set()
        for item in value:
            result.update(_string_tokens(item))
        return result
    normalized = "".join(char.lower() if char.isalnum() else " " for char in str(value))
    return {part for part in normalized.split() if len(part) >= 2}
