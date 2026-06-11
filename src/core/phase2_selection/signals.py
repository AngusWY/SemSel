

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, SemanticFactKind
from core.phase2_selection.types import FrontierBuildResult, CandidateGap, CandidateGapOperator, CandidateGapRole


_SIGNAL_TOKEN_KEYS = (
    "argument_tokens",
    "body_tokens",
    "config_tokens",
    "field_tokens",
    "identifier_tokens",
    "input_tokens",
    "parameter_tokens",
    "payload_tokens",
    "request_tokens",
    "resource_tokens",
    "return_tokens",
    "result_tokens",
    "target_tokens",
    "tokens",
    "value_tokens",
)

_LOW_VALUE_TOKENS = {
    "cache",
    "config",
    "configuration",
    "context",
    "debug",
    "debug_ctx",
    "env",
    "environment",
    "logger",
    "logging",
    "metadata",
    "metric",
    "metrics",
    "namespace",
    "option",
    "options",
    "setting",
    "settings",
    "state",
    "test",
    "trace",
}

_WEAK_MATCH_TOKENS = {
    "ctx",
    "context",
    "data",
    "item",
    "object",
    "obj",
    "self",
    "state",
    "tmp",
    "value",
    "var",
}

_PAYLOAD_TOKENS = {
    "arg",
    "argument",
    "body",
    "cmd",
    "code",
    "command",
    "content",
    "classname",
    "data",
    "databasename",
    "destpath",
    "expr",
    "extension",
    "file",
    "fileoutputstream",
    "filename",
    "generatorinput",
    "host",
    "input",
    "json",
    "message",
    "param",
    "parameter",
    "params",
    "path",
    "payload",
    "preparestatement",
    "query",
    "request",
    "schema",
    "serializer",
    "sql",
    "tableid",
    "tablename",
    "template",
    "text",
    "uri",
    "url",
}

_NOISY_OPERATORS = {
    CandidateGapOperator.GENERIC_CORRIDOR_BRIDGE,
    CandidateGapOperator.SEMANTIC_MARKER,
}


@dataclass(frozen=True)
class _NodeProfile:
    tokens: frozenset[str]
    signal_tokens: frozenset[str]
    fact_kinds: frozenset[str]


@dataclass(frozen=True)
class _FrontierProfile:
    node_ids: frozenset[str]
    region_ids: frozenset[str]
    tokens: frozenset[str]
    signal_tokens: frozenset[str]


def annotate_candidate_signals(
    graph: ProgramFactGraph,
    corridor: FrontierBuildResult,
    candidates: list[CandidateGap],
    *,
    enabled: bool = True,
) -> tuple[list[CandidateGap], dict[str, int | float | str | bool]]:

    if not enabled:
        return candidates, {
            **_empty_stats(),
            "semantic_frontier_selection_enabled": 0,
        }
    if not candidates:
        return [], {
            **_empty_stats(),
            "semantic_frontier_selection_enabled": 1,
        }

    source = _frontier_profile(
        graph,
        frontier_ids=set(corridor.context.source_frontier_node_ids),
        region_ids=set(corridor.context.source_region),
        anchor_ids=set(corridor.context.source_anchor_ids),
    )
    sink = _frontier_profile(
        graph,
        frontier_ids=set(corridor.context.sink_frontier_node_ids),
        region_ids=set(corridor.context.sink_region),
        anchor_ids=set(corridor.context.sink_anchor_ids),
    )

    annotated: list[CandidateGap] = []
    source_hits = 0
    sink_hits = 0
    noisy = 0
    total_score = 0.0
    max_score = 0.0
    for candidate in candidates:
        left = _node_profile(graph, candidate.source_frontier_node_id)
        right = _node_profile(graph, candidate.sink_frontier_node_id)
        signals = _score_candidate(candidate, left, right, source, sink)
        source_hits += int(bool(signals["semantic_frontier_source_hit"]))
        sink_hits += int(bool(signals["semantic_frontier_sink_demand_hit"]))
        noisy += int(float(signals["semantic_frontier_risk_penalty"]) > 0.0)
        score = float(signals["semantic_frontier_score"])
        total_score += score
        max_score = max(max_score, score)
        annotated.append(
            replace(
                candidate,
                diagnostics={
                    **candidate.diagnostics,
                    **signals,
                },
            )
        )

    return annotated, {
        "semantic_frontier_selection_enabled": 1,
        "semantic_frontier_annotated_candidates": len(annotated),
        "semantic_frontier_source_hits": source_hits,
        "semantic_frontier_sink_demand_hits": sink_hits,
        "semantic_frontier_noisy_candidates": noisy,
        "semantic_frontier_max_score": round(max_score, 4),
        "semantic_frontier_avg_score": round(total_score / max(1, len(annotated)), 4),
        "semantic_frontier_source_token_count": len(source.signal_tokens),
        "semantic_frontier_sink_token_count": len(sink.signal_tokens),
    }


def _score_candidate(
    candidate: CandidateGap,
    left: _NodeProfile,
    right: _NodeProfile,
    source: _FrontierProfile,
    sink: _FrontierProfile,
) -> dict[str, int | float | str | bool]:
    has_static_support = bool(candidate.semantic_fact_ids or candidate.static_support_edge_ids)
    left_attached = candidate.source_frontier_node_id in source.region_ids
    right_attached = candidate.sink_frontier_node_id in sink.region_ids
    source_hit = left_attached or bool(left.signal_tokens & source.signal_tokens)
    sink_hit = right_attached or bool(right.signal_tokens & sink.signal_tokens)
    pair_shared = (left.signal_tokens & right.signal_tokens) - _WEAK_MATCH_TOKENS
    frontier_shared = (left.signal_tokens & source.signal_tokens) | (
        right.signal_tokens & sink.signal_tokens
    )
    sink_demand_shared = right.signal_tokens & sink.signal_tokens

    frontier_relevance = min(
        1.0,
        (0.25 if left_attached else 0.0)
        + (0.25 if right_attached else 0.0)
        + min(0.25, 0.08 * len(pair_shared))
        + min(0.25, 0.05 * len(frontier_shared - _WEAK_MATCH_TOKENS)),
    )
    source_to_sink_hit = (
        candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
        and source_hit
        and sink_hit
    )
    frontier_progress = 0.45 if source_hit and sink_hit else 0.0
    if source_to_sink_hit and not has_static_support:
        frontier_progress = 0.2
    chain_utility = min(
        1.0,
        frontier_progress
        + (0.25 if sink_demand_shared else 0.0)
        + (0.15 if candidate.semantic_fact_ids else 0.0)
        + (0.15 if candidate.static_support_edge_ids else 0.0),
    )
    risk = _risk_penalty(candidate, left, right, pair_shared)
    if candidate.diagnostics.get("object_state_handoff"):
        frontier_relevance = max(frontier_relevance, 0.95)
        chain_utility = max(chain_utility, 0.95)
        risk = min(risk, 0.05)
    if candidate.diagnostics.get("dynamic_dispatch_handoff"):
        frontier_relevance = max(frontier_relevance, 0.9)
        chain_utility = max(chain_utility, 0.95)
        risk = min(risk, 0.08)
    if candidate.diagnostics.get("dynamic_config_handoff"):
        frontier_relevance = max(frontier_relevance, 0.95)
        chain_utility = max(chain_utility, 0.95)
        risk = min(risk, 0.05)
    score = max(0.0, frontier_relevance + chain_utility - risk)
    return {
        "semantic_frontier_relevance": round(frontier_relevance, 4),
        "semantic_frontier_chain_utility": round(chain_utility, 4),
        "semantic_frontier_risk_penalty": round(risk, 4),
        "semantic_frontier_score": round(score, 4),
        "semantic_frontier_source_hit": source_hit,
        "semantic_frontier_sink_demand_hit": sink_hit,
        "semantic_frontier_pair_shared_tokens": ",".join(sorted(pair_shared)[:8]),
        "semantic_frontier_sink_shared_tokens": ",".join(sorted(sink_demand_shared)[:8]),
    }


def _risk_penalty(
    candidate: CandidateGap,
    left: _NodeProfile,
    right: _NodeProfile,
    pair_shared: set[str],
) -> float:
    risk = 0.0
    tokens = left.tokens | right.tokens
    low_value = tokens & _LOW_VALUE_TOKENS
    payload = tokens & _PAYLOAD_TOKENS
    if low_value and len(payload) <= 1:
        risk += min(0.45, 0.15 * len(low_value))
    if candidate.operator_family in _NOISY_OPERATORS and not pair_shared:
        risk += 0.35
    if (
        "guard" in left.fact_kinds
        and candidate.operator_family
        in {CandidateGapOperator.CALL_ARGUMENT_BRIDGE, CandidateGapOperator.DYNAMIC_DISPATCH_BINDING}
        and candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
    ):
        risk += 0.75
    if (
        candidate.selection_role == CandidateGapRole.SOURCE_TO_SINK
        and not candidate.semantic_fact_ids
        and not candidate.static_support_edge_ids
    ):
        risk += 0.35
    line_distance = _numeric_diagnostic(candidate, "line_distance")
    corridor_distance = _numeric_diagnostic(candidate, "corridor_anchor_distance")
    if candidate.operator_family in _NOISY_OPERATORS and (
        line_distance > 80 or corridor_distance > 12
    ):
        risk += 0.35
    if not candidate.semantic_fact_ids and not candidate.static_support_edge_ids:
        risk += 0.15
    return min(1.0, risk)


def _frontier_profile(
    graph: ProgramFactGraph,
    *,
    frontier_ids: set[str],
    region_ids: set[str],
    anchor_ids: set[str],
) -> _FrontierProfile:
    node_ids = set(frontier_ids) | set(anchor_ids)
    if not node_ids:
        node_ids = set(region_ids)
    tokens: set[str] = set()
    signal_tokens: set[str] = set()
    for node_id in node_ids:
        profile = _node_profile(graph, node_id)
        tokens.update(profile.tokens)
        signal_tokens.update(profile.signal_tokens)
    return _FrontierProfile(
        node_ids=frozenset(node_ids),
        region_ids=frozenset(region_ids | frontier_ids | anchor_ids),
        tokens=frozenset(tokens),
        signal_tokens=frozenset(signal_tokens - _WEAK_MATCH_TOKENS),
    )


def _node_profile(graph: ProgramFactGraph, node_id: str) -> _NodeProfile:
    tokens: set[str] = set()
    signal_tokens: set[str] = set()
    fact_kinds: set[str] = set()
    node = graph.nodes.get(node_id)
    if node is not None:
        tokens.update(_tokenize(node.id))
        tokens.update(_tokenize(node.label))
        for key in (
            "assignment_target",
            "call_name",
            "context_snippet",
            "declaration_name",
            "span_text",
            "stable_key",
        ):
            tokens.update(_tokenize(node.properties.get(key)))
        for key in _SIGNAL_TOKEN_KEYS:
            signal_tokens.update(_tokenize(node.properties.get(key)))
    for fact in graph.semantic_facts_for_node(node_id):
        fact_kinds.add(fact.kind.value)
        signal_tokens.update(_fact_signal_tokens(fact.kind, fact.properties))
        for key, value in fact.properties.items():
            if key in _SIGNAL_TOKEN_KEYS or key.endswith("_name") or key.endswith("_key"):
                tokens.update(_tokenize(value))
    for unit in graph.semantic_units.values():
        if node_id not in set(unit.get("node_ids") or []):
            continue
        tokens.update(_tokenize(unit.get("stable_key")))
        tokens.update(_tokenize(unit.get("kind")))
        signal_tokens.update(_tokenize(unit.get("tokens")))
        props = unit.get("properties")
        if isinstance(props, dict):
            for key in _SIGNAL_TOKEN_KEYS:
                signal_tokens.update(_tokenize(props.get(key)))
    tokens.update(signal_tokens)
    return _NodeProfile(
        tokens=frozenset(tokens),
        signal_tokens=frozenset(signal_tokens - _WEAK_MATCH_TOKENS),
        fact_kinds=frozenset(fact_kinds),
    )


def _fact_signal_tokens(kind: SemanticFactKind, properties: dict[str, Any]) -> set[str]:
    tokens: set[str] = set()
    for key in _SIGNAL_TOKEN_KEYS:
        tokens.update(_tokenize(properties.get(key)))
    for key in (
        "argument_key",
        "call_name",
        "channel",
        "field",
        "fields",
        "identifier",
        "key",
        "parameter_name",
        "target",
    ):
        tokens.update(_tokenize(properties.get(key)))
    if kind in {SemanticFactKind.TEMPLATE, SemanticFactKind.DESERIALIZATION}:
        tokens.add(kind.value)
    return tokens


def _tokenize(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        raw_values = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_values = [str(item) for item in value]
    else:
        raw_values = [str(value)]
    tokens: set[str] = set()
    for raw in raw_values:
        text = raw.strip().lower()
        if not text:
            continue
        for token in re.split(r"[^a-zA-Z0-9_]+", text):
            if not token:
                continue
            tokens.add(token)
            tokens.update(piece for piece in token.split("_") if piece)
    return tokens


def _numeric_diagnostic(candidate: CandidateGap, key: str) -> float:
    value = candidate.diagnostics.get(key)
    if isinstance(value, int | float):
        return float(value)
    return 999_999.0


def _empty_stats() -> dict[str, int | float | str | bool]:
    return {
        "semantic_frontier_annotated_candidates": 0,
        "semantic_frontier_source_hits": 0,
        "semantic_frontier_sink_demand_hits": 0,
        "semantic_frontier_noisy_candidates": 0,
        "semantic_frontier_max_score": 0.0,
        "semantic_frontier_avg_score": 0.0,
        "semantic_frontier_source_token_count": 0,
        "semantic_frontier_sink_token_count": 0,
    }
