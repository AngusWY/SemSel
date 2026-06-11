from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Protocol

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ResolutionTask
from core.phase2_selection.orchestrator import TaskSelectionResult
from core.phase2_selection.profiles import suppresses_semantic_selection


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: str | None = None,
    ) -> Any:
        ...


@dataclass(frozen=True)
class Phase2LLMSelectionConfig:
    max_selected: int
    max_candidates: int = 40
    prompt_template_version: str = "selector-advisor-v1"


@dataclass(frozen=True)
class Phase2LLMSelectionResult:
    selection: TaskSelectionResult
    stats: dict[str, int | float | str | bool]
    llm_invocations: int


class Phase2LLMTaskSelector:


    def __init__(
        self,
        llm: ChatClient,
        config: Phase2LLMSelectionConfig,
    ) -> None:
        self.llm = llm
        self.config = config

    def select(
        self,
        graph: ProgramFactGraph,
        selection: TaskSelectionResult,
    ) -> Phase2LLMSelectionResult:
        max_selected = max(0, self.config.max_selected)
        if max_selected == 0 or not selection.llm_tasks:
            filtered = _copy_selection(selection, [])
            stats = _screen_stats(selection, filtered, enabled=True, fallback=False)
            filtered = _selection_with_stats(filtered, stats)
            return Phase2LLMSelectionResult(
                selection=filtered,
                stats=stats,
                llm_invocations=0,
            )

        candidates = _ranked_candidates(selection.llm_tasks)[: max(1, self.config.max_candidates)]
        if len(candidates) <= max_selected:
            filtered = _copy_selection(selection, candidates)
            stats = _screen_stats(selection, filtered, enabled=True, fallback=False)
            stats["phase2_llm_selection_candidate_tasks"] = len(candidates)
            filtered = _selection_with_stats(filtered, stats)
            return Phase2LLMSelectionResult(
                selection=filtered,
                stats=stats,
                llm_invocations=0,
            )

        fallback = False
        fallback_reason = ""
        invalid_count = 0
        local_anchor_preserved = False
        try:
            response = self.llm.chat(
                _messages(graph, candidates, max_selected, self.config.prompt_template_version),
                response_format="json",
            )
            payload = _extract_payload(response)
            selected_ids = _selected_ids(payload)
            candidate_by_task_id = {task.id: task for task in candidates}
            candidate_by_gap_id = {
                str(task.context.get("candidate_id")): task
                for task in candidates
                if task.context.get("candidate_id")
            }
            selected_reasons = _decision_reasons(payload, "selected")
            rejected_reasons = _decision_reasons(payload, "rejected")
            advisor_summary = _advisor_summary(payload)
            selected: list[ResolutionTask] = []
            seen_task_ids: set[str] = set()
            for selected_id in selected_ids:
                task = candidate_by_task_id.get(selected_id) or candidate_by_gap_id.get(selected_id)
                if task is None:
                    invalid_count += 1
                    continue
                if len(selected) >= max_selected:
                    continue
                if task.id in seen_task_ids:
                    continue
                selected.append(task)
                seen_task_ids.add(task.id)
            if not selected:
                fallback = True
                fallback_reason = "empty_or_invalid_selection"
                selected = candidates[:max_selected]
            else:
                selected, local_anchor_preserved = _preserve_local_anchor(
                    selected,
                    candidates,
                    max_selected,
                )
        except Exception as exc:
            fallback = True
            fallback_reason = f"{type(exc).__name__}:{str(exc)[:160]}"
            invalid_count = 0
            selected = candidates[:max_selected]
            selected_reasons = {}
            rejected_reasons = {}
            advisor_summary = ""

        filtered = _copy_selection(selection, selected)
        advisor_stats = _advisor_stats(
            selected=selected,
            candidates=candidates,
            selected_reasons=selected_reasons,
            rejected_reasons=rejected_reasons,
            advisor_summary=advisor_summary,
            fallback=fallback,
        )
        stats = _screen_stats(selection, filtered, enabled=True, fallback=fallback)
        stats.update(
            {
                "phase2_llm_selection_candidate_tasks": len(candidates),
                "phase2_llm_selection_invalid_selected_ids": invalid_count,
                "phase2_llm_selection_local_anchor_preserved": 1 if local_anchor_preserved else 0,
                "phase2_llm_selection_fallback_reason": fallback_reason,
                "phase2_llm_selection_prompt_template_version": self.config.prompt_template_version,
                **advisor_stats,
            }
        )
        filtered = _selection_with_stats(filtered, stats)
        return Phase2LLMSelectionResult(
            selection=filtered,
            stats=stats,
            llm_invocations=1,
        )


def _messages(
    graph: ProgramFactGraph,
    candidates: list[ResolutionTask],
    max_selected: int,
    prompt_template_version: str,
) -> list[dict[str, str]]:
    if _structural_only_candidates(candidates):
        return _structural_messages(graph, candidates, max_selected, prompt_template_version)
    prompt = {
        "prompt_template_version": prompt_template_version,
        "goal": "Rerank or reject existing bounded repair candidates before relation repair.",
        "output_contract": {
            "selected": [
                {
                    "candidate_id": "one of allowed_candidate_ids",
                    "decision": "select",
                    "reason": "short reason grounded in semantic_relevance, chain_progress, or noise_risk",
                }
            ],
            "rejected": [
                {
                    "candidate_id": "one of allowed_candidate_ids",
                    "decision": "reject",
                    "reason": "short reason grounded in candidate fields",
                }
            ],
            "advisor_summary": "one sentence summary of the selection tradeoff",
            "max_selected": max_selected,
            "invalid_outputs_are_ignored": True,
        },
        "selector_policy": {
            "advisor_boundary": (
                "You are not a candidate generator or proof checker. You only advise "
                "which existing bounded candidates should be analyzed next."
            ),
            "hard_constraints": [
                "Only select ids from allowed_candidate_ids or allowed_gap_candidate_ids.",
                "Do not create new gaps, endpoints, node ids, or paths.",
                "Do not claim that the final security finding is proved.",
                "Do not select broad end-to-end shortcuts when a narrower frontier-local candidate is available.",
                "Prefer receiver-state or dynamic-dispatch handoffs over guard-only predicate shortcuts when both are available.",
            ],
            "signals": {
                "semantic_relevance": (
                    "Endpoint facts share meaningful argument, parameter, field, resource, "
                    "call target, or sink-demand semantics."
                ),
                "chain_progress": (
                    "Repairing the gap expands the currently reachable region, connects to the "
                    "target-relevant region, or closes the first missing frontier."
                ),
                "noise_risk": (
                    "Candidate is broad, generic, distant, weakly supported, or mostly a token match."
                ),
            },
        },
        "selection_criteria": [
            "Prefer high chain_progress when semantic_relevance is sufficient.",
            "Prefer concrete semantic_relevance from calls, parameters, assignments, fields, resources, or sink demand.",
            "Reject high noise_risk shortcuts, logging/debug/config/metadata branches, and vague token matches.",
            "Prefer local, verifiable gaps that can be resolved from bounded context.",
        ],
        "allowed_candidate_ids": [task.id for task in candidates],
        "allowed_gap_candidate_ids": [
            str(task.context.get("candidate_id"))
            for task in candidates
            if task.context.get("candidate_id")
        ],
        "source_anchor_ids": list(graph.source_ids),
        "sink_anchor_ids": list(graph.sink_ids),
        "candidates": [_candidate_card(graph, task) for task in candidates],
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a constrained static-analysis selector advisor. Return one JSON "
                "object. Select only listed candidate ids, explain using the provided "
                "semantic_relevance, chain_progress, and noise_risk signals, and do not "
                "invent endpoints, gaps, paths, or final proof claims."
            ),
        },
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]


def _structural_messages(
    graph: ProgramFactGraph,
    candidates: list[ResolutionTask],
    max_selected: int,
    prompt_template_version: str,
) -> list[dict[str, str]]:
    prompt = {
        "prompt_template_version": prompt_template_version,
        "goal": "Rerank or reject existing structural repair candidates before relation repair.",
        "output_contract": {
            "selected": [
                {
                    "candidate_id": "one of allowed_candidate_ids",
                    "decision": "select",
                    "reason": "short reason grounded in topology, distance, or source/sink role",
                }
            ],
            "rejected": [
                {
                    "candidate_id": "one of allowed_candidate_ids",
                    "decision": "reject",
                    "reason": "short reason grounded in candidate fields",
                }
            ],
            "advisor_summary": "one sentence summary of the selection tradeoff",
            "max_selected": max_selected,
            "invalid_outputs_are_ignored": True,
        },
        "selector_policy": {
            "advisor_boundary": (
                "You are not a candidate generator or proof checker. You only advise "
                "which existing bounded structural candidates should be analyzed next."
            ),
            "hard_constraints": [
                "Only select ids from allowed_candidate_ids or allowed_gap_candidate_ids.",
                "Do not create new gaps, endpoints, node ids, or paths.",
                "Do not claim that the final security finding is proved.",
                "Use only source/sink role, graph distance, node kind, file path, and line span.",
            ],
            "signals": {
                "topology_progress": (
                    "Candidate endpoints are close to the source and sink regions or close "
                    "the first visible structural gap."
                ),
                "noise_risk": "Candidate is broad, distant, off-corridor, or structurally ambiguous.",
            },
        },
        "selection_criteria": [
            "Prefer candidates on the source-to-sink corridor.",
            "Prefer smaller source/sink anchor distance.",
            "Reject broad off-corridor or distant candidates.",
            "Prefer local candidates that can be checked from bounded source context.",
        ],
        "allowed_candidate_ids": [task.id for task in candidates],
        "allowed_gap_candidate_ids": [
            str(task.context.get("candidate_id"))
            for task in candidates
            if task.context.get("candidate_id")
        ],
        "source_anchor_ids": list(graph.source_ids),
        "sink_anchor_ids": list(graph.sink_ids),
        "candidates": [_structural_candidate_card(graph, task) for task in candidates],
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a constrained static-analysis selector advisor. Return one JSON "
                "object. Select only listed candidate ids using structural candidate fields; "
                "do not invent endpoints, gaps, paths, or final proof claims."
            ),
        },
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]


def _structural_only_candidates(candidates: list[ResolutionTask]) -> bool:
    return bool(candidates) and all(
        suppresses_semantic_selection(str(task.context.get("selection_profile") or ""))
        for task in candidates
    )


def _candidate_card(graph: ProgramFactGraph, task: ResolutionTask) -> dict[str, Any]:
    candidate_diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(candidate_diagnostics, dict):
        candidate_diagnostics = {}
    diagnostic_keys = (
        "left_label",
        "right_label",
        "semantic_signature",
        "semantic_frontier_relevance",
        "semantic_frontier_chain_utility",
        "semantic_frontier_risk_penalty",
        "semantic_frontier_score",
        "semantic_frontier_pair_shared_tokens",
        "semantic_frontier_sink_shared_tokens",
        "object_state_handoff",
        "dynamic_dispatch_handoff",
        "dynamic_config_handoff",
        "state_receiver",
        "state_write_method",
        "state_consumer_call",
        "source_call_name",
        "target_call_name",
        "support_node_ids",
        "operator_reason",
        "continuity_tokens",
    )
    return {
        "task_id": task.id,
        "candidate_id": task.id,
        "gap_candidate_id": str(task.context.get("candidate_id") or ""),
        "operator_family": str(task.context.get("operator_family") or ""),
        "gap_operator": str(task.context.get("gap_operator") or ""),
        "selection_role": str(task.context.get("selection_role") or ""),
        "priority_score": task.priority_score,
        "selection_features": dict(task.selection_features),
        "endpoint_summary": _endpoint_summary(graph, task, candidate_diagnostics),
        "signals": _signal_card(task, candidate_diagnostics),
        "semantic_support": _semantic_support_card(task, candidate_diagnostics),
        "diagnostics": {
            key: candidate_diagnostics[key]
            for key in diagnostic_keys
            if key in candidate_diagnostics
        },
        "nodes": [_node_card(graph, node_id) for node_id in task.graph_node_ids[:4]],
    }


def _structural_candidate_card(graph: ProgramFactGraph, task: ResolutionTask) -> dict[str, Any]:
    candidate_diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(candidate_diagnostics, dict):
        candidate_diagnostics = {}
    diagnostic_keys = (
        "selection_profile",
        "reason",
        "source_anchor_distance",
        "sink_anchor_distance",
        "corridor_anchor_distance",
    )
    return {
        "task_id": task.id,
        "candidate_id": task.id,
        "gap_candidate_id": str(task.context.get("candidate_id") or ""),
        "operator_family": str(task.context.get("operator_family") or ""),
        "gap_operator": str(task.context.get("gap_operator") or ""),
        "selection_role": str(task.context.get("selection_role") or ""),
        "priority_score": task.priority_score,
        "selection_features": dict(task.selection_features),
        "endpoint_summary": _structural_endpoint_summary(graph, task),
        "structural_signals": {
            key: candidate_diagnostics[key]
            for key in (
                "source_anchor_distance",
                "sink_anchor_distance",
                "corridor_anchor_distance",
            )
            if key in candidate_diagnostics
        },
        "diagnostics": {
            key: candidate_diagnostics[key]
            for key in diagnostic_keys
            if key in candidate_diagnostics
        },
        "nodes": [_structural_node_card(graph, node_id) for node_id in task.graph_node_ids[:4]],
    }


def _node_card(graph: ProgramFactGraph, node_id: str) -> dict[str, Any]:
    node = graph.nodes.get(node_id)
    if node is None:
        return {"id": node_id, "missing": True}
    return {
        "id": node_id,
        "kind": node.kind.value,
        "label": _short_text(node.label, 180),
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
        "properties": {
            key: _short_text(node.properties.get(key), 180)
            for key in (
                "call_name",
                "scope_name",
                "span_text",
            )
            if key in node.properties
        },
    }


def _structural_node_card(graph: ProgramFactGraph, node_id: str) -> dict[str, Any]:
    node = graph.nodes.get(node_id)
    if node is None:
        return {"id": node_id, "missing": True}
    return {
        "id": node.id,
        "kind": node.kind.value,
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
    }


def _endpoint_summary(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    candidate_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    left_id = task.graph_node_ids[0] if task.graph_node_ids else ""
    right_id = task.graph_node_ids[1] if len(task.graph_node_ids) > 1 else ""
    return {
        "left": _endpoint_card(graph, left_id, candidate_diagnostics.get("left_label")),
        "right": _endpoint_card(graph, right_id, candidate_diagnostics.get("right_label")),
    }


def _structural_endpoint_summary(
    graph: ProgramFactGraph,
    task: ResolutionTask,
) -> dict[str, Any]:
    left_id = task.graph_node_ids[0] if task.graph_node_ids else ""
    right_id = task.graph_node_ids[1] if len(task.graph_node_ids) > 1 else ""
    return {
        "left": _structural_endpoint_card(graph, left_id),
        "right": _structural_endpoint_card(graph, right_id),
    }


def _endpoint_card(graph: ProgramFactGraph, node_id: str, label_hint: Any) -> dict[str, Any]:
    node = graph.nodes.get(node_id)
    if node is None:
        return {"node_id": node_id, "label": _short_text(label_hint or "", 180)}
    return {
        "node_id": node.id,
        "kind": node.kind.value,
        "label": _short_text(label_hint or node.label, 180),
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
    }


def _structural_endpoint_card(graph: ProgramFactGraph, node_id: str) -> dict[str, Any]:
    node = graph.nodes.get(node_id)
    if node is None:
        return {"node_id": node_id, "missing": True}
    return {
        "node_id": node.id,
        "kind": node.kind.value,
        "source_span": node.source_span.model_dump(mode="json") if node.source_span else None,
    }


def _signal_card(task: ResolutionTask, candidate_diagnostics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    relevance = _signal_value(task, candidate_diagnostics, "semantic_frontier_relevance")
    progress = _signal_value(task, candidate_diagnostics, "semantic_frontier_chain_utility")
    noise = _signal_value(task, candidate_diagnostics, "semantic_frontier_risk_penalty")
    return {
        "semantic_relevance": {
            "score": relevance,
            "evidence": _compact_evidence(
                candidate_diagnostics.get("semantic_frontier_pair_shared_tokens"),
                candidate_diagnostics.get("semantic_frontier_sink_shared_tokens"),
                candidate_diagnostics.get("semantic_signature"),
            ),
        },
        "chain_progress": {
            "score": progress,
            "evidence": _compact_evidence(
                candidate_diagnostics.get("operator_reason"),
                task.context.get("selection_role"),
                task.context.get("expected_relation_family"),
            ),
        },
        "noise_risk": {
            "score": noise,
            "evidence": _compact_evidence(
                candidate_diagnostics.get("semantic_frontier_risk_penalty"),
                candidate_diagnostics.get("continuity_tokens"),
            ),
        },
    }


def _signal_value(
    task: ResolutionTask,
    candidate_diagnostics: dict[str, Any],
    key: str,
) -> float:
    value = task.selection_features.get(key)
    if isinstance(value, int | float):
        return round(float(value), 4)
    value = candidate_diagnostics.get(key)
    if isinstance(value, int | float):
        return round(float(value), 4)
    if key == "semantic_frontier_relevance":
        fallback = task.selection_features.get("semantic_frontier_score")
        if isinstance(fallback, int | float):
            return round(float(fallback), 4)
    return 0.0


def _semantic_support_card(task: ResolutionTask, candidate_diagnostics: dict[str, Any]) -> dict[str, Any]:
    fact_ids = task.context.get("semantic_fact_ids")
    if not isinstance(fact_ids, list | tuple):
        fact_ids = []
    return {
        "fact_ids": [str(item) for item in fact_ids],
        "missing_fact_kinds": [str(item) for item in task.context.get("missing_fact_kinds", []) or []],
        "shared_tokens": _compact_evidence(
            candidate_diagnostics.get("semantic_frontier_pair_shared_tokens"),
            candidate_diagnostics.get("semantic_frontier_sink_shared_tokens"),
        ),
    }


def _compact_evidence(*values: Any) -> list[str]:
    evidence: list[str] = []
    for value in values:
        if value is None or value == "":
            continue
        if isinstance(value, int | float):
            evidence.append(str(round(float(value), 4)))
            continue
        if isinstance(value, list | tuple | set | frozenset):
            for item in value:
                text = str(item).strip()
                if text and text not in evidence:
                    evidence.append(_short_text(text, 120))
            continue
        text = str(value).strip()
        if text and text not in evidence:
            evidence.append(_short_text(text, 120))
    return evidence[:8]


def _short_text(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        text = " ".join(value.split())
        return text[:limit]
    if isinstance(value, list | tuple):
        return [_short_text(item, limit) for item in value[:8]]
    return value


def _extract_payload(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        choices = response.get("choices")
        if choices:
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                payload = _parse_json_object(content)
                if isinstance(payload, dict):
                    return payload
        if "selected" in response:
            return response
    raise ValueError("selector advisor response did not contain a JSON object")


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        payload = json.loads(fenced.group(1))
        if isinstance(payload, dict):
            return payload
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        payload, _end = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(payload, dict):
            return payload
    raise ValueError("selector advisor response content is not valid JSON")


def _selected_ids(payload: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("selected_task_ids", "selected_candidate_ids", "selected_candidate_ids"):
        value = payload.get(key)
        if isinstance(value, list | tuple):
            ids.extend(str(item) for item in value if str(item))
    selected = payload.get("selected")
    if isinstance(selected, list | tuple):
        for item in selected:
            if isinstance(item, str):
                ids.append(item)
            elif isinstance(item, dict):
                for key in ("task_id", "candidate_id", "candidate_id"):
                    value = item.get(key)
                    if value:
                        ids.append(str(value))
                        break
    return ids


def _preserve_local_anchor(
    selected: list[ResolutionTask],
    candidates: list[ResolutionTask],
    max_selected: int,
) -> tuple[list[ResolutionTask], bool]:
    if max_selected <= 0 or not candidates:
        return selected[:max_selected], False
    anchor = candidates[0]
    if any(task.id == anchor.id for task in selected):
        return selected[:max_selected], False

    merged = [anchor]
    for task in selected:
        if task.id != anchor.id and len(merged) < max_selected:
            merged.append(task)
    return merged, True


def _decision_reasons(payload: dict[str, Any], key: str) -> dict[str, str]:
    value = payload.get(key)
    if not isinstance(value, list | tuple):
        return {}
    reasons: dict[str, str] = {}
    for item in value:
        if isinstance(item, str):
            reasons.setdefault(item, "")
            continue
        if not isinstance(item, dict):
            continue
        identifier = ""
        for id_key in ("task_id", "candidate_id", "candidate_id"):
            raw_id = item.get(id_key)
            if raw_id:
                identifier = str(raw_id)
                break
        if not identifier:
            continue
        reason = item.get("reason")
        reasons[identifier] = str(reason or "")
    return reasons


def _advisor_summary(payload: dict[str, Any]) -> str:
    value = payload.get("advisor_summary") or payload.get("summary") or ""
    if not isinstance(value, str):
        return ""
    return str(_short_text(value, 500))


def _advisor_stats(
    *,
    selected: list[ResolutionTask],
    candidates: list[ResolutionTask],
    selected_reasons: dict[str, str],
    rejected_reasons: dict[str, str],
    advisor_summary: str,
    fallback: bool,
) -> dict[str, int | float | str | bool]:
    candidate_by_task_id = {task.id: task for task in candidates}
    candidate_by_gap_id = {
        str(task.context.get("candidate_id")): task
        for task in candidates
        if task.context.get("candidate_id")
    }

    selected_ids = [] if fallback else [task.id for task in selected]
    input_top_ids = [task.id for task in candidates[: len(selected)]]
    selected_explanations: dict[str, str] = {}
    for raw_id, reason in selected_reasons.items():
        task = candidate_by_task_id.get(raw_id) or candidate_by_gap_id.get(raw_id)
        if task is not None and task.id in selected_ids and reason:
            selected_explanations[task.id] = reason

    rejected_ids: list[str] = []
    rejected_explanations: dict[str, str] = {}
    invalid_rejected = 0
    for raw_id, reason in rejected_reasons.items():
        task = candidate_by_task_id.get(raw_id) or candidate_by_gap_id.get(raw_id)
        if task is None:
            invalid_rejected += 1
            continue
        if task.id in rejected_ids:
            continue
        rejected_ids.append(task.id)
        if reason:
            rejected_explanations[task.id] = reason

    explanations = {
        "selected": selected_explanations,
        "rejected": rejected_explanations,
    }
    return {
        "phase2_llm_selection_advisor_selected_ids": ",".join(selected_ids),
        "phase2_llm_selection_advisor_rejected_ids": ",".join(rejected_ids),
        "phase2_llm_selection_advisor_invalid_rejected_ids": invalid_rejected,
        "phase2_llm_selection_input_top_ids": ",".join(input_top_ids),
        "phase2_llm_selection_changed_selection": (
            0 if fallback or selected_ids == input_top_ids else 1
        ),
        "phase2_llm_selection_advisor_summary": advisor_summary,
        "phase2_llm_selection_advisor_explanations_json": json.dumps(
            explanations,
            ensure_ascii=False,
            sort_keys=True,
        ),
    }


def _ranked_candidates(tasks: list[ResolutionTask]) -> list[ResolutionTask]:
    return sorted(
        tasks,
        key=lambda task: (
            float(task.selection_features.get("semantic_frontier_score", 0.0)),
            float(task.selection_features.get("semantic_frontier_chain_utility", 0.0)),
            _handoff_rank_bonus(task),
            float(task.priority_score),
            -float(task.selection_features.get("semantic_frontier_risk_penalty", 0.0)),
            task.id,
        ),
        reverse=True,
    )


def _handoff_rank_bonus(task: ResolutionTask) -> float:
    diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(diagnostics, dict):
        return 0.0
    if diagnostics.get("object_state_handoff"):
        return 1.0
    if diagnostics.get("dynamic_dispatch_handoff"):
        return 0.9
    if diagnostics.get("dynamic_config_handoff"):
        return 0.95
    return 0.0


def _copy_selection(
    selection: TaskSelectionResult,
    llm_tasks: list[ResolutionTask],
) -> TaskSelectionResult:
    stats = {
        **_drop_selected_task_stats(selection.stats),
        **_selected_task_stats(llm_tasks),
        "selected_tasks": len(llm_tasks),
        "selected_task_count": len(llm_tasks),
        "selected_gap_count": len(llm_tasks),
        "covered_gaps": len(llm_tasks),
        "selected_total_tasks": len(llm_tasks),
        "llm_selected_tasks": len(llm_tasks),
    }
    return TaskSelectionResult(
        tasks=llm_tasks,
        llm_tasks=llm_tasks,
        stats=stats,
    )


def _drop_selected_task_stats(stats: dict[str, int | float | str | bool]) -> dict[str, int | float | str | bool]:
    return {
        key: value
        for key, value in stats.items()
        if key != "selected_candidate_ids"
        and not key.startswith("selected_operator_")
        and not key.startswith("selected_candidate_operator_")
    }


def _selected_task_stats(tasks: list[ResolutionTask]) -> dict[str, int | float | str | bool]:
    candidate_ids = [str(task.context.get("candidate_id")) for task in tasks if task.context.get("candidate_id")]
    stats: dict[str, int | float | str | bool] = {
        "selected_candidate_ids": ",".join(candidate_ids),
        "selected_bridge_gaps": sum(
            1 for task in tasks
            if str(task.context.get("selection_role") or "") == "source_to_sink_bridge"
        ),
    }
    for task in tasks:
        operator = str(task.context.get("operator_family") or task.context.get("gap_operator") or "")
        if not operator:
            continue
        stats[f"selected_operator_{operator}"] = int(stats.get(f"selected_operator_{operator}", 0) or 0) + 1
        stats[f"selected_candidate_operator_{operator}"] = int(stats.get(f"selected_candidate_operator_{operator}", 0) or 0) + 1
    return stats


def _selection_with_stats(
    selection: TaskSelectionResult,
    stats: dict[str, int | float | str | bool],
) -> TaskSelectionResult:
    return TaskSelectionResult(
        tasks=selection.tasks,
        llm_tasks=selection.llm_tasks,
        stats=stats,
    )


def _screen_stats(
    before: TaskSelectionResult,
    after: TaskSelectionResult,
    *,
    enabled: bool,
    fallback: bool,
) -> dict[str, int | float | str | bool]:
    return {
        **after.stats,
        "phase2_llm_selection_enabled": 1 if enabled else 0,
        "phase2_llm_selection_input_tasks": len(before.llm_tasks),
        "phase2_llm_selection_selected_tasks": len(after.llm_tasks),
        "phase2_llm_selection_dropped_tasks": max(0, len(before.llm_tasks) - len(after.llm_tasks)),
        "phase2_llm_selection_fallback": 1 if fallback else 0,
    }
