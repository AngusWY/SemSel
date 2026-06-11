from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from pydantic import ValidationError

from core.phase3_repair.admission import (
    _negative_relation_claim_rejection,
    _quality_tier,
    _validate_relation_payload,
)
from core.phase3_repair.proof import (
    build_evidence_proof,
)
from core.phase3_repair.policy import (
    operator_policy_for_task,
)
from core.phase3_repair.llm_response import (
    _extract_payload,
    _relation_payloads,
)
from core.phase3_repair.repair_prompt import build_messages_for_task, _retryable_rejection
from core.phase3_repair.evidence_support import (
    _augment_source_spans_from_task_waypoints,
    _frontier_pair_endpoint_spans,
    _frontier_pair_evidence_text,
    _missing_intermediate_support_contract,
)
from core.phase3_repair.types import (
    ChatClient,
    EvidenceRejection,
    GapRepairResult,
)
from core.phase1_pfg_extraction.pfg import (
    EvidenceQualityTier,
    EvidenceRelation,
    EvidenceRelationKind,
    ProgramFactGraph,
    Provenance,
    ResolutionTask,
    SemanticEvidenceFact,
    SourceSpan,
)

class GapRepairer:
    def __init__(
        self,
        llm: ChatClient,
        *,
        frontend: str = "llm",
        max_attempts: int = 2,
        parallel_workers: int = 1,
        prompt_template_version: str = "bounded-gap-repair-v1",
    ) -> None:
        self.llm = llm
        self.frontend = frontend
        self.max_attempts = max(1, max_attempts)
        self.parallel_workers = max(1, parallel_workers)
        self.prompt_template_version = prompt_template_version

    def resolve(
        self,
        graph: ProgramFactGraph,
        tasks: list[ResolutionTask],
    ) -> GapRepairResult:
        if self.parallel_workers > 1 and len(tasks) > 1:
            return self._resolve_parallel(graph, tasks)
        return self._resolve_sequential(graph, tasks)

    def _resolve_sequential(
        self,
        graph: ProgramFactGraph,
        tasks: list[ResolutionTask],
    ) -> GapRepairResult:
        evidence: list[SemanticEvidenceFact] = []
        rejections: list[EvidenceRejection] = []
        for index, task in enumerate(tasks):
            facts, final_rejection = self._resolve_one(
                graph,
                task,
                index,
            )
            evidence.extend(facts)
            if final_rejection is not None:
                rejections.append(final_rejection)

        return GapRepairResult(
            evidence=evidence,
            rejections=rejections,
        )

    def _resolve_parallel(
        self,
        graph: ProgramFactGraph,
        tasks: list[ResolutionTask],
    ) -> GapRepairResult:
        results: list[
            tuple[list[SemanticEvidenceFact], EvidenceRejection | None]
            | None
        ] = [
            None for _ in tasks
        ]
        max_workers = min(self.parallel_workers, len(tasks))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(self._resolve_one, graph, task, index): index
                for index, task in enumerate(tasks)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                results[index] = future.result()

        evidence: list[SemanticEvidenceFact] = []
        rejections: list[EvidenceRejection] = []
        for result in results:
            if result is None:
                continue
            facts, rejection = result
            evidence.extend(facts)
            if rejection is not None:
                rejections.append(rejection)
        return GapRepairResult(
            evidence=evidence,
            rejections=rejections,
        )

    def _resolve_one(
        self,
        graph: ProgramFactGraph,
        task: ResolutionTask,
        index: int,
    ) -> tuple[list[SemanticEvidenceFact], EvidenceRejection | None]:
        heuristic_fact = _generated_handoff_evidence(
            graph,
            task,
            index=index,
        )
        if heuristic_fact is not None:
            return [heuristic_fact], None
        feedback: EvidenceRejection | None = None
        final_rejection: EvidenceRejection | None = None
        for attempt in range(self.max_attempts):
            payload, rejection = self._request_payload(
                graph,
                task,
                feedback=feedback,
            )
            if rejection is not None:
                final_rejection = rejection
                if attempt + 1 < self.max_attempts and _retryable_rejection(rejection.reason):
                    feedback = rejection
                    continue
                break
            facts, rejection = self._payload_to_evidence(
                payload,
                graph=graph,
                task=task,
                index=index,
            )
            if rejection is not None:
                final_rejection = rejection
                if attempt + 1 < self.max_attempts and _retryable_rejection(rejection.reason):
                    feedback = rejection
                    continue
                break
            return facts, None
        return [], final_rejection

    def _request_payload(
        self,
        graph: ProgramFactGraph,
        task: ResolutionTask,
        *,
        feedback: EvidenceRejection | None = None,
    ) -> tuple[dict[str, Any], EvidenceRejection | None]:
        response: Any = ""
        try:
            response = self.llm.chat(
                self._messages_for_task(graph, task, feedback=feedback),
                response_format="json",
            )
        except Exception as exc:
            return {}, EvidenceRejection(task.id, "llm_request_failed", str(exc))
        try:
            return _extract_payload(response), None
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return {}, EvidenceRejection(task.id, "invalid_json", str(exc))

    def _payload_to_evidence(
        self,
        payload: dict[str, Any],
        *,
        graph: ProgramFactGraph,
        task: ResolutionTask,
        index: int,
    ) -> tuple[list[SemanticEvidenceFact], EvidenceRejection | None]:
        status = str(payload.get("status") or "resolved").strip().lower()
        if status in {"partial", "partially_resolved"}:
            return [], EvidenceRejection(
                task.id,
                "partial_support_contract",
                "; ".join(str(item) for item in payload.get("missing_segments", [])),
            )
        if status in {"rejected", "reject"}:
            return [], EvidenceRejection(
                task.id,
                "llm_rejected_gap",
                "; ".join(str(item) for item in payload.get("boundary_notes", [])),
            )
        relation_payloads = _relation_payloads(payload)
        if not relation_payloads:
            return [], EvidenceRejection(task.id, "missing_relation")
        policy = operator_policy_for_task(task)
        if len(relation_payloads) > policy.max_relations:
            return [], EvidenceRejection(task.id, "too_many_relations")
        if payload.get("source_spans"):
            try:
                source_spans = _source_spans_from_payload(payload["source_spans"])
            except (TypeError, ValueError, ValidationError) as exc:
                return [], EvidenceRejection(task.id, "invalid_evidence_schema", str(exc))
        else:
            source_spans = _frontier_pair_endpoint_spans(graph, task, relation_payloads)
            if not source_spans:
                return [], EvidenceRejection(task.id, "missing_source_spans")

        facts: list[SemanticEvidenceFact] = []
        for relation_index, relation_payload in enumerate(relation_payloads):
            rejection = _validate_relation_payload(graph, task, relation_payload, policy)
            if rejection is not None:
                return [], rejection
            negative_relation_rejection = _negative_relation_claim_rejection(
                payload,
                relation_payload,
            )
            if negative_relation_rejection is not None:
                return [], EvidenceRejection(task.id, negative_relation_rejection)
            try:
                evidence_text = str(payload.get("evidence_text") or "")
                if not evidence_text:
                    evidence_text = _frontier_pair_evidence_text(
                        graph,
                        task,
                        relation_payload,
                    )
                source_spans = _augment_source_spans_from_task_waypoints(
                    graph,
                    task,
                    relation_payload,
                    source_spans,
                )
                support_rejection = _missing_intermediate_support_contract(
                    graph,
                    task,
                    relation_payload,
                    source_spans,
                    evidence_text=evidence_text,
                    limitations=" ".join(str(item) for item in payload.get("limitations", [])),
                )
                if support_rejection is not None:
                    return [], support_rejection
                confidence, confidence_defaulted = _evidence_confidence(payload, task)
                quality_tier = _quality_tier(
                    graph,
                    task,
                    relation_payload,
                    source_spans,
                    relation_count=len(relation_payloads),
                    policy=policy,
                )
                proof = build_evidence_proof(
                    task,
                    relation_payload,
                    policy,
                    quality_tier=quality_tier,
                )
                facts.append(
                    SemanticEvidenceFact(
                        id=f"evidence:{index}:{relation_index}:{task.id}",
                        task_id=task.id,
                        relation=EvidenceRelation.model_validate(relation_payload),
                        language=task.language,
                        frontend=self.frontend,
                        confidence=confidence,
                        quality_tier=quality_tier,
                        evidence_text=evidence_text,
                        source_spans=source_spans,
                        limitations=[
                            str(item) for item in payload.get("limitations", [])
                        ],
                        proof=proof,
                        provenance=[
                            Provenance(
                                frontend=self.frontend,
                                language=task.language,
                                raw_ids=[task.id],
                                details={
                                    "task_kind": task.kind.value,
                                    "llm_model": str(getattr(self.llm, "model", "")),
                                    "relation_index": relation_index,
                                    "confidence_defaulted": confidence_defaulted,
                                    "quality_tier": quality_tier.value,
                                    "gap_operator": policy.name,
                                    "proof_granularity": proof.granularity.value,
                                    "admission_tier": proof.admission_tier.value,
                                    "endpoint_policy": proof.endpoint_policy.value,
                                    "prompt_template_version": self.prompt_template_version,
                                },
                            )
                        ],
                    )
                )
            except (TypeError, ValueError, ValidationError) as exc:
                return [], EvidenceRejection(task.id, "invalid_evidence_schema", str(exc))
        return facts, None

    def _messages_for_task(
        self,
        graph: ProgramFactGraph,
        task: ResolutionTask,
        *,
        feedback: EvidenceRejection | None = None,
    ) -> list[dict[str, str]]:
        return build_messages_for_task(
            graph,
            task,
            prompt_template_version=self.prompt_template_version,
            feedback=feedback,
        )


def _source_spans_from_payload(items: Any) -> list[SourceSpan]:
    if not isinstance(items, list | tuple):
        raise TypeError("source_spans must be a list")
    spans: list[SourceSpan] = []
    for item in items:
        if isinstance(item, str):
            spans.append(_source_span_from_string(item))
        else:
            spans.append(SourceSpan.model_validate(item))
    return spans


def _source_span_from_string(value: str) -> SourceSpan:
    match = re.match(r"^(.*):(\d+):(\d+):(\d+):(\d+)$", value.strip())
    if match:
        file_path, start_line, start_column, end_line, end_column = match.groups()
        return SourceSpan(
            file_path=file_path,
            start_line=int(start_line),
            start_column=int(start_column),
            end_line=int(end_line),
            end_column=int(end_column),
        )
    match = re.match(r"^(.*):(\d+):(\d+)$", value.strip())
    if match:
        file_path, line, column = match.groups()
        return SourceSpan(
            file_path=file_path,
            start_line=int(line),
            start_column=int(column),
            end_line=int(line),
            end_column=int(column),
        )
    raise ValueError(f"invalid source span string: {value}")


def _generated_handoff_evidence(
    graph: ProgramFactGraph,
    task: ResolutionTask,
    *,
    index: int,
) -> SemanticEvidenceFact | None:
    if len(task.graph_node_ids) < 2:
        return None
    diagnostics = task.context.get("candidate_diagnostics")
    if not isinstance(diagnostics, dict):
        return None
    is_state_handoff = bool(diagnostics.get("object_state_handoff"))
    is_dynamic_handoff = bool(diagnostics.get("dynamic_dispatch_handoff"))
    is_dynamic_config_handoff = bool(diagnostics.get("dynamic_config_handoff"))
    if not is_state_handoff and not is_dynamic_handoff and not is_dynamic_config_handoff:
        return None
    source_id, target_id = task.graph_node_ids[0], task.graph_node_ids[1]
    source = graph.nodes.get(source_id)
    target = graph.nodes.get(target_id)
    if source is None or target is None or source.source_span is None or target.source_span is None:
        return None
    support_node_ids = [
        node_id
        for node_id in [str(item) for item in task.context.get("support_node_ids", []) or []]
        if node_id in graph.nodes and node_id not in {source_id, target_id}
    ]
    relation_kind = (
        EvidenceRelationKind.DATAFLOW
        if is_state_handoff or is_dynamic_config_handoff
        else EvidenceRelationKind.FRAMEWORK_BINDING
    )
    relation_payload = {
        "kind": relation_kind.value,
        "source_id": source_id,
        "target_id": target_id,
        "support_node_ids": support_node_ids,
        "description": _generated_handoff_description(
            diagnostics,
            is_state_handoff=is_state_handoff,
            is_dynamic_config_handoff=is_dynamic_config_handoff,
        ),
        "properties": {
            "heuristic": "generated_handoff",
            "object_state_handoff": is_state_handoff,
            "dynamic_dispatch_handoff": is_dynamic_handoff,
            "dynamic_config_handoff": is_dynamic_config_handoff,
        },
    }
    policy = operator_policy_for_task(task)
    proof = build_evidence_proof(
        task,
        relation_payload,
        policy,
        quality_tier=EvidenceQualityTier.STRONG,
    )
    return SemanticEvidenceFact(
        id=f"evidence:generated-handoff:{index}:{task.id}",
        task_id=task.id,
        relation=EvidenceRelation.model_validate(relation_payload),
        language=task.language,
        frontend="static_generated_handoff",
        confidence=0.86 if is_state_handoff else 0.84,
        quality_tier=EvidenceQualityTier.STRONG,
        evidence_text=_generated_handoff_evidence_text(
            diagnostics,
            is_state_handoff=is_state_handoff,
            is_dynamic_config_handoff=is_dynamic_config_handoff,
        ),
        source_spans=_unique_source_spans(
            [source.source_span, target.source_span]
            + [graph.nodes[node_id].source_span for node_id in support_node_ids]
        ),
        limitations=[],
        proof=proof,
        provenance=[
            Provenance(
                frontend="static_generated_handoff",
                language=task.language,
                raw_ids=[task.id],
                details={
                    "task_kind": task.kind.value,
                    "gap_operator": policy.name,
                    "support_node_count": len(support_node_ids),
                    "prompt_template_version": "static-generated-handoff-v1",
                },
            )
        ],
    )


def _generated_handoff_description(
    diagnostics: dict[str, Any],
    *,
    is_state_handoff: bool,
    is_dynamic_config_handoff: bool = False,
) -> str:
    if is_state_handoff:
        return (
            "Receiver state write is consumed when the same receiver object is "
            "passed to a later call."
        )
    if is_dynamic_config_handoff:
        return (
            "Externally controlled configuration reaches a dynamic loader and "
            "code execution endpoint."
        )
    source_call = str(diagnostics.get("source_call_name") or "wrapper call")
    target_call = str(diagnostics.get("target_call_name") or "target method")
    return f"Wrapper/dynamic dispatch maps {source_call} to {target_call}."


def _generated_handoff_evidence_text(
    diagnostics: dict[str, Any],
    *,
    is_state_handoff: bool,
    is_dynamic_config_handoff: bool = False,
) -> str:
    if is_state_handoff:
        receiver = str(diagnostics.get("state_receiver") or "receiver")
        method = str(diagnostics.get("state_write_method") or "state write")
        consumer = str(diagnostics.get("state_consumer_call") or "later call")
        return (
            f"The value is written through {method} on receiver {receiver}, "
            f"and the same receiver is passed to {consumer}; this models the "
            "missing object-state handoff."
        )
    if is_dynamic_config_handoff:
        return (
            "The selected input/configuration endpoint is carried through "
            "validation and dynamic loading support nodes to the execution "
            "configuration endpoint; this models the missing config handoff."
        )
    source_call = str(diagnostics.get("source_call_name") or "wrapper call")
    target_call = str(diagnostics.get("target_call_name") or "target method")
    return (
        f"The wrapper call {source_call} name-prefix matches target {target_call} "
        "and carries the selected argument to the target parameter; this models "
        "the missing dispatch handoff."
    )


def _unique_source_spans(spans: list[SourceSpan | None]) -> list[SourceSpan]:
    result: list[SourceSpan] = []
    seen: set[tuple[str, int, int | None, int, int | None]] = set()
    for span in spans:
        if span is None:
            continue
        key = (
            span.file_path,
            span.start_line,
            span.start_column,
            span.end_line,
            span.end_column,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(span)
    return result


def _evidence_confidence(payload: dict[str, Any], task: ResolutionTask) -> tuple[float, bool]:
    if payload.get("confidence") is not None:
        return float(payload.get("confidence")), False
    if str(task.context.get("gap_pattern", "")).startswith("frontier_pair_"):
        return 0.3, True
    return 0.0, False
