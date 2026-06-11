from __future__ import annotations

from typing import Any

from core.phase3_repair.policy import OperatorPolicy
from core.phase1_pfg_extraction.pfg import (
    EvidenceAdmissionTier,
    EvidenceEndpointPolicy,
    EvidenceProof,
    EvidenceProofGranularity,
    EvidenceQualityTier,
    ResolutionTask,
)


def build_evidence_proof(
    task: ResolutionTask,
    relation_payload: dict[str, Any],
    policy: OperatorPolicy,
    *,
    quality_tier: EvidenceQualityTier,
) -> EvidenceProof:
    source_id = str(relation_payload.get("source_id") or "")
    target_id = relation_payload.get("target_id")
    target_id_str = str(target_id) if target_id is not None else None
    exact_endpoints = uses_exact_task_endpoints(
        task,
        source_id=source_id,
        target_id=target_id_str,
    )
    support_node_ids = [
        node_id
        for node_id in [source_id, target_id_str]
        if node_id
    ]
    for node_id in relation_payload.get("support_node_ids") or []:
        node_id_str = str(node_id)
        if node_id_str and node_id_str not in support_node_ids:
            support_node_ids.append(node_id_str)
    support_semantic_fact_ids = [
        str(item)
        for item in task.context.get("semantic_fact_ids", [])
        if str(item)
    ]
    obligation_proof = _obligation_evidence_proof(
        task,
        policy,
        source_id=source_id,
        target_id=target_id_str,
        support_node_ids=support_node_ids,
        support_semantic_fact_ids=support_semantic_fact_ids,
    )
    if obligation_proof is not None:
        return obligation_proof
    if policy.name in {"corridor_bridge", "generic_corridor_bridge"}:
        return EvidenceProof(
            granularity=EvidenceProofGranularity.GENERIC_SUMMARY,
            admission_tier=EvidenceAdmissionTier.CANDIDATE,
            operator_family=policy.name,
            endpoint_policy=EvidenceEndpointPolicy.SUMMARY_ENDPOINTS,
            support_node_ids=support_node_ids,
            support_semantic_fact_ids=support_semantic_fact_ids,
            residual_gaps=[f"{source_id}->{target_id_str or '?'}"],
            diagnostics={"reason": "generic_corridor_bridge_candidate_only"},
        )
    if quality_tier == EvidenceQualityTier.WEAK:
        return EvidenceProof(
            granularity=EvidenceProofGranularity.WEAK_SUMMARY,
            admission_tier=EvidenceAdmissionTier.WEAK,
            operator_family=policy.name,
            endpoint_policy=EvidenceEndpointPolicy.SUMMARY_ENDPOINTS,
            support_node_ids=support_node_ids,
            support_semantic_fact_ids=support_semantic_fact_ids,
            residual_gaps=[f"{source_id}->{target_id_str or '?'}"],
            diagnostics={"reason": "weak_evidence_quality"},
        )
    if policy.strict_allowed and exact_endpoints and (
        policy.exact_endpoint_required
        or str(task.context.get("gap_pattern", "")).startswith("frontier_pair_")
    ):
        return EvidenceProof(
            granularity=EvidenceProofGranularity.EXACT_STEP,
            admission_tier=EvidenceAdmissionTier.STRICT,
            operator_family=policy.name,
            endpoint_policy=EvidenceEndpointPolicy.EXACT_ENDPOINTS,
            support_node_ids=support_node_ids,
            support_semantic_fact_ids=support_semantic_fact_ids,
            residual_gaps=[],
            diagnostics={"reason": "exact_typed_operator_contract"},
        )
    return EvidenceProof(
        granularity=EvidenceProofGranularity.BOUNDED_TYPED_BRIDGE,
        admission_tier=EvidenceAdmissionTier.CANDIDATE,
        operator_family=policy.name,
        endpoint_policy=(
            EvidenceEndpointPolicy.EXACT_ENDPOINTS
            if exact_endpoints
            else EvidenceEndpointPolicy.BOUNDED_ENDPOINTS
        ),
        support_node_ids=support_node_ids,
        support_semantic_fact_ids=support_semantic_fact_ids,
        residual_gaps=[] if exact_endpoints else [f"{source_id}->{target_id_str or '?'}"],
        diagnostics={"reason": "bounded_typed_candidate"},
    )


def uses_exact_task_endpoints(
    task: ResolutionTask,
    *,
    source_id: str,
    target_id: str | None,
) -> bool:
    if len(task.graph_node_ids) < 2:
        return False
    return source_id == task.graph_node_ids[0] and target_id == task.graph_node_ids[1]


def _obligation_evidence_proof(
    task: ResolutionTask,
    policy: OperatorPolicy,
    *,
    source_id: str,
    target_id: str | None,
    support_node_ids: list[str],
    support_semantic_fact_ids: list[str],
) -> EvidenceProof | None:
    granularity = _proof_granularity_from_context(task)
    admission_tier = _admission_tier_from_context(task)
    if granularity is None and admission_tier is None:
        return None
    granularity = granularity or EvidenceProofGranularity.BOUNDED_TYPED_BRIDGE
    admission_tier = admission_tier or EvidenceAdmissionTier.CANDIDATE
    residual_gap_policy = str(task.context.get("residual_gap_policy") or "")
    residual_gaps = [] if residual_gap_policy == "must_be_empty" else [f"{source_id}->{target_id or '?'}"]
    endpoint_policy = (
        EvidenceEndpointPolicy.EXACT_ENDPOINTS
        if str(task.context.get("obligation_endpoint_policy") or task.context.get("endpoint_policy") or "")
        == "exact_frontier_pair"
        and uses_exact_task_endpoints(task, source_id=source_id, target_id=target_id)
        else EvidenceEndpointPolicy.SUMMARY_ENDPOINTS
    )
    if (
        admission_tier == EvidenceAdmissionTier.STRICT
        and endpoint_policy == EvidenceEndpointPolicy.SUMMARY_ENDPOINTS
    ):
        return EvidenceProof(
            granularity=EvidenceProofGranularity.BOUNDED_TYPED_BRIDGE,
            admission_tier=EvidenceAdmissionTier.CANDIDATE,
            operator_family=str(task.context.get("obligation_operator") or policy.name),
            endpoint_policy=endpoint_policy,
            support_node_ids=support_node_ids,
            support_semantic_fact_ids=support_semantic_fact_ids,
            residual_gaps=[f"{source_id}->{target_id or '?'}"],
            diagnostics={
                "reason": "strict_obligation_summary_endpoints",
                "residual_gap_policy": residual_gap_policy,
            },
        )
    if (
        admission_tier == EvidenceAdmissionTier.STRICT
        and _has_corridor_gap_contract(task)
        and not _strict_gap_contract_has_support(
            task,
            support_semantic_fact_ids=support_semantic_fact_ids,
        )
    ):
        return EvidenceProof(
            granularity=EvidenceProofGranularity.BOUNDED_TYPED_BRIDGE,
            admission_tier=EvidenceAdmissionTier.CANDIDATE,
            operator_family=str(task.context.get("obligation_operator") or policy.name),
            endpoint_policy=endpoint_policy,
            support_node_ids=support_node_ids,
            support_semantic_fact_ids=support_semantic_fact_ids,
            residual_gaps=[f"{source_id}->{target_id or '?'}"],
            diagnostics={"reason": "strict_gap_contract_missing_support"},
        )
    return EvidenceProof(
        granularity=granularity,
        admission_tier=admission_tier,
        operator_family=str(task.context.get("obligation_operator") or policy.name),
        endpoint_policy=endpoint_policy,
        support_node_ids=support_node_ids,
        support_semantic_fact_ids=support_semantic_fact_ids,
        residual_gaps=residual_gaps,
        diagnostics={
            "reason": "phase2_obligation_contract",
            "residual_gap_policy": residual_gap_policy,
        },
    )


def _has_corridor_gap_contract(task: ResolutionTask) -> bool:
    return isinstance(task.context.get("corridor_gap"), dict)


def _strict_gap_contract_has_support(
    task: ResolutionTask,
    *,
    support_semantic_fact_ids: list[str],
) -> bool:
    gap = task.context.get("corridor_gap")
    if not isinstance(gap, dict):
        return True
    gap_semantic_ids = [
        str(item)
        for item in gap.get("semantic_fact_ids", [])
        if str(item)
    ]
    return bool(support_semantic_fact_ids or gap_semantic_ids)


def _proof_granularity_from_context(task: ResolutionTask) -> EvidenceProofGranularity | None:
    value = str(task.context.get("expected_proof_granularity") or "")
    if not value:
        return None
    try:
        return EvidenceProofGranularity(value)
    except ValueError:
        return None


def _admission_tier_from_context(task: ResolutionTask) -> EvidenceAdmissionTier | None:
    value = str(task.context.get("expected_admission_tier") or "")
    if not value:
        return None
    try:
        return EvidenceAdmissionTier(value)
    except ValueError:
        return None
