from __future__ import annotations

from core.phase1_pfg_extraction.pfg import (
    EvidenceAdmissionTier,
    EvidenceProofGranularity,
    EvidenceQualityTier,
    ProgramFactGraph,
    SemanticEvidenceFact,
)


def evidence_admission_rejection_reason(
    graph: ProgramFactGraph,
    fact: SemanticEvidenceFact,
    *,
    min_confidence: float = 0.3,
) -> str | None:

    if not fact.provenance:
        return "missing_provenance"
    if not fact.source_spans:
        return "missing_source_span"
    if fact.confidence < min_confidence:
        return "low_confidence"
    if fact.quality_tier not in {EvidenceQualityTier.STRONG, EvidenceQualityTier.MEDIUM}:
        return "weak_evidence_quality"
    source_id = fact.relation.source_id
    target_id = fact.relation.target_id
    if source_id not in graph.nodes:
        return "unknown_source"
    if target_id is None:
        return "missing_target"
    if target_id not in graph.nodes:
        return "unknown_target"
    if conflicts_with_static_fact(graph, fact):
        return "conflicts_with_static_fact"
    return None


def overlay_admission_rejection_reason(
    graph: ProgramFactGraph,
    fact: SemanticEvidenceFact,
    *,
    min_confidence: float = 0.3,
) -> str | None:

    reason = evidence_admission_rejection_reason(
        graph,
        fact,
        min_confidence=min_confidence,
    )
    if reason is not None:
        return reason
    proof = fact.proof
    if proof is None:
        return "missing_proof"
    if (
        proof.granularity == EvidenceProofGranularity.WEAK_SUMMARY
        or proof.admission_tier == EvidenceAdmissionTier.WEAK
    ):
        return "weak_summary_overlay_blocked"
    if (
        proof.granularity == EvidenceProofGranularity.GENERIC_SUMMARY
        or proof.operator_family in {"corridor_bridge", "generic_corridor_bridge"}
    ):
        return "generic_summary_overlay_blocked"
    return None


def conflicts_with_static_fact(
    graph: ProgramFactGraph,
    fact: SemanticEvidenceFact,
) -> bool:
    for edge in graph.edges:
        if edge.source_id != fact.relation.source_id:
            continue
        if edge.target_id != fact.relation.target_id:
            continue
        if edge.properties.get("blocks_semantic_evidence") is True:
            return True
        contradicts = edge.properties.get("contradicts_evidence")
        if contradicts is True:
            return True
        if isinstance(contradicts, list) and fact.id in contradicts:
            return True
    return False
