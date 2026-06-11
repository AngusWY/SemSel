from __future__ import annotations

from core.phase1_pfg_extraction.pfg import ProgramEdge, ProgramEdgeKind, ProgramFactGraph, SemanticEvidenceFact


def build_evidence_overlay_graph(
    graph: ProgramFactGraph,
    evidence: list[SemanticEvidenceFact],
    *,
    iteration_round: int,
) -> ProgramFactGraph:

    overlay = graph.model_copy(deep=True)
    existing_edge_ids = {edge.id for edge in overlay.edges}
    for fact in evidence:
        target_id = fact.relation.target_id
        if target_id is None:
            continue
        if fact.relation.source_id not in overlay.nodes or target_id not in overlay.nodes:
            continue
        edge_id = _overlay_edge_id(fact.id)
        if edge_id in existing_edge_ids:
            continue
        overlay.add_edge(
            ProgramEdge(
                id=edge_id,
                source_id=fact.relation.source_id,
                target_id=target_id,
                kind=ProgramEdgeKind.DATAFLOW,
                language=graph.language,
                frontend=graph.frontend,
                source_span=fact.source_spans[0] if fact.source_spans else None,
                confidence=fact.confidence,
                provenance=fact.provenance,
                properties={
                    "temporary_overlay": True,
                    "semantic_evidence_id": fact.id,
                    "iteration_round": iteration_round,
                    "relation_kind": fact.relation.kind.value,
                },
            )
        )
        existing_edge_ids.add(edge_id)
    return overlay


def _overlay_edge_id(evidence_id: str) -> str:
    safe_id = evidence_id.replace(":", "_").replace("/", "_")
    return f"iterative_overlay:{safe_id}"
