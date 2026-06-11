from __future__ import annotations

from core.phase1_pfg_extraction.pfg import ProgramFactGraph, SemanticFactKind


SEED_KIND_BUCKETS: dict[SemanticFactKind, str] = {
    SemanticFactKind.CALL: "call_or_dispatch",
    SemanticFactKind.PARAMETER: "argument_parameter",
    SemanticFactKind.ASSIGNMENT: "assignment_return",
    SemanticFactKind.FIELD_ACCESS: "field_or_config",
    SemanticFactKind.CARRIER: "carrier_resource",
    SemanticFactKind.TEMPLATE: "template_or_deserialization",
    SemanticFactKind.DESERIALIZATION: "template_or_deserialization",
    SemanticFactKind.ITERATION: "iteration_state",
    SemanticFactKind.IDENTIFIER: "identifier_state",
}


def summarize_breakpoint_seeds(graph: ProgramFactGraph) -> dict[str, int]:

    seed_count = 0
    seed_node_ids: set[str] = set()
    stats: dict[str, int] = {
        "pfg_nodes": len(graph.nodes),
        "pfg_edges": len(graph.edges),
        "semantic_facts": len(graph.semantic_facts),
    }
    for fact in graph.semantic_facts.values():
        bucket = SEED_KIND_BUCKETS.get(fact.kind)
        if bucket is None:
            continue
        seed_count += 1
        seed_node_ids.update(node_id for node_id in fact.node_ids if node_id in graph.nodes)
        key = f"raw_breakpoint_seed_{bucket}"
        stats[key] = stats.get(key, 0) + 1
    stats["raw_breakpoint_seed_count"] = seed_count
    stats["raw_breakpoint_seed_node_count"] = len(seed_node_ids)
    return stats
