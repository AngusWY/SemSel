

from __future__ import annotations

from collections import deque

from core.phase1_pfg_extraction.pfg import ProgramEdgeKind, ProgramFactGraph, SemanticFactKind
from core.phase2_selection.types import (
    FrontierBuildResult,
    FrontierContext,
    FrontierRegion,
    FrontierRegionRole,
)


TRUSTED_STATIC_FLOW_EDGE_KINDS = frozenset({ProgramEdgeKind.DATAFLOW})
HANDOFF_FACT_KINDS = frozenset(
    {
        SemanticFactKind.ASSIGNMENT,
        SemanticFactKind.CALL,
        SemanticFactKind.PARAMETER,
        SemanticFactKind.FIELD_ACCESS,
        SemanticFactKind.ITERATION,
        SemanticFactKind.CARRIER,
        SemanticFactKind.TEMPLATE,
        SemanticFactKind.DESERIALIZATION,
    }
)


class FrontierBuilder:
    def __init__(
        self,
        *,
        trusted_edge_kinds: frozenset[ProgramEdgeKind] = TRUSTED_STATIC_FLOW_EDGE_KINDS,
    ) -> None:
        self.trusted_edge_kinds = trusted_edge_kinds

    def build(self, graph: ProgramFactGraph) -> FrontierBuildResult:
        source_region = _directed_reachable(
            graph,
            graph.source_ids,
            edge_kinds=self.trusted_edge_kinds,
            reverse=False,
        )
        sink_region = _directed_reachable(
            graph,
            graph.sink_ids,
            edge_kinds=self.trusted_edge_kinds,
            reverse=True,
        )
        overlap_region = source_region & sink_region
        source_frontier = _boundary_nodes(
            graph,
            source_region,
            edge_kinds=self.trusted_edge_kinds,
            outgoing=True,
        )
        sink_frontier = _boundary_nodes(
            graph,
            sink_region,
            edge_kinds=self.trusted_edge_kinds,
            outgoing=False,
        )
        disconnected_components = _disconnected_components(
            graph,
            covered=source_region | sink_region,
            edge_kinds=self.trusted_edge_kinds,
        )
        regions = (
            FrontierRegion(
                region_id="region:source",
                role=FrontierRegionRole.SOURCE,
                node_ids=tuple(sorted(source_region)),
                anchor_ids=tuple(node_id for node_id in graph.source_ids if node_id in graph.nodes),
                boundary_node_ids=tuple(sorted(source_frontier)),
                edge_kinds=tuple(sorted(kind.value for kind in self.trusted_edge_kinds)),
                diagnostics={"node_count": len(source_region)},
            ),
            FrontierRegion(
                region_id="region:sink",
                role=FrontierRegionRole.SINK,
                node_ids=tuple(sorted(sink_region)),
                anchor_ids=tuple(node_id for node_id in graph.sink_ids if node_id in graph.nodes),
                boundary_node_ids=tuple(sorted(sink_frontier)),
                edge_kinds=tuple(sorted(kind.value for kind in self.trusted_edge_kinds)),
                diagnostics={"node_count": len(sink_region)},
            ),
            FrontierRegion(
                region_id="region:overlap",
                role=FrontierRegionRole.OVERLAP,
                node_ids=tuple(sorted(overlap_region)),
                boundary_node_ids=tuple(sorted(overlap_region & (source_frontier | sink_frontier))),
                edge_kinds=tuple(sorted(kind.value for kind in self.trusted_edge_kinds)),
                diagnostics={"node_count": len(overlap_region)},
            ),
            *(
                FrontierRegion(
                    region_id=f"region:disconnected:{index}",
                    role=FrontierRegionRole.DISCONNECTED,
                    node_ids=component,
                    boundary_node_ids=component,
                    edge_kinds=tuple(sorted(kind.value for kind in self.trusted_edge_kinds)),
                    diagnostics={"node_count": len(component)},
                )
                for index, component in enumerate(disconnected_components)
            ),
        )
        context = FrontierContext(
            source_region=tuple(sorted(source_region)),
            sink_region=tuple(sorted(sink_region)),
            overlap_region=tuple(sorted(overlap_region)),
            source_frontier_node_ids=tuple(sorted(source_frontier)),
            sink_frontier_node_ids=tuple(sorted(sink_frontier)),
            disconnected_components=disconnected_components,
            source_anchor_ids=tuple(node_id for node_id in graph.source_ids if node_id in graph.nodes),
            sink_anchor_ids=tuple(node_id for node_id in graph.sink_ids if node_id in graph.nodes),
        )
        return FrontierBuildResult(
            regions=regions,
            context=context,
            stats={
                "source_region_nodes": len(source_region),
                "sink_region_nodes": len(sink_region),
                "overlap_region_nodes": len(overlap_region),
                "source_frontier_nodes": len(source_frontier),
                "sink_frontier_nodes": len(sink_frontier),
                "disconnected_components": len(disconnected_components),
                "disconnected_nodes": sum(len(component) for component in disconnected_components),
                "has_static_source_to_sink_overlap": bool(overlap_region),
            },
        )


def _directed_reachable(
    graph: ProgramFactGraph,
    anchors: list[str],
    *,
    edge_kinds: frozenset[ProgramEdgeKind],
    reverse: bool,
) -> set[str]:
    result: set[str] = set()
    queue: deque[str] = deque(anchor for anchor in anchors if anchor in graph.nodes)
    while queue:
        node_id = queue.popleft()
        if node_id in result:
            continue
        result.add(node_id)
        edges = (
            graph.incoming_edges(node_id, kinds=set(edge_kinds))
            if reverse
            else graph.outgoing_edges(node_id, kinds=set(edge_kinds))
        )
        for edge in edges:
            next_id = edge.source_id if reverse else edge.target_id
            if next_id not in result:
                queue.append(next_id)
    return result


def _boundary_nodes(
    graph: ProgramFactGraph,
    region: set[str],
    *,
    edge_kinds: frozenset[ProgramEdgeKind],
    outgoing: bool,
) -> set[str]:
    result: set[str] = set()
    for node_id in region:
        edges = (
            graph.outgoing_edges(node_id, kinds=set(edge_kinds))
            if outgoing
            else graph.incoming_edges(node_id, kinds=set(edge_kinds))
        )
        crosses_boundary = any(
            (edge.target_id if outgoing else edge.source_id) not in region
            for edge in edges
        )
        if not edges or crosses_boundary or _has_handoff_fact(graph, node_id):
            result.add(node_id)
    return result


def _has_handoff_fact(graph: ProgramFactGraph, node_id: str) -> bool:
    return any(fact.kind in HANDOFF_FACT_KINDS for fact in graph.semantic_facts_for_node(node_id))


def _disconnected_components(
    graph: ProgramFactGraph,
    *,
    covered: set[str],
    edge_kinds: frozenset[ProgramEdgeKind],
) -> tuple[tuple[str, ...], ...]:
    remaining = set(graph.nodes) - covered
    components: list[tuple[str, ...]] = []
    while remaining:
        start = min(remaining)
        component: set[str] = set()
        queue: deque[str] = deque([start])
        while queue:
            node_id = queue.popleft()
            if node_id in component:
                continue
            component.add(node_id)
            remaining.discard(node_id)
            for edge in [
                *graph.outgoing_edges(node_id, kinds=set(edge_kinds)),
                *graph.incoming_edges(node_id, kinds=set(edge_kinds)),
            ]:
                neighbor = edge.target_id if edge.source_id == node_id else edge.source_id
                if neighbor in remaining:
                    queue.append(neighbor)
        components.append(tuple(sorted(component)))
    components.sort(key=lambda item: (-len(item), item))
    return tuple(components)
