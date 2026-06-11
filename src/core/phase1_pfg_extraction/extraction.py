from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass

from core.phase1_pfg_extraction.retention import RawRetentionConfig, RawRetentionPlanner, raw_node_rank
from core.phase1_pfg_extraction.pfg import ProgramEdge, ProgramEdgeKind, ProgramFactGraph, ProgramNode
from core.phase1_pfg_extraction.pfg.raw_graph import Edge, EdgeType, RawProgramGraph


@dataclass(frozen=True)
class EvidenceExtractionConfig:
    max_nodes: int = 20_000
    max_edges: int = 80_000
    graph_radius: int = 4
    max_distance_nodes: int = 50_000
    same_file_line_window: int = 600
    max_same_file_nodes: int = 2_000
    max_static_corridor_path_length: int = 64
    max_static_corridor_paths: int = 20
    max_static_corridor_frontier: int = 10_000
    max_handoff_neighbor_nodes: int = 1_000
    max_handoff_expansion_rounds: int = 4
    max_scope_body_nodes: int = 3_000
    large_graph_threshold_nodes: int = 120_000
    large_graph_threshold_edges: int = 120_000
    large_graph_max_nodes: int = 10_000
    large_graph_max_edges: int = 30_000
    large_graph_max_distance_nodes: int = 20_000


@dataclass(frozen=True)
class EvidenceExtractionResult:
    graph: ProgramFactGraph
    stats: dict[str, int]


@dataclass(frozen=True)
class RawProgramGraphExtractionResult:
    graph: RawProgramGraph
    stats: dict[str, int]


class RawProgramGraphExtractionBuilder:
    def __init__(self, config: EvidenceExtractionConfig | None = None) -> None:
        self.config = config or EvidenceExtractionConfig()

    def extract(self, graph: RawProgramGraph) -> RawProgramGraphExtractionResult:
        base_stats = {
            "raw_extraction_applied": 0,
            "raw_input_nodes": len(graph.nodes),
            "raw_input_edges": len(graph.edges),
            "raw_output_nodes": len(graph.nodes),
            "raw_output_edges": len(graph.edges),
            "raw_max_nodes": self.config.max_nodes,
            "raw_max_edges": self.config.max_edges,
            "raw_max_distance_nodes": self.config.max_distance_nodes,
            "raw_handoff_neighbor_nodes": 0,
            "raw_scope_body_nodes": 0,
            "raw_handoff_expansion_rounds": 0,
        }
        if len(graph.nodes) <= self.config.max_nodes and len(graph.edges) <= self.config.max_edges:
            return RawProgramGraphExtractionResult(graph=graph, stats=base_stats)

        anchors = list(dict.fromkeys([*graph.sources, *graph.sinks]))
        corridor_nodes, corridor_edge_keys, corridor_path_count = self._static_corridor(graph)
        graph_distances = self._bounded_distances(graph, anchors)
        selected = set(graph_distances)
        selected.update(anchor for anchor in anchors if anchor in graph.nodes)
        selected.update(corridor_nodes)
        selected.update(self._same_file_nodes(graph, anchors))
        retention_plan = RawRetentionPlanner(
            RawRetentionConfig(
                max_handoff_neighbor_nodes=self.config.max_handoff_neighbor_nodes,
                max_handoff_expansion_rounds=self.config.max_handoff_expansion_rounds,
                max_scope_body_nodes=self.config.max_scope_body_nodes,
            )
        ).build_plan(
            graph,
            selected_node_ids=selected,
            graph_distances=graph_distances,
            anchors=anchors,
        )
        selected.update(retention_plan.protected_node_ids)

        if len(selected) > self.config.max_nodes:
            ranked = sorted(
                selected,
                key=lambda node_id: self._node_rank(graph, node_id, graph_distances, anchors),
            )
            must_keep = list(
                dict.fromkeys(
                    [
                        *[node_id for node_id in anchors if node_id in graph.nodes],
                        *[node_id for node_id in sorted(corridor_nodes) if node_id in graph.nodes],
                        *[
                            node_id
                            for node_id in sorted(retention_plan.protected_node_ids)
                            if node_id in graph.nodes
                        ],
                    ]
                )
            )
            ranked_without_must = [node_id for node_id in ranked if node_id not in must_keep]
            selected = set(
                dict.fromkeys([*must_keep, *ranked_without_must[: max(0, self.config.max_nodes - len(must_keep))]])
            )

        edges = [
            edge for edge in graph.edges
            if edge.source_id in selected and edge.target_id in selected
        ]
        if len(edges) > self.config.max_edges:
            must_keep_edges = [
                edge for edge in edges
                if _raw_edge_key(edge) in corridor_edge_keys
            ]
            must_keep_edge_keys = {_raw_edge_key(edge) for edge in must_keep_edges}
            ranked_edges = [
                edge for edge in sorted(edges, key=lambda edge: self._edge_rank(edge, graph_distances))
                if _raw_edge_key(edge) not in must_keep_edge_keys
            ]
            edges = [
                *must_keep_edges,
                *ranked_edges[: max(0, self.config.max_edges - len(must_keep_edges))],
            ]

        extracted = RawProgramGraph(
            nodes={node_id: graph.nodes[node_id] for node_id in sorted(selected) if node_id in graph.nodes},
            edges=edges,
            sources=[node_id for node_id in graph.sources if node_id in selected],
            sinks=[node_id for node_id in graph.sinks if node_id in selected],
            breakpoints=[node_id for node_id in graph.breakpoints if node_id in selected],
            source_groups=_filter_groups(graph.source_groups, selected),
            sink_groups=_filter_groups(graph.sink_groups, selected),
            metadata=dict(graph.metadata),
        )
        stats = {
            **base_stats,
            "raw_extraction_applied": 1,
            "raw_output_nodes": len(extracted.nodes),
            "raw_output_edges": len(extracted.edges),
            "raw_anchors": len(anchors),
            "raw_graph_radius": self.config.graph_radius,
            "raw_same_file_line_window": self.config.same_file_line_window,
            "raw_static_corridor_paths": corridor_path_count,
            "raw_static_corridor_nodes": len(corridor_nodes),
            "raw_distance_nodes": len(graph_distances),
            **retention_plan.stats,
        }
        return RawProgramGraphExtractionResult(graph=extracted, stats=stats)

    def _static_corridor(
        self,
        graph: RawProgramGraph,
    ) -> tuple[set[str], set[tuple[str, str, EdgeType]], int]:
        paths = _bounded_raw_static_corridor_paths(
            starts=[node_id for node_id in graph.sources if node_id in graph.nodes],
            sinks=set(node_id for node_id in graph.sinks if node_id in graph.nodes),
            edges=graph.edges,
            max_depth=self.config.max_static_corridor_path_length,
            max_paths=self.config.max_static_corridor_paths,
            max_frontier=self.config.max_static_corridor_frontier,
        )
        nodes: set[str] = set()
        edge_keys: set[tuple[str, str, EdgeType]] = set()
        for path_nodes, path_edge_keys in paths:
            nodes.update(path_nodes)
            edge_keys.update(path_edge_keys)
        return nodes, edge_keys, len(paths)

    def _bounded_distances(
        self,
        graph: RawProgramGraph,
        anchors: list[str],
    ) -> dict[str, int]:
        neighbors_by_node: dict[str, set[str]] = {}
        for edge in graph.edges:
            if edge.source_id in graph.nodes and edge.target_id in graph.nodes:
                neighbors_by_node.setdefault(edge.source_id, set()).add(edge.target_id)
                neighbors_by_node.setdefault(edge.target_id, set()).add(edge.source_id)

        distances: dict[str, int] = {}
        frontier = {anchor for anchor in anchors if anchor in graph.nodes}
        distance = 0
        while frontier and distance <= self.config.graph_radius:
            for node_id in sorted(frontier):
                if node_id not in distances:
                    distances[node_id] = distance
                    if len(distances) >= self.config.max_distance_nodes:
                        return distances
            if distance >= self.config.graph_radius:
                break

            current = set(frontier)
            next_frontier: set[str] = set()
            for node_id in current:
                for neighbor in neighbors_by_node.get(node_id, ()):
                    if neighbor not in distances:
                        next_frontier.add(neighbor)
                    if len(distances) + len(next_frontier) >= self.config.max_distance_nodes:
                        break
                if len(distances) + len(next_frontier) >= self.config.max_distance_nodes:
                    break
            frontier = next_frontier.difference(distances)
            distance += 1
        return distances

    def _same_file_nodes(
        self,
        graph: RawProgramGraph,
        anchors: list[str],
    ) -> set[str]:
        anchor_lines_by_file: dict[str, list[int]] = {}
        for anchor in anchors:
            node = graph.nodes.get(anchor)
            if node is None or node.location is None:
                continue
            anchor_lines_by_file.setdefault(node.location.file_path, []).append(node.location.start_line)
        if not anchor_lines_by_file:
            return set()

        nodes_by_file: dict[str, list[tuple[int, str]]] = {}
        for node_id, node in graph.nodes.items():
            if node.location is None or node.location.file_path not in anchor_lines_by_file:
                continue
            nodes_by_file.setdefault(node.location.file_path, []).append((node.location.start_line, node_id))

        selected: set[str] = set()
        for file_path, candidates in nodes_by_file.items():
            candidates.sort(key=lambda item: (item[0], item[1]))
            lines = [line for line, _ in candidates]
            best_distances: dict[str, int] = {}
            for anchor_line in anchor_lines_by_file[file_path]:
                lower = bisect_left(lines, anchor_line - self.config.same_file_line_window)
                upper = bisect_right(lines, anchor_line + self.config.same_file_line_window)
                for line, node_id in candidates[lower:upper]:
                    distance = abs(line - anchor_line)
                    previous = best_distances.get(node_id)
                    if previous is None or distance < previous:
                        best_distances[node_id] = distance
            ranked = sorted((distance, node_id) for node_id, distance in best_distances.items())
            selected.update(node_id for _, node_id in ranked[: self.config.max_same_file_nodes])
        return selected

    def _node_rank(
        self,
        graph: RawProgramGraph,
        node_id: str,
        graph_distances: dict[str, int],
        anchors: list[str],
    ) -> tuple[int, int, int, str]:
        return raw_node_rank(graph, node_id, graph_distances, anchors)

    def _edge_rank(
        self,
        edge: Edge,
        graph_distances: dict[str, int],
    ) -> tuple[int, int, float, str]:
        kind_rank = _RAW_EDGE_PRIORITY.get(edge.type, 50)
        distance = min(
            graph_distances.get(edge.source_id, 999_999),
            graph_distances.get(edge.target_id, 999_999),
        )
        return (kind_rank, distance, -edge.weight, f"{edge.source_id}->{edge.target_id}:{edge.type.value}")


class EvidenceExtractionBuilder:
    def __init__(self, config: EvidenceExtractionConfig | None = None) -> None:
        self.config = config or EvidenceExtractionConfig()

    def extract(self, graph: ProgramFactGraph) -> EvidenceExtractionResult:
        base_stats = {
            "extraction_applied": 0,
            "input_nodes": len(graph.nodes),
            "input_edges": len(graph.edges),
            "output_nodes": len(graph.nodes),
            "output_edges": len(graph.edges),
            "max_nodes": self.config.max_nodes,
            "max_edges": self.config.max_edges,
        }
        if len(graph.nodes) <= self.config.max_nodes and len(graph.edges) <= self.config.max_edges:
            return EvidenceExtractionResult(graph=graph, stats=base_stats)

        anchors = list(dict.fromkeys([*graph.source_ids, *graph.sink_ids]))
        corridor_nodes, corridor_edge_ids, corridor_path_count = self._static_corridor(graph)
        graph_distances = self._bounded_distances(graph, anchors)
        selected = set(graph_distances)
        selected.update(anchor for anchor in anchors if anchor in graph.nodes)
        selected.update(corridor_nodes)
        selected.update(self._same_file_nodes(graph, anchors))

        if len(selected) > self.config.max_nodes:
            ranked = sorted(selected, key=lambda node_id: self._node_rank(graph, node_id, graph_distances, anchors))
            must_keep = list(
                dict.fromkeys(
                    [
                        *[node_id for node_id in anchors if node_id in graph.nodes],
                        *[node_id for node_id in sorted(corridor_nodes) if node_id in graph.nodes],
                    ]
                )
            )
            selected = set(dict.fromkeys([*must_keep, *ranked[: self.config.max_nodes]]))
            if len(selected) > self.config.max_nodes:
                ranked_without_must = [node_id for node_id in ranked if node_id not in must_keep]
                selected = set(dict.fromkeys([*must_keep, *ranked_without_must[: max(0, self.config.max_nodes - len(must_keep))]]))

        edges = [
            edge for edge in graph.edges
            if edge.source_id in selected and edge.target_id in selected
        ]
        if len(edges) > self.config.max_edges:
            must_keep_edges = [edge for edge in edges if edge.id in corridor_edge_ids]
            must_keep_edge_ids = {edge.id for edge in must_keep_edges}
            ranked_edges = [
                edge for edge in sorted(edges, key=lambda edge: self._edge_rank(edge, graph_distances))
                if edge.id not in must_keep_edge_ids
            ]
            edges = [
                *must_keep_edges,
                *ranked_edges[: max(0, self.config.max_edges - len(must_keep_edges))],
            ]

        extracted = ProgramFactGraph(
            language=graph.language,
            frontend=graph.frontend,
            metadata={
                **graph.metadata,
                "full_graph_nodes": len(graph.nodes),
                "full_graph_edges": len(graph.edges),
            },
        )
        for node_id in sorted(selected):
            node = graph.nodes.get(node_id)
            if node is None:
                continue
            extracted.add_node(
                node,
                source=node_id in graph.source_ids,
                sink=node_id in graph.sink_ids,
            )
        for edge in edges:
            if edge.source_id in extracted.nodes and edge.target_id in extracted.nodes:
                extracted.add_edge(edge)
        extracted_edge_ids = {edge.id for edge in extracted.edges}
        for fact in graph.semantic_facts.values():
            if all(node_id in extracted.nodes for node_id in fact.node_ids) and all(
                edge_id in extracted_edge_ids for edge_id in fact.edge_ids
            ):
                extracted.add_semantic_fact(fact)

        stats = {
            **base_stats,
            "extraction_applied": 1,
            "output_nodes": len(extracted.nodes),
            "output_edges": len(extracted.edges),
            "anchors": len(anchors),
            "graph_radius": self.config.graph_radius,
            "same_file_line_window": self.config.same_file_line_window,
            "static_corridor_paths": corridor_path_count,
            "static_corridor_nodes": len(corridor_nodes),
            "distance_nodes": len(graph_distances),
        }
        extracted.metadata["extraction_stats"] = stats
        return EvidenceExtractionResult(graph=extracted, stats=stats)

    def _static_corridor(
        self,
        graph: ProgramFactGraph,
    ) -> tuple[set[str], set[str], int]:
        outgoing: dict[str, list[str]] = {}
        edge_ids_by_pair: dict[tuple[str, str], set[str]] = {}
        for edge in graph.edges:
            if edge.kind != ProgramEdgeKind.DATAFLOW:
                continue
            outgoing.setdefault(edge.source_id, []).append(edge.target_id)
            edge_ids_by_pair.setdefault((edge.source_id, edge.target_id), set()).add(edge.id)
        paths = _bounded_static_corridor_paths(
            starts=[node_id for node_id in graph.source_ids if node_id in graph.nodes],
            sinks=set(node_id for node_id in graph.sink_ids if node_id in graph.nodes),
            outgoing={node_id: sorted(targets) for node_id, targets in outgoing.items()},
            max_depth=self.config.max_static_corridor_path_length,
            max_paths=self.config.max_static_corridor_paths,
        )
        nodes: set[str] = set()
        edge_ids: set[str] = set()
        for path in paths:
            nodes.update(path)
            for source_id, target_id in zip(path, path[1:]):
                edge_ids.update(edge_ids_by_pair.get((source_id, target_id), set()))
        return nodes, edge_ids, len(paths)

    def _bounded_distances(
        self,
        graph: ProgramFactGraph,
        anchors: list[str],
    ) -> dict[str, int]:
        distances: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque(
            (anchor, 0) for anchor in anchors if anchor in graph.nodes
        )
        while queue:
            node_id, distance = queue.popleft()
            if node_id in distances:
                continue
            distances[node_id] = distance
            if len(distances) >= self.config.max_distance_nodes:
                break
            if distance >= self.config.graph_radius:
                continue
            neighbors = {
                edge.target_id for edge in graph.outgoing_edges(node_id)
            }
            neighbors.update(edge.source_id for edge in graph.incoming_edges(node_id))
            for neighbor in sorted(neighbors):
                if neighbor not in distances:
                    queue.append((neighbor, distance + 1))
        return distances

    def _same_file_nodes(
        self,
        graph: ProgramFactGraph,
        anchors: list[str],
    ) -> set[str]:
        anchor_lines_by_file: dict[str, list[int]] = {}
        for anchor in anchors:
            node = graph.nodes.get(anchor)
            if node is None or node.source_span is None:
                continue
            anchor_lines_by_file.setdefault(node.source_span.file_path, []).append(
                node.source_span.start_line
            )
        if not anchor_lines_by_file:
            return set()

        nodes_by_file: dict[str, list[tuple[int, str]]] = {}
        for node_id, node in graph.nodes.items():
            if node.source_span is None:
                continue
            if node.source_span.file_path not in anchor_lines_by_file:
                continue
            nodes_by_file.setdefault(node.source_span.file_path, []).append(
                (node.source_span.start_line, node_id)
            )

        selected: set[str] = set()
        for file_path, candidates in nodes_by_file.items():
            candidates.sort(key=lambda item: (item[0], item[1]))
            lines = [line for line, _ in candidates]
            best_distances: dict[str, int] = {}
            for anchor_line in anchor_lines_by_file[file_path]:
                lower = bisect_left(lines, anchor_line - self.config.same_file_line_window)
                upper = bisect_right(lines, anchor_line + self.config.same_file_line_window)
                for line, node_id in candidates[lower:upper]:
                    distance = abs(line - anchor_line)
                    previous = best_distances.get(node_id)
                    if previous is None or distance < previous:
                        best_distances[node_id] = distance
            ranked = sorted((distance, node_id) for node_id, distance in best_distances.items())
            selected.update(node_id for _, node_id in ranked[: self.config.max_same_file_nodes])
        return selected

    def _node_rank(
        self,
        graph: ProgramFactGraph,
        node_id: str,
        graph_distances: dict[str, int],
        anchors: list[str],
    ) -> tuple[int, int, int, str]:
        anchor_rank = 0 if node_id in anchors else 1
        graph_distance = graph_distances.get(node_id, 999_999)
        line_distance = _min_line_distance(
            graph.nodes[node_id],
            [graph.nodes[anchor] for anchor in anchors if anchor in graph.nodes],
        )
        degree = len(graph.incoming_edges(node_id)) + len(graph.outgoing_edges(node_id))
        return (anchor_rank, graph_distance, line_distance if line_distance is not None else 999_999, f"{999_999 - degree:06d}:{node_id}")

    def _edge_rank(
        self,
        edge: ProgramEdge,
        graph_distances: dict[str, int],
    ) -> tuple[int, int, float, str]:
        kind_rank = _EDGE_PRIORITY.get(edge.kind, 50)
        distance = min(
            graph_distances.get(edge.source_id, 999_999),
            graph_distances.get(edge.target_id, 999_999),
        )
        return (kind_rank, distance, -edge.confidence, edge.id)


def _min_line_distance(
    node: ProgramNode,
    anchors: list[ProgramNode],
) -> int | None:
    if node.source_span is None:
        return None
    distances = [
        abs(node.source_span.start_line - anchor.source_span.start_line)
        for anchor in anchors
        if anchor.source_span is not None
        and anchor.source_span.file_path == node.source_span.file_path
    ]
    if not distances:
        return None
    return min(distances)


_EDGE_PRIORITY = {
    ProgramEdgeKind.DATAFLOW: 0,
    ProgramEdgeKind.CALLS: 1,
    ProgramEdgeKind.RESOLVES_TO: 2,
    ProgramEdgeKind.MAY_ALIAS: 3,
    ProgramEdgeKind.MAY_READ: 4,
    ProgramEdgeKind.MAY_WRITE: 5,
    ProgramEdgeKind.CONTROL: 8,
    ProgramEdgeKind.CONTAINS: 9,
}

_RAW_EDGE_PRIORITY = {
    EdgeType.DATA_FLOW: 0,
    EdgeType.CALL: 1,
    EdgeType.VIRTUAL: 9,
}

def _bounded_static_corridor_paths(
    *,
    starts: list[str],
    sinks: set[str],
    outgoing: dict[str, list[str]],
    max_depth: int,
    max_paths: int,
) -> list[list[str]]:
    if not starts or not sinks or max_depth <= 0 or max_paths <= 0:
        return []
    paths: list[list[str]] = []
    for start in starts:
        if len(paths) >= max_paths:
            break
        queue: deque[list[str]] = deque([[start]])
        best_depth: dict[str, int] = {start: 0}
        while queue and len(paths) < max_paths:
            path = queue.popleft()
            node_id = path[-1]
            depth = len(path) - 1
            if node_id in sinks:
                paths.append(path)
                break
            if depth >= max_depth:
                continue
            for target_id in outgoing.get(node_id, []):
                if target_id in path:
                    continue
                next_depth = depth + 1
                if best_depth.get(target_id, 999_999) <= next_depth:
                    continue
                best_depth[target_id] = next_depth
                queue.append([*path, target_id])
    return paths


def _bounded_raw_static_corridor_paths(
    *,
    starts: list[str],
    sinks: set[str],
    edges: list[Edge],
    max_depth: int,
    max_paths: int,
    max_frontier: int,
) -> list[tuple[list[str], list[tuple[str, str, EdgeType]]]]:
    if not starts or not sinks or max_depth <= 0 or max_paths <= 0:
        return []
    paths: list[tuple[list[str], list[tuple[str, str, EdgeType]]]] = []
    outgoing: dict[str, list[Edge]] = {}
    for edge in edges:
        if edge.type == EdgeType.DATA_FLOW:
            outgoing.setdefault(edge.source_id, []).append(edge)
    for start in starts:
        if len(paths) >= max_paths:
            break
        queue: deque[tuple[list[str], list[tuple[str, str, EdgeType]]]] = deque(
            [([start], [])]
        )
        best_depth: dict[str, int] = {start: 0}
        while queue and len(paths) < max_paths:
            path, edge_keys = queue.popleft()
            node_id = path[-1]
            depth = len(path) - 1
            if node_id in sinks:
                paths.append((path, edge_keys))
                break
            if depth >= max_depth:
                continue
            expanded = 0
            for edge in outgoing.get(node_id, []):
                target_id = edge.target_id
                if target_id in path:
                    continue
                next_depth = depth + 1
                if best_depth.get(target_id, 999_999) <= next_depth:
                    continue
                best_depth[target_id] = next_depth
                queue.append((
                    [*path, target_id],
                    [*edge_keys, _raw_edge_key(edge)],
                ))
                expanded += 1
                if expanded >= max_frontier:
                    break
    return paths


def _raw_edge_key(edge: Edge) -> tuple[str, str, EdgeType]:
    return (edge.source_id, edge.target_id, edge.type)


def _filter_groups(groups: dict[str, list[str]], selected: set[str]) -> dict[str, list[str]]:
    return {
        group: [node_id for node_id in node_ids if node_id in selected]
        for group, node_ids in groups.items()
        if any(node_id in selected for node_id in node_ids)
    }
