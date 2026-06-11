from __future__ import annotations

from dataclasses import dataclass, field

from core.phase1_pfg_extraction.pfg.raw_graph import Edge, Node, NodeType, RawProgramGraph


@dataclass(frozen=True)
class RawRetentionConfig:
    max_handoff_neighbor_nodes: int = 1_000
    max_handoff_expansion_rounds: int = 4
    max_scope_body_nodes: int = 3_000


@dataclass(frozen=True)
class RawRetentionPlan:
    protected_node_ids: set[str] = field(default_factory=set)
    handoff_node_ids: set[str] = field(default_factory=set)
    scope_body_node_ids: set[str] = field(default_factory=set)
    stats: dict[str, int] = field(default_factory=dict)


class RawRetentionPlanner:
    def __init__(self, config: RawRetentionConfig | None = None) -> None:
        self.config = config or RawRetentionConfig()

    def build_plan(
        self,
        graph: RawProgramGraph,
        *,
        selected_node_ids: set[str],
        graph_distances: dict[str, int],
        anchors: list[str],
    ) -> RawRetentionPlan:
        rounds = max(0, self.config.max_handoff_expansion_rounds)
        if rounds <= 0:
            return RawRetentionPlan(stats=self._stats(set(), set(), 0))

        current = set(selected_node_ids)
        handoff_neighbors = _handoff_neighbors_by_node(graph)
        frontier = self._initial_handoff_frontier(graph, selected_node_ids, anchors)
        handoff_nodes: set[str] = set()
        scope_body_nodes: set[str] = set()
        completed_rounds = 0

        for _round in range(rounds):
            completed_rounds += 1
            before_count = len(handoff_nodes) + len(scope_body_nodes)

            handoff_budget = max(0, self.config.max_handoff_neighbor_nodes - len(handoff_nodes))
            new_handoff: set[str] = set()
            if handoff_budget > 0:
                new_handoff = self._handoff_neighbor_nodes_with_budget(
                    graph,
                    handoff_neighbors,
                    frontier,
                    graph_distances,
                    anchors,
                    excluded=current,
                    budget=handoff_budget,
                )
                handoff_nodes.update(new_handoff)
                current.update(new_handoff)

            scope_budget = max(0, self.config.max_scope_body_nodes - len(scope_body_nodes))
            new_scope_nodes: set[str] = set()
            if scope_budget > 0:
                new_scope_nodes = self._scope_body_nodes_for_seeds(
                    graph,
                    new_handoff or frontier,
                    graph_distances,
                    anchors,
                    excluded=current,
                    budget=scope_budget,
                )
                scope_body_nodes.update(new_scope_nodes)
                current.update(new_scope_nodes)

            frontier = new_handoff | new_scope_nodes
            if len(handoff_nodes) + len(scope_body_nodes) == before_count:
                break

        protected = handoff_nodes | scope_body_nodes
        return RawRetentionPlan(
            protected_node_ids=protected,
            handoff_node_ids=handoff_nodes,
            scope_body_node_ids=scope_body_nodes,
            stats=self._stats(handoff_nodes, scope_body_nodes, completed_rounds),
        )

    def _initial_handoff_frontier(
        self,
        graph: RawProgramGraph,
        selected: set[str],
        anchors: list[str],
    ) -> set[str]:
        anchor_files = {
            graph.nodes[anchor].location.file_path
            for anchor in anchors
            if anchor in graph.nodes and graph.nodes[anchor].location is not None
        }
        anchor_scope_keys = {
            raw_scope_key(graph.nodes[anchor])
            for anchor in anchors
            if anchor in graph.nodes and raw_scope_key(graph.nodes[anchor]) is not None
        }
        frontier = {
            node_id
            for node_id in selected
            if node_id in anchors
            or node_id in graph.breakpoints
            or (
                node_id in graph.nodes
                and is_audit_relevant_raw_node(graph.nodes[node_id])
                and (
                    raw_scope_key(graph.nodes[node_id]) in anchor_scope_keys
                    or (
                        graph.nodes[node_id].location is not None
                        and graph.nodes[node_id].location.file_path in anchor_files
                    )
                )
            )
        }
        if frontier:
            return frontier
        return {anchor for anchor in anchors if anchor in graph.nodes}

    def _handoff_neighbor_nodes_with_budget(
        self,
        graph: RawProgramGraph,
        handoff_neighbors: dict[str, set[str]],
        selected: set[str],
        graph_distances: dict[str, int],
        anchors: list[str],
        *,
        excluded: set[str] | None,
        budget: int,
    ) -> set[str]:
        if not selected or budget <= 0:
            return set()
        excluded = excluded or set()

        candidates: set[str] = set()
        for node_id in selected:
            for neighbor in handoff_neighbors.get(node_id, ()):
                if neighbor not in excluded and neighbor in graph.nodes:
                    candidates.add(neighbor)
        if not candidates:
            return set()

        ranked = sorted(
            candidates,
            key=lambda node_id: raw_node_rank(graph, node_id, graph_distances, anchors),
        )
        return set(ranked[:budget])

    def _scope_body_nodes_for_seeds(
        self,
        graph: RawProgramGraph,
        seeds: set[str],
        graph_distances: dict[str, int],
        anchors: list[str],
        *,
        excluded: set[str] | None,
        budget: int,
    ) -> set[str]:
        if not seeds or budget <= 0:
            return set()
        excluded = excluded or set()
        scopes = {
            raw_scope_key(graph.nodes[node_id])
            for node_id in seeds
            if node_id in graph.nodes and raw_scope_key(graph.nodes[node_id]) is not None
        }
        if not scopes:
            return set()

        candidates = [
            node_id
            for node_id, node in graph.nodes.items()
            if node_id not in excluded
            and raw_scope_key(node) in scopes
            and is_audit_relevant_raw_node(node)
        ]
        candidates.sort(
            key=lambda node_id: raw_node_rank(graph, node_id, graph_distances, anchors)
        )
        return set(candidates[:budget])

    @staticmethod
    def _stats(handoff_nodes: set[str], scope_body_nodes: set[str], rounds: int) -> dict[str, int]:
        return {
            "raw_handoff_neighbor_nodes": len(handoff_nodes),
            "raw_scope_body_nodes": len(scope_body_nodes),
            "raw_handoff_expansion_rounds": rounds,
        }


RAW_HANDOFF_EDGE_FAMILIES = {
    "call_argument_to_parameter",
    "call_resolution",
    "call_result",
    "resolved_return_to_callsite",
    "resolved_return_to_call_result",
    "return_to_call_result",
    "assignment_rhs_to_lhs",
}


def is_raw_handoff_edge(edge: Edge) -> bool:
    family = str(edge.properties.get("edge_family") or edge.properties.get("family") or "").strip().lower()
    if family in RAW_HANDOFF_EDGE_FAMILIES:
        return True
    role = str(edge.properties.get("role") or edge.properties.get("relation") or "").strip().lower()
    return role in RAW_HANDOFF_EDGE_FAMILIES


def _handoff_neighbors_by_node(graph: RawProgramGraph) -> dict[str, set[str]]:
    neighbors: dict[str, set[str]] = {}
    for edge in graph.edges:
        if not is_raw_handoff_edge(edge):
            continue
        if edge.source_id in graph.nodes and edge.target_id in graph.nodes:
            neighbors.setdefault(edge.source_id, set()).add(edge.target_id)
            neighbors.setdefault(edge.target_id, set()).add(edge.source_id)
    return neighbors


def raw_scope_key(node: Node) -> tuple[str, str, int] | None:
    if node.location is None:
        return None
    scope_name = str(node.scope_name or "").strip()
    if not scope_name or scope_name == "<module>":
        return None
    return (node.location.file_path, scope_name, int(node.scope_start_line or 0))


def is_audit_relevant_raw_node(node: Node) -> bool:
    if node.location is None:
        return False
    if node.type in {
        NodeType.PARAMETER,
        NodeType.CALL_SITE,
        NodeType.PROPAGATION,
        NodeType.BREAKPOINT,
        NodeType.SOURCE,
        NodeType.SINK,
    }:
        return True
    snippet = (node.context_snippet or "").strip()
    if not snippet:
        return False
    return any(token in snippet for token in ("=", "return ", "(", ".", "[", "]"))


def raw_node_rank(
    graph: RawProgramGraph,
    node_id: str,
    graph_distances: dict[str, int],
    anchors: list[str],
) -> tuple[int, int, int, str]:
    anchor_rank = 0 if node_id in anchors else 1
    graph_distance = graph_distances.get(node_id, 999_999)
    line_distance = min_raw_line_distance(
        graph.nodes[node_id],
        [graph.nodes[anchor] for anchor in anchors if anchor in graph.nodes],
    )
    return (
        anchor_rank,
        graph_distance,
        line_distance if line_distance is not None else 999_999,
        node_id,
    )


def min_raw_line_distance(
    node: Node,
    anchors: list[Node],
) -> int | None:
    if node.location is None:
        return None
    distances = [
        abs(node.location.start_line - anchor.location.start_line)
        for anchor in anchors
        if anchor.location is not None
        and anchor.location.file_path == node.location.file_path
    ]
    if not distances:
        return None
    return min(distances)
