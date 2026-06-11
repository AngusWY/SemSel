from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from core.phase4_assembly.admission import evidence_admission_rejection_reason
from core.phase1_pfg_extraction.pfg import (
    EvidenceChain,
    ProgramEdge,
    ProgramEdgeKind,
    ProgramFactGraph,
    SemanticEvidenceFact,
)


@dataclass(frozen=True)
class EvidenceAssemblyConfig:
    min_evidence_confidence: float = 0.3
    max_path_length: int = 24
    max_chains: int = 0
    max_candidate_paths: int = 0
    max_search_states: int = 20_000
    max_queue_size: int = 50_000
    max_similar_chains_per_group: int = 0


@dataclass(frozen=True)
class EvidenceAssemblyResult:
    chains: list[EvidenceChain]
    rejected_evidence: dict[str, str]


@dataclass(frozen=True)
class _Step:
    target_id: str
    static_edge_id: str | None = None
    evidence_id: str | None = None


@dataclass(frozen=True)
class _FoundPath:
    node_ids: list[str]
    static_edge_ids: list[str]
    evidence_ids: list[str]


class EvidenceAssembler:


    _STATIC_PATH_KINDS = {ProgramEdgeKind.DATAFLOW}

    def __init__(self, config: EvidenceAssemblyConfig | None = None) -> None:
        self.config = config or EvidenceAssemblyConfig()

    def assemble(
        self,
        graph: ProgramFactGraph,
        evidence: list[SemanticEvidenceFact],
    ) -> EvidenceAssemblyResult:
        valid_evidence, rejected = self._admitted_evidence(graph, evidence)
        adjacency, edge_by_id = self._adjacency(graph, valid_evidence)
        paths = self._find_paths(graph, adjacency)
        chains = self._chains(graph, edge_by_id, valid_evidence, paths)
        chains = self._dedupe_chains(graph, chains)
        chains = chains[: self.config.max_chains] if self.config.max_chains > 0 else chains
        chains = [
            chain.model_copy(update={"id": f"chain:{index}"})
            for index, chain in enumerate(chains)
        ]

        return EvidenceAssemblyResult(
            chains=chains,
            rejected_evidence=rejected,
        )

    def _admitted_evidence(
        self,
        graph: ProgramFactGraph,
        evidence: list[SemanticEvidenceFact],
    ) -> tuple[dict[str, SemanticEvidenceFact], dict[str, str]]:
        valid: dict[str, SemanticEvidenceFact] = {}
        rejected: dict[str, str] = {}
        for fact in evidence:
            reason = evidence_admission_rejection_reason(
                graph,
                fact,
                min_confidence=self.config.min_evidence_confidence,
            )
            if reason is not None:
                rejected[fact.id] = reason
                continue
            if fact.relation.target_id is None:
                rejected[fact.id] = "missing_target"
                continue
            valid[fact.id] = fact
        return valid, rejected

    def _adjacency(
        self,
        graph: ProgramFactGraph,
        evidence_by_id: dict[str, SemanticEvidenceFact],
    ) -> tuple[dict[str, list[_Step]], dict[str, ProgramEdge]]:
        adjacency: dict[str, list[_Step]] = {}
        edge_by_id: dict[str, ProgramEdge] = {}
        for edge in graph.edges:
            if edge.kind not in self._STATIC_PATH_KINDS:
                continue
            edge_by_id[edge.id] = edge
            adjacency.setdefault(edge.source_id, []).append(_Step(edge.target_id, static_edge_id=edge.id))
        for fact in evidence_by_id.values():
            target_id = fact.relation.target_id
            if target_id is None:
                continue
            adjacency.setdefault(fact.relation.source_id, []).append(_Step(target_id, evidence_id=fact.id))
        for node_id in adjacency:
            adjacency[node_id].sort(key=lambda step: (step.target_id, step.static_edge_id or "", step.evidence_id or ""))
        return adjacency, edge_by_id

    def _find_paths(
        self,
        graph: ProgramFactGraph,
        adjacency: dict[str, list[_Step]],
    ) -> list[_FoundPath]:
        starts = [node_id for node_id in graph.source_ids if node_id in graph.nodes]
        sinks = {node_id for node_id in graph.sink_ids if node_id in graph.nodes}
        if not starts or not sinks:
            return []

        max_paths = self.config.max_candidate_paths if self.config.max_candidate_paths > 0 else None
        queue: deque[tuple[str, list[str], list[str], list[str]]] = deque(
            (source_id, [source_id], [], []) for source_id in starts
        )
        found: list[_FoundPath] = []
        explored = 0
        truncated = False

        while queue:
            node_id, node_path, static_edge_ids, evidence_ids = queue.popleft()
            explored += 1
            if explored > self.config.max_search_states:
                truncated = True
                break
            if node_id in sinks:
                found.append(_FoundPath(node_path, static_edge_ids, evidence_ids))
                if max_paths is not None and len(found) >= max_paths:
                    break
                continue
            if len(node_path) >= self.config.max_path_length:
                continue
            for step in adjacency.get(node_id, []):
                if step.target_id in node_path:
                    continue
                if len(queue) >= self.config.max_queue_size:
                    truncated = True
                    break
                queue.append(
                    (
                        step.target_id,
                        [*node_path, step.target_id],
                        [*static_edge_ids, step.static_edge_id] if step.static_edge_id else static_edge_ids,
                        [*evidence_ids, step.evidence_id] if step.evidence_id else evidence_ids,
                    )
                )
            if truncated:
                break

        found.sort(key=lambda path: self._path_sort_key(graph, path))
        return found

    def _path_sort_key(self, graph: ProgramFactGraph, path: _FoundPath) -> tuple:
        return (
            -_path_audit_score(graph, path.node_ids),
            -len(path.evidence_ids),
            -len(path.static_edge_ids),
            len(path.node_ids),
            path.node_ids,
        )

    def _chains(
        self,
        graph: ProgramFactGraph,
        edge_by_id: dict[str, ProgramEdge],
        evidence_by_id: dict[str, SemanticEvidenceFact],
        paths: list[_FoundPath],
    ) -> list[EvidenceChain]:
        chains: list[EvidenceChain] = []
        for index, path in enumerate(paths):
            semantic_evidence = [evidence_by_id[evidence_id] for evidence_id in path.evidence_ids]
            confidence_values = [
                edge_by_id[edge_id].confidence
                for edge_id in path.static_edge_ids
                if edge_id in edge_by_id
            ]
            confidence_values.extend(fact.confidence for fact in semantic_evidence)
            chains.append(
                EvidenceChain(
                    id=f"chain:raw:{index}",
                    node_path=path.node_ids,
                    static_edge_ids=path.static_edge_ids,
                    semantic_evidence=semantic_evidence,
                    confidence=min(confidence_values) if confidence_values else 0.0,
                )
            )
        return chains

    def _dedupe_chains(
        self,
        graph: ProgramFactGraph,
        chains: list[EvidenceChain],
    ) -> list[EvidenceChain]:
        kept: list[EvidenceChain] = []
        seen: set[tuple[tuple[str, int], ...] | tuple[str, ...]] = set()
        for chain in chains:
            signature = _line_signature(graph, chain.node_path) or tuple(chain.node_path)
            if signature in seen:
                continue
            kept.append(chain)
            seen.add(signature)
        return kept

def _line_signature(
    graph: ProgramFactGraph,
    node_ids: list[str],
) -> tuple[tuple[str, int], ...]:
    signature: list[tuple[str, int]] = []
    for node_id in node_ids:
        node = graph.nodes.get(node_id)
        span = node.source_span if node is not None else None
        if span is not None:
            signature.append((span.file_path, span.start_line))
    return tuple(dict.fromkeys(signature))


def _path_audit_score(graph: ProgramFactGraph, node_ids: list[str]) -> int:
    score = 0
    for node_id in node_ids:
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        score += _audit_code_score(_node_code(node), _node_symbol(node))
    return score


def _node_code(node: ProgramNode) -> str:
    for key in ("code_snippet", "span_text", "context_snippet"):
        value = node.properties.get(key)
        if value:
            return " ".join(str(value).split())
    return node.label


def _node_symbol(node: ProgramNode) -> str:
    return str(node.properties.get("symbol") or node.properties.get("name") or node.label or node.id)


def _audit_code_score(code: str, symbol: str) -> int:
    text = " ".join((code or "").split())
    if not text:
        return -2
    lower = text.lower()
    symbol_lower = (symbol or "").strip().lower()
    score = 0
    if "=" in text:
        score += 4
    if "(" in text:
        score += 3
    if "return " in lower:
        score += 2
    if "[" in text or "." in text:
        score += 1
    if any(token in lower for token in (" + ", ".format(", "f'", 'f"')):
        score += 3
    if any(
        token in lower
        for token in (
            "class.forname",
            "eval(",
            "exec(",
            "execute(",
            "fileoutputstream",
            "new socket",
            "newinstance",
            "pickle.loads",
            ".post(",
            ".delete(",
            "popen(",
            "subprocess.",
        )
    ):
        score += 6
    if (
        text == symbol
        and "(" not in text
        and "=" not in text
        and "." not in text
        and "[" not in text
        and len(text) < 32
    ):
        score -= 2
    if symbol_lower in {"<dataflow_node>", "dataflow_node", "attribute", "name", "value"}:
        score -= 2
    return score
