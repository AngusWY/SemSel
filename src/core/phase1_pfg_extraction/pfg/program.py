

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class ProgramNodeKind(str, Enum):
    FILE = "file"
    MODULE = "module"
    FUNCTION = "function"
    METHOD = "method"
    CALLSITE = "callsite"
    VALUE = "value"
    FIELD = "field"
    OBJECT = "object"
    PARAMETER = "parameter"
    RETURN = "return"
    GUARD = "guard"
    UNKNOWN = "unknown"


class ProgramEdgeKind(str, Enum):
    CALLS = "calls"
    DATAFLOW = "dataflow"
    CONTROL = "control"
    CONTAINS = "contains"
    RESOLVES_TO = "resolves_to"
    MAY_ALIAS = "may_alias"
    MAY_WRITE = "may_write"
    MAY_READ = "may_read"


class SemanticFactKind(str, Enum):
    IDENTIFIER = "identifier"
    ASSIGNMENT = "assignment"
    CALL = "call"
    PARAMETER = "parameter"
    FIELD_ACCESS = "field_access"
    ITERATION = "iteration"
    CARRIER = "carrier"
    TEMPLATE = "template"
    DESERIALIZATION = "deserialization"
    GUARD = "guard"
    DIAGNOSTIC = "diagnostic"


class SourceSpan(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    start_column: int | None = None
    end_column: int | None = None

    model_config = ConfigDict(frozen=True)


class Provenance(BaseModel):
    frontend: str
    language: str
    raw_ids: list[str] = Field(default_factory=list)
    extractor: str = ""
    query: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)


class ProgramNode(BaseModel):
    id: str
    kind: ProgramNodeKind
    label: str
    language: str
    frontend: str
    source_span: SourceSpan | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    provenance: list[Provenance] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _require_provenance(self) -> "ProgramNode":
        if not self.provenance:
            raise ValueError(f"node {self.id} has no provenance")
        return self


class ProgramEdge(BaseModel):
    id: str
    source_id: str
    target_id: str
    kind: ProgramEdgeKind
    language: str
    frontend: str
    source_span: SourceSpan | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    provenance: list[Provenance] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _require_provenance(self) -> "ProgramEdge":
        if not self.provenance:
            raise ValueError(f"edge {self.id} has no provenance")
        return self


class SemanticFact(BaseModel):
    id: str
    kind: SemanticFactKind
    node_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    language: str
    frontend: str
    source_span: SourceSpan | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    provenance: list[Provenance] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _require_anchor_and_provenance(self) -> "SemanticFact":
        if not self.node_ids and not self.edge_ids:
            raise ValueError(f"semantic fact {self.id} has no graph anchor")
        if not self.provenance:
            raise ValueError(f"semantic fact {self.id} has no provenance")
        return self


class ProgramFactGraph(BaseModel):
    language: str
    frontend: str
    nodes: dict[str, ProgramNode] = Field(default_factory=dict)
    edges: list[ProgramEdge] = Field(default_factory=list)
    semantic_facts: dict[str, SemanticFact] = Field(default_factory=dict)
    semantic_units: dict[str, dict[str, Any]] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    sink_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    _edge_ids: set[str] = PrivateAttr(default_factory=set)
    _incoming_edges_by_node: dict[str, list[ProgramEdge]] = PrivateAttr(default_factory=dict)
    _outgoing_edges_by_node: dict[str, list[ProgramEdge]] = PrivateAttr(default_factory=dict)
    _edges_by_pair: dict[tuple[str, str], list[ProgramEdge]] = PrivateAttr(default_factory=dict)
    _semantic_fact_ids_by_kind: dict[SemanticFactKind, list[str]] = PrivateAttr(default_factory=dict)
    _semantic_fact_ids_by_node: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        self._edge_ids = {edge.id for edge in self.edges}
        self._incoming_edges_by_node = {}
        self._outgoing_edges_by_node = {}
        self._edges_by_pair = {}
        for edge in self.edges:
            self._index_edge(edge)
        self._semantic_fact_ids_by_kind = {}
        self._semantic_fact_ids_by_node = {}
        for fact in self.semantic_facts.values():
            self._index_semantic_fact(fact)

    def add_node(
        self,
        node: ProgramNode,
        *,
        source: bool = False,
        sink: bool = False,
    ) -> None:
        self._check_language(node.language)
        self.nodes[node.id] = node
        if source and node.id not in self.source_ids:
            self.source_ids.append(node.id)
        if sink and node.id not in self.sink_ids:
            self.sink_ids.append(node.id)

    def add_edge(self, edge: ProgramEdge) -> None:
        self._check_language(edge.language)
        if edge.source_id not in self.nodes:
            raise ValueError(f"edge {edge.id} has unknown source {edge.source_id}")
        if edge.target_id not in self.nodes:
            raise ValueError(f"edge {edge.id} has unknown target {edge.target_id}")
        self.edges.append(edge)
        self._edge_ids.add(edge.id)
        self._index_edge(edge)

    def add_semantic_fact(self, fact: SemanticFact) -> None:
        self._check_language(fact.language)
        for node_id in fact.node_ids:
            if node_id not in self.nodes:
                raise ValueError(f"semantic fact {fact.id} has unknown node {node_id}")
        for edge_id in fact.edge_ids:
            if edge_id not in self._edge_ids:
                raise ValueError(f"semantic fact {fact.id} has unknown edge {edge_id}")
        previous = self.semantic_facts.get(fact.id)
        if previous is not None:
            self._unindex_semantic_fact(previous)
        self.semantic_facts[fact.id] = fact
        self._index_semantic_fact(fact)

    def semantic_facts_by_kind(self, kind: SemanticFactKind) -> list[SemanticFact]:
        return [
            self.semantic_facts[fact_id]
            for fact_id in self._semantic_fact_ids_by_kind.get(kind, [])
            if fact_id in self.semantic_facts
        ]

    def semantic_facts_for_node(
        self,
        node_id: str,
        *,
        kind: SemanticFactKind | None = None,
        role: str | None = None,
    ) -> list[SemanticFact]:
        result: list[SemanticFact] = []
        for fact_id in self._semantic_fact_ids_by_node.get(node_id, []):
            fact = self.semantic_facts.get(fact_id)
            if fact is None:
                continue
            if kind is not None and fact.kind != kind:
                continue
            if role is not None and str(fact.properties.get("role") or "") != role:
                continue
            result.append(fact)
        return result

    def outgoing_edges(
        self,
        node_id: str,
        *,
        kinds: set[ProgramEdgeKind] | None = None,
    ) -> list[ProgramEdge]:
        edges = self._outgoing_edges_by_node.get(node_id, [])
        if kinds is None:
            return list(edges)
        return [edge for edge in edges if edge.kind in kinds]

    def incoming_edges(
        self,
        node_id: str,
        *,
        kinds: set[ProgramEdgeKind] | None = None,
    ) -> list[ProgramEdge]:
        edges = self._incoming_edges_by_node.get(node_id, [])
        if kinds is None:
            return list(edges)
        return [edge for edge in edges if edge.kind in kinds]

    def _index_edge(self, edge: ProgramEdge) -> None:
        self._outgoing_edges_by_node.setdefault(edge.source_id, []).append(edge)
        self._incoming_edges_by_node.setdefault(edge.target_id, []).append(edge)
        self._edges_by_pair.setdefault((edge.source_id, edge.target_id), []).append(edge)

    def _index_semantic_fact(self, fact: SemanticFact) -> None:
        self._semantic_fact_ids_by_kind.setdefault(fact.kind, []).append(fact.id)
        for node_id in fact.node_ids:
            self._semantic_fact_ids_by_node.setdefault(node_id, []).append(fact.id)

    def _unindex_semantic_fact(self, fact: SemanticFact) -> None:
        self._remove_index_value(self._semantic_fact_ids_by_kind, fact.kind, fact.id)
        for node_id in fact.node_ids:
            self._remove_index_value(self._semantic_fact_ids_by_node, node_id, fact.id)

    @staticmethod
    def _remove_index_value(index: dict[Any, list[str]], key: Any, value: str) -> None:
        values = index.get(key)
        if not values:
            return
        index[key] = [item for item in values if item != value]
        if not index[key]:
            del index[key]

    def static_edge_between(
        self,
        source_id: str,
        target_id: str,
    ) -> ProgramEdge | None:
        edges = self._edges_by_pair.get((source_id, target_id), [])
        return edges[0] if edges else None

    def _check_language(self, language: str) -> None:
        if self.language != "mixed" and language != self.language:
            raise ValueError(f"graph language={self.language} cannot contain {language}")
