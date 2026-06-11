from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NodeType(str, Enum):
    SOURCE = 'source'
    SINK = 'sink'
    METHOD = 'method'
    PARAMETER = 'parameter'
    CALL_SITE = 'call_site'
    PROPAGATION = 'propagation'
    BREAKPOINT = 'breakpoint'
    UNKNOWN = 'unknown'


class EdgeType(str, Enum):
    DATA_FLOW = 'data_flow'
    CALL = 'call'
    VIRTUAL = 'virtual'


class TaintSpecKind(str, Enum):
    FUNCTION = 'function'
    NAME = 'name'
    FILE = 'file'
    LOCATION = 'location'


class BreakpointKind(str, Enum):
    UNRESOLVED_NAME = 'unresolved_name'
    UNRESOLVED_ATTR = 'unresolved_attr'
    DYNAMIC_DISPATCH = 'dynamic_dispatch'
    INDIRECT_CALL = 'indirect_call'
    UNKNOWN = 'unknown'


class TaintSpec(BaseModel):
    kind: TaintSpecKind
    value: str
    line: int | None = None
    file: str | None = None
    group: str | None = None


class Location(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    start_column: int | None = None
    end_column: int | None = None
    model_config = ConfigDict(frozen=True)


class Node(BaseModel):
    id: str
    type: NodeType
    label: str
    location: Location | None = None
    scope_name: str | None = None
    scope_start_line: int | None = None
    context_snippet: str | None = None
    breakpoint_kind: BreakpointKind | None = None
    model_config = ConfigDict(frozen=True)


class Edge(BaseModel):
    source_id: str
    target_id: str
    type: EdgeType = EdgeType.DATA_FLOW
    weight: float = 1.0
    is_virtual: bool = False
    properties: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(frozen=True)

    @model_validator(mode='before')
    @classmethod
    def _virtual_flag_from_type(cls, data: Any) -> Any:
        if isinstance(data, dict):
            t = data.get('type')
            if t == EdgeType.VIRTUAL or t == EdgeType.VIRTUAL.value or t == 'virtual':
                return {**data, 'is_virtual': True}
        return data


class RawProgramGraph(BaseModel):
    nodes: dict[str, Node] = Field(default_factory=dict)
    edges: list[Edge] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    sinks: list[str] = Field(default_factory=list)
    breakpoints: list[str] = Field(default_factory=list)
    source_groups: dict[str, list[str]] = Field(default_factory=dict)
    sink_groups: dict[str, list[str]] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PathNode(BaseModel):
    node_id: str
    file_path: str
    line_number: int
    end_line: int | None = None
    code_snippet: str
    node_type: str
    symbol: str | None = None
    chain_role: str | None = None
    enclosing_method_signature: str | None = None
    enclosing_method_start_line: int | None = None
    enclosing_method_end_line: int | None = None
    anchor_match_status: str | None = None
    anchor_match_kind: str | None = None
    anchor_match_reason: str | None = None


class ResolutionReport(BaseModel):
    internal_vulnerable: bool = False
    is_vulnerable: bool = False
    vulnerability_paths: list[list[PathNode]] = Field(default_factory=list)
    reported_vulnerability_chains: list[list[PathNode]] = Field(default_factory=list)
    audit_path_summaries: list[dict[str, Any]] = Field(default_factory=list)
    primary_audit_path: dict[str, Any] = Field(default_factory=dict)
    description: str | None = None
    engine: str = ''

    @model_validator(mode='after')
    def _sync_vulnerability_flags(self) -> 'ResolutionReport':
        if self.is_vulnerable and not self.internal_vulnerable:
            self.internal_vulnerable = self.is_vulnerable
        return self
