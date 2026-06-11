

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from core.phase1_pfg_extraction.pfg.program import Provenance, SourceSpan


class SemanticUnitKind(str, Enum):
    VALUE = "value"
    ARGUMENT = "argument"
    PARAMETER = "parameter"
    CALL_RESULT = "call_result"
    STATE_SLOT = "state_slot"
    RESOURCE = "resource"
    TEMPLATE = "template"
    CONFIG = "config"
    DISPATCH_TARGET = "dispatch_target"
    ARTIFACT = "artifact"
    UNKNOWN = "unknown"


class SemanticRelationFamily(str, Enum):
    VALUE_FLOW = "value_flow"
    ARGUMENT_BINDING = "argument_binding"
    RETURN_BINDING = "return_binding"
    STATE_TRANSFER = "state_transfer"
    RESOURCE_BINDING = "resource_binding"
    TEMPLATE_BINDING = "template_binding"
    CONFIG_BINDING = "config_binding"
    DISPATCH_BINDING = "dispatch_binding"


class SemanticUnit(BaseModel):
    id: str
    kind: SemanticUnitKind
    stable_key: str
    node_ids: list[str] = Field(default_factory=list)
    semantic_fact_ids: list[str] = Field(default_factory=list)
    tokens: list[str] = Field(default_factory=list)
    language: str
    frontend: str
    source_span: SourceSpan | None = None
    provenance: list[Provenance] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_identity_and_provenance(self) -> "SemanticUnit":
        if not self.stable_key.strip():
            raise ValueError(f"semantic unit {self.id} has no stable key")
        if not self.node_ids and not self.semantic_fact_ids:
            raise ValueError(f"semantic unit {self.id} has no graph or semantic anchor")
        if not self.provenance:
            raise ValueError(f"semantic unit {self.id} has no provenance")
        return self


class CorridorGap(BaseModel):
    id: str
    source_unit_id: str
    target_unit_id: str
    source_node_id: str
    target_node_id: str
    expected_relation: SemanticRelationFamily
    graph_node_ids: list[str] = Field(default_factory=list)
    semantic_fact_ids: list[str] = Field(default_factory=list)
    replaces_candidate_evidence_id: str | None = None
    priority_score: float = Field(default=0.0, ge=0.0)
    source_reachable: bool = False
    target_reaches_sink: bool = False
    language: str
    frontend: str
    reason: str
    provenance: list[Provenance] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_strict_corridor_contract(self) -> "CorridorGap":
        if not self.source_unit_id or not self.target_unit_id:
            raise ValueError(f"corridor gap {self.id} has no unit endpoints")
        if not self.source_node_id or not self.target_node_id:
            raise ValueError(f"corridor gap {self.id} has no graph endpoints")
        if not self.graph_node_ids:
            raise ValueError(f"corridor gap {self.id} has no graph anchors")
        if not self.provenance:
            raise ValueError(f"corridor gap {self.id} has no provenance")
        return self
