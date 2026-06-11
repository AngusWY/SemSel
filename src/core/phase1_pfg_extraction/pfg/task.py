from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from core.phase1_pfg_extraction.pfg.program import Provenance, SourceSpan


class ResolutionTaskKind(str, Enum):
    UNRESOLVED_CALL = "unresolved_call"
    FRAMEWORK_BINDING = "framework_binding"
    IMPLICIT_FLOW = "implicit_flow"
    ALIAS_OR_OBJECT_FLOW = "alias_or_object_flow"
    LIFECYCLE_ENTRY = "lifecycle_entry"
    SANITIZER_OR_GUARD = "sanitizer_or_guard"


class ResolutionTask(BaseModel):
    id: str
    kind: ResolutionTaskKind
    graph_node_ids: list[str] = Field(default_factory=list)
    graph_edge_ids: list[str] = Field(default_factory=list)
    language: str
    frontend: str
    reason: str
    priority_score: float = Field(default=0.0, ge=0.0)
    selection_features: dict[str, float] = Field(default_factory=dict)
    budget_hint: int = Field(default=1, ge=1)
    source_spans: list[SourceSpan] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_anchor_and_provenance(self) -> "ResolutionTask":
        if not self.graph_node_ids and not self.graph_edge_ids:
            raise ValueError(f"task {self.id} has no graph anchor")
        if not self.provenance:
            raise ValueError(f"task {self.id} has no provenance")
        return self
