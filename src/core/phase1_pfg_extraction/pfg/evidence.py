from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from core.phase1_pfg_extraction.pfg.program import Provenance, SourceSpan


class EvidenceRelationKind(str, Enum):
    CALL_RESOLUTION = "call_resolution"
    DATAFLOW = "dataflow"
    CONTROL = "control"
    ALIAS = "alias"
    LIFECYCLE_ENTRY = "lifecycle_entry"
    SANITIZER = "sanitizer"
    GUARD = "guard"
    FRAMEWORK_BINDING = "framework_binding"


class EvidenceQualityTier(str, Enum):
    STRONG = "strong"
    MEDIUM = "medium"
    WEAK = "weak"
    REJECTED = "rejected"


class EvidenceProofGranularity(str, Enum):
    EXACT_STEP = "exact_step"
    BOUNDED_TYPED_BRIDGE = "bounded_typed_bridge"
    GENERIC_SUMMARY = "generic_summary"
    WEAK_SUMMARY = "weak_summary"


class EvidenceAdmissionTier(str, Enum):
    STRICT = "strict"
    CANDIDATE = "candidate"
    WEAK = "weak"
    REJECTED = "rejected"


class EvidenceEndpointPolicy(str, Enum):
    EXACT_ENDPOINTS = "exact_endpoints"
    BOUNDED_ENDPOINTS = "bounded_endpoints"
    SUMMARY_ENDPOINTS = "summary_endpoints"


class EvidenceRelation(BaseModel):
    kind: EvidenceRelationKind
    source_id: str
    target_id: str | None = None
    description: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)


class EvidenceProof(BaseModel):
    granularity: EvidenceProofGranularity
    admission_tier: EvidenceAdmissionTier
    operator_family: str = ""
    endpoint_policy: EvidenceEndpointPolicy = EvidenceEndpointPolicy.SUMMARY_ENDPOINTS
    support_node_ids: list[str] = Field(default_factory=list)
    support_semantic_fact_ids: list[str] = Field(default_factory=list)
    residual_gaps: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class SemanticEvidenceFact(BaseModel):
    id: str
    task_id: str
    relation: EvidenceRelation
    language: str
    frontend: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_tier: EvidenceQualityTier = EvidenceQualityTier.STRONG
    evidence_text: str
    source_spans: list[SourceSpan] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    proof: EvidenceProof | None = None

    @model_validator(mode="after")
    def _has_traceable_evidence(self) -> "SemanticEvidenceFact":
        if not self.evidence_text.strip():
            raise ValueError(f"evidence {self.id} has empty evidence text")
        if not self.source_spans:
            raise ValueError(f"evidence {self.id} has no source spans")
        if not self.provenance:
            raise ValueError(f"evidence {self.id} has no provenance")
        return self


class EvidenceChain(BaseModel):
    id: str
    node_path: list[str] = Field(default_factory=list)
    static_edge_ids: list[str] = Field(default_factory=list)
    semantic_evidence: list[SemanticEvidenceFact] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
