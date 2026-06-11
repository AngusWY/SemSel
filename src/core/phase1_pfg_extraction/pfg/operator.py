

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.phase1_pfg_extraction.pfg.evidence import EvidenceAdmissionTier, EvidenceProofGranularity, EvidenceRelationKind
from core.phase1_pfg_extraction.pfg.program import SemanticFactKind
from core.phase1_pfg_extraction.pfg.semantic import SemanticRelationFamily
from core.phase1_pfg_extraction.pfg.task import ResolutionTaskKind


class OperatorEndpointPolicy(str, Enum):
    FRONTIER_WITH_WAYPOINT = "frontier_with_waypoint"
    EXACT_FRONTIER_PAIR = "exact_frontier_pair"
    DIAGNOSTIC_ONLY = "diagnostic_only"


class EndpointMatchSpec(BaseModel):
    roles: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    token_spaces: tuple[str, ...] = ()
    fact_kinds: tuple[SemanticFactKind, ...] = ()

    model_config = ConfigDict(frozen=True)


class OperatorSelectionSpec(BaseModel):
    priority: float = Field(default=0.1, ge=0.0)
    cap: int | None = Field(default=None, ge=1)
    candidate_only: bool = False

    model_config = ConfigDict(frozen=True)


class OperatorProofSpec(BaseModel):
    endpoint_policy: OperatorEndpointPolicy = OperatorEndpointPolicy.FRONTIER_WITH_WAYPOINT
    expected_granularity: EvidenceProofGranularity = EvidenceProofGranularity.EXACT_STEP
    expected_admission_tier: EvidenceAdmissionTier = EvidenceAdmissionTier.STRICT
    residual_gap_policy: str = "must_be_empty"
    max_relations: int = Field(default=1, ge=1)
    allowed_relation_kinds: tuple[EvidenceRelationKind, ...] = (
        EvidenceRelationKind.DATAFLOW,
        EvidenceRelationKind.ALIAS,
    )

    model_config = ConfigDict(frozen=True)


class OperatorSpec(BaseModel):
    family: str
    gap_operator: str
    gap_pattern: str
    reason: str
    relation_family: SemanticRelationFamily
    task_kind: ResolutionTaskKind
    source: EndpointMatchSpec = Field(default_factory=EndpointMatchSpec)
    target: EndpointMatchSpec = Field(default_factory=EndpointMatchSpec)
    required_fact_kinds: tuple[SemanticFactKind, ...] = ()
    selection: OperatorSelectionSpec = Field(default_factory=OperatorSelectionSpec)
    proof: OperatorProofSpec = Field(default_factory=OperatorProofSpec)
    validator_name: str = ""
    strict_allowed: bool = True

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _has_required_names(self) -> "OperatorSpec":
        if not self.family.strip():
            raise ValueError("operator spec has no family")
        if not self.gap_operator.strip():
            raise ValueError(f"operator spec {self.family} has no gap operator")
        if not self.gap_pattern.strip():
            raise ValueError(f"operator spec {self.family} has no gap pattern")
        return self
