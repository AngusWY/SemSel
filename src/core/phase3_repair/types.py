from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from core.phase1_pfg_extraction.pfg import SemanticEvidenceFact


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: str | None = None,
    ) -> Any:
        ...


@dataclass(frozen=True)
class EvidenceRejection:
    task_id: str
    reason: str
    details: str = ""


@dataclass(frozen=True)
class GapRepairResult:
    evidence: list[SemanticEvidenceFact]
    rejections: list[EvidenceRejection]
