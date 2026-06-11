from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.phase3_repair import GapRepairer
from core.phase3_repair.llm.client import LLMClient
from core.config.pipeline import configure_phase3_llm_client
from core.config.logging import logger


@dataclass(frozen=True)
class Phase3RunResult:
    evidence: list[Any]
    llm_invocations: int


def resolve_phase3_evidence(
    *,
    graph: Any,
    selection: Any,
    cfg: dict,
    config_path: str | Path | None,
    default_config: Path,
    no_llm_patches: bool,
) -> Phase3RunResult:

    llm_invocations = 0
    evidence: list[Any] = []
    logger.info(
        "[Phase 3] tasks: llm=%s",
        len(selection.llm_tasks),
    )

    if selection.llm_tasks and not no_llm_patches:
        logger.info("[Phase 3] Resolving %s LLM semantic tasks.", len(selection.llm_tasks))
        llm = LLMClient(config_path=config_path or default_config)
        phase3_cfg = cfg.get("phase3") if isinstance(cfg.get("phase3"), dict) else {}
        configure_phase3_llm_client(llm, phase3_cfg)
        phase3_result = GapRepairer(
            llm,
            max_attempts=int(phase3_cfg.get("max_attempts", 1) or 1),
            parallel_workers=int(phase3_cfg.get("parallel_workers", 8) or 8),
        ).resolve(graph, selection.llm_tasks)
        logger.info(
            "[Phase 3] LLM semantic resolution complete: evidence=%s rejected=%s.",
            len(phase3_result.evidence),
            len(phase3_result.rejections),
        )
        evidence.extend(phase3_result.evidence)
        llm_invocations = len(selection.llm_tasks)

    return Phase3RunResult(
        evidence=evidence,
        llm_invocations=llm_invocations,
    )
