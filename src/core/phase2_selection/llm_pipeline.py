from __future__ import annotations

from pathlib import Path

from core.phase2_selection import Phase2LLMTaskSelector, TaskSelectionResult
from core.phase3_repair.llm.client import LLMClient
from core.phase1_pfg_extraction.pfg import ProgramFactGraph
from core.config.pipeline import (
    configure_phase2_llm_client,
    phase2_llm_selection_config,
    phase2_llm_selection_enabled,
    phase2_llm_selection_options,
)
from core.config.logging import logger


def maybe_apply_phase2_llm_selection(
    *,
    graph: ProgramFactGraph,
    selection: TaskSelectionResult,
    cfg: dict,
    budget: int,
    max_selected_override: int | None = None,
    config_path: str | Path | None,
    default_config: Path,
    no_llm_patches: bool,
) -> TaskSelectionResult:

    if no_llm_patches or not phase2_llm_selection_enabled(cfg):
        return selection

    logger.info(
        "[Phase 2] LLM screening enabled: candidate_tasks=%s budget=%s.",
        len(selection.llm_tasks),
        budget,
    )
    llm = LLMClient(config_path=config_path or default_config)
    configure_phase2_llm_client(llm, phase2_llm_selection_options(cfg))
    result = Phase2LLMTaskSelector(
        llm,
        phase2_llm_selection_config(
            cfg,
            budget,
            max_selected_override=max_selected_override,
        ),
    ).select(graph, selection)
    stats = {
        **result.stats,
        "phase2_llm_selection_llm_invocations": result.llm_invocations,
    }
    logger.info(
        "[Phase 2] LLM screening complete: selected=%s dropped=%s fallback=%s.",
        len(result.selection.llm_tasks),
        stats.get("phase2_llm_selection_dropped_tasks", 0),
        stats.get("phase2_llm_selection_fallback", 0),
    )
    screened_selection = TaskSelectionResult(
        tasks=result.selection.tasks,
        llm_tasks=result.selection.llm_tasks,
        stats=stats,
    )
    return screened_selection
