from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from typing import Any

from core.phase4_assembly.admission import overlay_admission_rejection_reason
from core.phase2_selection import ResolutionTaskSelector, TaskSelectionResult
from core.phase4_assembly import EvidenceAssembler
from core.phase1_pfg_extraction.pfg import ProgramFactGraph, ResolutionTask, SemanticEvidenceFact
from core.config.pipeline import (
    phase2_llm_candidate_task_budget,
    phase2_llm_selection_enabled,
    phase2_task_selection_config,
)
from core.phase4_assembly.evidence_overlay import build_evidence_overlay_graph
from core.phase2_selection.llm_pipeline import maybe_apply_phase2_llm_selection
from core.phase3_repair.pipeline import resolve_phase3_evidence
from core.config.logging import logger


@dataclass(frozen=True)
class IterativeResolutionConfig:
    enabled: bool = True
    max_rounds: int = 3
    budget_multiplier: float = 1.0
    stop_on_chain: bool = False
    stop_on_stable_chain: bool = True
    chain_stability_patience: int = 1


@dataclass(frozen=True)
class IterativeResolutionResult:
    selection: TaskSelectionResult
    evidence: list[SemanticEvidenceFact]


def iterative_resolution_enabled(cfg: dict) -> bool:
    return iterative_resolution_config(cfg).enabled


def iterative_resolution_config(cfg: dict) -> IterativeResolutionConfig:
    options = cfg.get("iterative_resolution")
    if not isinstance(options, dict):
        return IterativeResolutionConfig()
    return IterativeResolutionConfig(
        enabled=bool(options.get("enabled", True)),
        max_rounds=max(1, _int_option(options, "max_rounds", 3)),
        budget_multiplier=max(1.0, _float_option(options, "budget_multiplier", 1.0)),
        stop_on_chain=bool(options.get("stop_on_chain", False)),
        stop_on_stable_chain=bool(options.get("stop_on_stable_chain", True)),
        chain_stability_patience=max(1, _int_option(options, "chain_stability_patience", 1)),
    )


def resolve_iterative_phase2_phase3(
    *,
    graph: ProgramFactGraph,
    cfg: dict,
    budget: int,
    config_path: str | Path | None,
    default_config: Path,
    no_llm_patches: bool,
) -> IterativeResolutionResult:
    iterative_cfg = iterative_resolution_config(cfg)
    total_budget = max(0, int(ceil(max(budget, 0) * iterative_cfg.budget_multiplier)))
    per_round_budget = max(1, int(ceil(total_budget / iterative_cfg.max_rounds))) if total_budget else 0
    remaining_budget = total_budget
    accepted_evidence: list[SemanticEvidenceFact] = []
    accepted_evidence_ids: set[str] = set()
    attempted_gap_ids: set[str] = set()
    attempted_tasks: list[ResolutionTask] = []
    previous_chain_signature: tuple[Any, ...] | None = None
    stable_chain_rounds = 0

    for round_index in range(1, iterative_cfg.max_rounds + 1):
        if remaining_budget <= 0:
            break

        round_budget = min(per_round_budget, remaining_budget)
        overlay_graph = build_evidence_overlay_graph(
            graph,
            accepted_evidence,
            iteration_round=round_index,
        )
        if phase2_llm_selection_enabled(cfg):
            selection_budget = phase2_llm_candidate_task_budget(
                cfg,
                round_budget,
                max_selected_override=round_budget,
            )
            base_selection_config = phase2_task_selection_config(
                cfg,
                round_budget,
                max_tasks_override=selection_budget,
            )
        else:
            base_selection_config = phase2_task_selection_config(cfg, round_budget)
        selection_config = replace(
            base_selection_config,
            excluded_candidate_ids=frozenset(attempted_gap_ids),
            excluded_gap_ids=frozenset(attempted_gap_ids),
        )
        selection = ResolutionTaskSelector(selection_config).select(overlay_graph)
        selection = maybe_apply_phase2_llm_selection(
            graph=overlay_graph,
            selection=selection,
            cfg=cfg,
            budget=round_budget,
            max_selected_override=round_budget,
            config_path=config_path,
            default_config=default_config,
            no_llm_patches=no_llm_patches,
        )
        selected_count = len(selection.llm_tasks)
        if selected_count == 0:
            break

        logger.info(
            "[Iterative Phase2/3] round=%s llm_tasks=%s remaining_budget=%s",
            round_index,
            selected_count,
            remaining_budget,
        )
        phase3_result = resolve_phase3_evidence(
            graph=overlay_graph,
            selection=selection,
            cfg=cfg,
            config_path=config_path,
            default_config=default_config,
            no_llm_patches=no_llm_patches,
        )
        attempted_tasks.extend(selection.llm_tasks)
        for task in selection.llm_tasks:
            attempted_gap_ids.update(_task_gap_ids(task))
        remaining_budget = max(0, remaining_budget - phase3_result.llm_invocations)

        new_evidence = _admit_overlay_evidence(
            graph,
            phase3_result.evidence,
            accepted_evidence_ids,
        )
        accepted_evidence.extend(new_evidence)
        accepted_evidence_ids.update(fact.id for fact in new_evidence)

        assembly = EvidenceAssembler().assemble(graph, accepted_evidence)
        chain_signature = _chain_signature(assembly)
        if assembly.chains:
            if previous_chain_signature is not None and chain_signature == previous_chain_signature:
                stable_chain_rounds += 1
            else:
                stable_chain_rounds = 0
            previous_chain_signature = chain_signature
        else:
            stable_chain_rounds = 0
            previous_chain_signature = None

        if iterative_cfg.stop_on_chain:
            if assembly.chains:
                break
        elif (
            iterative_cfg.stop_on_stable_chain
            and assembly.chains
            and stable_chain_rounds >= iterative_cfg.chain_stability_patience
        ):
            break
        if not new_evidence:
            break
        if remaining_budget <= 0:
            break

    combined_selection = TaskSelectionResult(
        tasks=attempted_tasks,
        llm_tasks=attempted_tasks,
        stats={},
    )
    return IterativeResolutionResult(
        selection=combined_selection,
        evidence=accepted_evidence,
    )


def _admit_overlay_evidence(
    graph: ProgramFactGraph,
    evidence: list[SemanticEvidenceFact],
    accepted_evidence_ids: set[str],
) -> list[SemanticEvidenceFact]:
    accepted: list[SemanticEvidenceFact] = []
    for fact in evidence:
        if fact.id in accepted_evidence_ids:
            continue
        reason = overlay_admission_rejection_reason(graph, fact)
        if reason is not None:
            continue
        accepted.append(fact)
    return accepted


def _task_gap_ids(task: ResolutionTask) -> set[str]:
    ids: set[str] = set()
    for key in ("candidate_id", "semantic_gap_id"):
        value = task.context.get(key)
        if isinstance(value, str) and value:
            ids.add(value)
    for key in ("semantic_gap_ids", "covered_gap_ids"):
        value = task.context.get(key)
        if isinstance(value, list | tuple | set):
            ids.update(str(item) for item in value if str(item))
    return ids


def _chain_signature(assembly: Any) -> tuple[Any, ...]:
    signatures: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    for chain in list(getattr(assembly, "chains", []) or [])[:3]:
        evidence_ids = tuple(
            str(getattr(fact, "id", fact))
            for fact in (getattr(chain, "semantic_evidence", []) or [])
        )
        signatures.append(
            (
                tuple(str(node_id) for node_id in (getattr(chain, "node_path", []) or [])),
                tuple(str(edge_id) for edge_id in (getattr(chain, "static_edge_ids", []) or [])),
                evidence_ids,
            )
        )
    return tuple(signatures)


def _int_option(options: dict, key: str, default: int) -> int:
    try:
        return int(options.get(key, default))
    except (TypeError, ValueError):
        return default


def _float_option(options: dict, key: str, default: float) -> float:
    try:
        return float(options.get(key, default))
    except (TypeError, ValueError):
        return default
