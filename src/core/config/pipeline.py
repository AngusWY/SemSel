from __future__ import annotations

from dataclasses import replace
from math import ceil

from core.phase1_pfg_extraction import EvidenceExtractionConfig
from core.phase2_selection import Phase2LLMSelectionConfig, TaskSelectionConfig
from core.phase2_selection.profiles import ALLOWED_SELECTION_PROFILES
from core.phase1_pfg_extraction.pfg.raw_graph import RawProgramGraph
from core.phase3_repair.llm.client import LLMClient

_PHASE2_DEFAULTS = {
    "max_tasks": 6,
    "max_safety_tasks": 24,
    "llm_selection": {
        "enabled": True,
        "candidate_multiplier": 2.0,
        "max_candidates": 12,
        "max_selected": 4,
        "request_timeout_seconds": 180,
        "transient_retries": 1,
        "sdk_retries": 1,
    },
}

_PHASE3_DEFAULTS = {
    "max_attempts": 1,
    "parallel_workers": 8,
    "request_timeout_seconds": 180,
    "transient_retries": 1,
    "sdk_retries": 1,
}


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


def _choice_option(options: dict, key: str, default: str, allowed: set[str]) -> str:
    value = str(options.get(key, default) or default)
    return value if value in allowed else default


def _string_set_option(options: dict, key: str) -> frozenset[str]:
    value = options.get(key, ())
    if isinstance(value, str):
        return frozenset({value} if value else ())
    if isinstance(value, list | tuple | set):
        return frozenset(str(item) for item in value if str(item))
    return frozenset()


def configure_phase3_llm_client(llm: LLMClient, phase3_cfg: dict) -> None:
    phase3_cfg = {**_PHASE3_DEFAULTS, **(phase3_cfg or {})}
    request_timeout = float(phase3_cfg.get("request_timeout_seconds", 180) or 180)
    if request_timeout > 0:
        current_timeout = float(getattr(llm, "timeout_seconds", request_timeout))
        llm.timeout_seconds = min(current_timeout, request_timeout)

    transient_retries = phase3_cfg.get("transient_retries", 0)
    llm.transient_retries = max(0, int(transient_retries or 0))

    sdk_retries = phase3_cfg.get("sdk_retries", 0)
    llm.max_retries = max(0, int(sdk_retries or 0))


def configure_phase2_llm_client(llm: LLMClient, phase2_llm_cfg: dict) -> None:
    phase2_llm_cfg = {**_PHASE2_DEFAULTS["llm_selection"], **(phase2_llm_cfg or {})}
    request_timeout = float(phase2_llm_cfg.get("request_timeout_seconds", 180) or 180)
    if request_timeout > 0:
        current_timeout = float(getattr(llm, "timeout_seconds", request_timeout))
        llm.timeout_seconds = min(current_timeout, request_timeout)

    transient_retries = phase2_llm_cfg.get("transient_retries", 0)
    llm.transient_retries = max(0, int(transient_retries or 0))

    sdk_retries = phase2_llm_cfg.get("sdk_retries", 0)
    llm.max_retries = max(0, int(sdk_retries or 0))


def phase2_task_selection_config(
    cfg: dict,
    budget: int,
    *,
    max_tasks_override: int | None = None,
) -> TaskSelectionConfig:
    configured_phase2 = cfg.get("phase2") if isinstance(cfg.get("phase2"), dict) else {}
    phase2_cfg = {**_PHASE2_DEFAULTS, **configured_phase2}
    max_tasks = (
        max(0, int(max_tasks_override))
        if max_tasks_override is not None
        else phase2_base_task_budget(cfg, budget)
    )

    return TaskSelectionConfig(
        max_tasks=max_tasks,
        min_priority_score=_float_option(phase2_cfg, "min_priority_score", 0.05),
        max_safety_tasks=max(0, _int_option(phase2_cfg, "max_safety_tasks", 24)),
        distance_decay_factor=_float_option(phase2_cfg, "distance_decay_factor", 2.0),
        max_pair_candidate_product=max(
            0,
            _int_option(phase2_cfg, "max_pair_candidate_product", 100_000),
        ),
        max_candidates_per_operator=max(
            1,
            _int_option(phase2_cfg, "max_candidates_per_operator", 8),
        ),
        disable_operator_caps=bool(phase2_cfg.get("disable_operator_caps", False)),
        excluded_candidate_ids=_string_set_option(phase2_cfg, "excluded_candidate_ids"),
        excluded_gap_ids=_string_set_option(phase2_cfg, "excluded_gap_ids"),
        selection_profile=_choice_option(
            phase2_cfg,
            "selection_profile",
            "semantic",
            ALLOWED_SELECTION_PROFILES,
        ),
    )


def phase2_base_task_budget(
    cfg: dict,
    budget: int,
    *,
    max_tasks_override: int | None = None,
) -> int:
    if max_tasks_override is not None:
        return max(0, int(max_tasks_override))
    phase2_cfg = cfg.get("phase2") if isinstance(cfg.get("phase2"), dict) else {}
    return max(0, _int_option(phase2_cfg, "max_tasks", _PHASE2_DEFAULTS["max_tasks"]))


def phase2_llm_selection_options(cfg: dict) -> dict:
    phase2_cfg = cfg.get("phase2") if isinstance(cfg.get("phase2"), dict) else {}
    options = phase2_cfg.get("llm_selection")
    if isinstance(options, dict):
        return {**_PHASE2_DEFAULTS["llm_selection"], **options}
    return dict(_PHASE2_DEFAULTS["llm_selection"])


def phase2_llm_selection_enabled(cfg: dict) -> bool:
    return bool(phase2_llm_selection_options(cfg).get("enabled", False))


def phase2_llm_candidate_task_budget(
    cfg: dict,
    budget: int,
    *,
    max_selected_override: int | None = None,
) -> int:
    selected_budget = phase2_llm_selected_task_budget(
        cfg,
        budget,
        max_selected_override=max_selected_override,
    )
    if not phase2_llm_selection_enabled(cfg) or selected_budget <= 0:
        return selected_budget

    options = phase2_llm_selection_options(cfg)
    multiplier = max(1.0, _float_option(options, "candidate_multiplier", 1.5))
    max_candidates = max(selected_budget, _int_option(options, "max_candidates", 12))
    expanded = int(ceil(selected_budget * multiplier))
    return max(selected_budget, min(max_candidates, expanded))


def phase2_llm_selected_task_budget(
    cfg: dict,
    budget: int,
    *,
    max_selected_override: int | None = None,
) -> int:
    base_budget = phase2_base_task_budget(
        cfg,
        budget,
        max_tasks_override=max_selected_override,
    )
    if not phase2_llm_selection_enabled(cfg):
        return base_budget
    options = phase2_llm_selection_options(cfg)
    configured = options.get("max_selected")
    if configured is None:
        return base_budget
    return min(base_budget, max(0, _int_option(options, "max_selected", base_budget)))


def phase2_llm_selection_config(
    cfg: dict,
    budget: int,
    *,
    max_selected_override: int | None = None,
) -> Phase2LLMSelectionConfig:
    options = phase2_llm_selection_options(cfg)
    candidate_budget = phase2_llm_candidate_task_budget(
        cfg,
        budget,
        max_selected_override=max_selected_override,
    )
    prompt_template_version = str(
        options.get("prompt_template_version", "selector-advisor-v1")
        or "selector-advisor-v1"
    )
    return Phase2LLMSelectionConfig(
        max_selected=phase2_llm_selected_task_budget(
            cfg,
            budget,
            max_selected_override=max_selected_override,
        ),
        max_candidates=candidate_budget,
        prompt_template_version=prompt_template_version,
    )


def evidence_extraction_config(cfg: dict) -> EvidenceExtractionConfig:
    phase1_cfg = cfg.get("phase1") if isinstance(cfg.get("phase1"), dict) else {}
    extraction_cfg = phase1_cfg.get("extraction") if isinstance(phase1_cfg.get("extraction"), dict) else {}
    defaults = EvidenceExtractionConfig()
    return EvidenceExtractionConfig(
        max_nodes=max(1, _int_option(extraction_cfg, "max_nodes", defaults.max_nodes)),
        max_edges=max(1, _int_option(extraction_cfg, "max_edges", defaults.max_edges)),
        graph_radius=max(0, _int_option(extraction_cfg, "graph_radius", defaults.graph_radius)),
        max_distance_nodes=max(1, _int_option(extraction_cfg, "max_distance_nodes", defaults.max_distance_nodes)),
        same_file_line_window=max(0, _int_option(extraction_cfg, "same_file_line_window", defaults.same_file_line_window)),
        max_same_file_nodes=max(0, _int_option(extraction_cfg, "max_same_file_nodes", defaults.max_same_file_nodes)),
        max_static_corridor_path_length=max(
            0,
            _int_option(extraction_cfg, "max_static_corridor_path_length", defaults.max_static_corridor_path_length),
        ),
        max_static_corridor_paths=max(
            0,
            _int_option(extraction_cfg, "max_static_corridor_paths", defaults.max_static_corridor_paths),
        ),
        max_static_corridor_frontier=max(
            1,
            _int_option(extraction_cfg, "max_static_corridor_frontier", defaults.max_static_corridor_frontier),
        ),
        max_handoff_neighbor_nodes=max(
            0,
            _int_option(extraction_cfg, "max_handoff_neighbor_nodes", defaults.max_handoff_neighbor_nodes),
        ),
        max_handoff_expansion_rounds=max(
            0,
            _int_option(extraction_cfg, "max_handoff_expansion_rounds", defaults.max_handoff_expansion_rounds),
        ),
        max_scope_body_nodes=max(0, _int_option(extraction_cfg, "max_scope_body_nodes", defaults.max_scope_body_nodes)),
        large_graph_threshold_nodes=max(
            1,
            _int_option(extraction_cfg, "large_graph_threshold_nodes", defaults.large_graph_threshold_nodes),
        ),
        large_graph_threshold_edges=max(
            1,
            _int_option(extraction_cfg, "large_graph_threshold_edges", defaults.large_graph_threshold_edges),
        ),
        large_graph_max_nodes=max(1, _int_option(extraction_cfg, "large_graph_max_nodes", defaults.large_graph_max_nodes)),
        large_graph_max_edges=max(1, _int_option(extraction_cfg, "large_graph_max_edges", defaults.large_graph_max_edges)),
        large_graph_max_distance_nodes=max(
            1,
            _int_option(extraction_cfg, "large_graph_max_distance_nodes", defaults.large_graph_max_distance_nodes),
        ),
    )


def scale_guarded_extraction_config(
    config: EvidenceExtractionConfig,
    graph: RawProgramGraph,
) -> tuple[EvidenceExtractionConfig, dict[str, int]]:
    input_nodes = len(graph.nodes)
    input_edges = len(graph.edges)
    guard_applied = (
        input_nodes >= config.large_graph_threshold_nodes
        or input_edges >= config.large_graph_threshold_edges
    )
    stats = {
        "scale_guard_applied": 1 if guard_applied else 0,
        "scale_guard_input_nodes": input_nodes,
        "scale_guard_input_edges": input_edges,
        "scale_guard_threshold_nodes": config.large_graph_threshold_nodes,
        "scale_guard_threshold_edges": config.large_graph_threshold_edges,
    }
    if not guard_applied:
        return config, stats
    guarded = replace(
        config,
        max_nodes=min(config.max_nodes, config.large_graph_max_nodes),
        max_edges=min(config.max_edges, config.large_graph_max_edges),
        max_distance_nodes=min(config.max_distance_nodes, config.large_graph_max_distance_nodes),
    )
    stats.update(
        {
            "scale_guard_max_nodes": guarded.max_nodes,
            "scale_guard_max_edges": guarded.max_edges,
            "scale_guard_max_distance_nodes": guarded.max_distance_nodes,
        }
    )
    return guarded, stats
