from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable

from core.phase1_pfg_extraction import EvidenceExtractionBuilder, RawProgramGraphExtractionBuilder
from core.config.pipeline import evidence_extraction_config, scale_guarded_extraction_config
from core.phase1_pfg_extraction.rules.marking import mark_sources_and_sinks


@dataclass(frozen=True)
class Phase1RunResult:
    adapter: Any
    missing_match_graph: Any | None = None
    analysis_graph: Any | None = None
    raw_graph: Any | None = None
    raw_extraction_stats: dict[str, Any] | None = None
    pfg_extraction_stats: dict[str, Any] | None = None


def prepare_phase1_graphs(
    *,
    cfg: dict,
    target_path: str,
    language: str,
    source_specs: list[Any],
    sink_specs: list[Any],
    adapter_factory: Callable[[dict], Any],
) -> Phase1RunResult:
    adapter = adapter_factory(cfg)
    raw_graph = adapter.extract_raw_graph_for_specs(
        target_path,
        language=language,
        source_specs=source_specs,
        sink_specs=sink_specs,
    )

    if (not raw_graph.sources or not raw_graph.sinks) and bool(raw_graph.metadata.get("bounded_extraction")):
        raw_graph = mark_sources_and_sinks(
            adapter.extract_raw_graph(target_path, language=language),
            source_specs,
            sink_specs,
        )

    if not raw_graph.sources or not raw_graph.sinks:
        return Phase1RunResult(
            adapter=adapter,
            missing_match_graph=raw_graph,
        )

    extraction_config, scale_guard_stats = scale_guarded_extraction_config(
        evidence_extraction_config(cfg),
        raw_graph,
    )
    raw_extraction_result = RawProgramGraphExtractionBuilder(extraction_config).extract(raw_graph)
    pfg = adapter.normalize_graph(raw_extraction_result.graph, language=language)
    pfg.metadata["raw_breakpoint_count"] = len(raw_graph.breakpoints)
    pfg.metadata["phase1_raw_extraction_stats"] = raw_extraction_result.stats
    pfg.metadata["phase1_scale_guard_stats"] = scale_guard_stats
    pfg_extraction_result = EvidenceExtractionBuilder(extraction_config).extract(pfg)
    analysis_graph = pfg_extraction_result.graph
    analysis_graph.metadata["phase1_raw_extraction_stats"] = raw_extraction_result.stats
    analysis_graph.metadata["phase1_pfg_extraction_stats"] = pfg_extraction_result.stats
    analysis_graph.metadata["phase1_scale_guard_stats"] = scale_guard_stats

    gc.collect()

    return Phase1RunResult(
        adapter=adapter,
        raw_graph=raw_extraction_result.graph,
        analysis_graph=analysis_graph,
        raw_extraction_stats=raw_extraction_result.stats,
        pfg_extraction_stats=pfg_extraction_result.stats,
    )
