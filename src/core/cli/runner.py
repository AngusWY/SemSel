from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.frontend.factory import create_adapter as _create_adapter
from core.phase2_selection import ResolutionTaskSelector
from core.phase4_assembly import EvidenceAssembler
from core.config.pipeline import phase2_llm_candidate_task_budget, phase2_task_selection_config
from core.phase4_assembly.finalization import build_and_write_success_report
from core.phase4_assembly.iterative_resolution import (
    iterative_resolution_enabled,
    resolve_iterative_phase2_phase3,
)
from core.phase1_pfg_extraction.pipeline import prepare_phase1_graphs
from core.phase2_selection.llm_pipeline import maybe_apply_phase2_llm_selection
from core.phase3_repair.pipeline import resolve_phase3_evidence
from core.phase4_assembly.output import (
    resolve_repo_relative_output_dir as _resolve_repo_relative_output_dir,
    write_empty_report as _write_empty_report,
)
from core.phase1_pfg_extraction.pfg.raw_graph import ResolutionReport
from core.config.loader import load_config
from core.config.logging import logger
from core.phase1_pfg_extraction.rules.loader import resolve_taint_specs

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG = _REPO_ROOT / "default_setting" / "config.yaml"


def run_pipeline(
    target: str,
    config: str | Path | None = None,
    rules_file: Optional[str] = None,
    output_dir: str = "reports",
) -> ResolutionReport:
    budget = 25
    cfg = load_config(config)
    target_path = str(Path(target).resolve())
    resolved_output_dir = _resolve_repo_relative_output_dir(output_dir)

    source_specs, sink_specs, language = resolve_taint_specs(
        rules_file=rules_file,
    )

    phase1_result = prepare_phase1_graphs(
        cfg=cfg,
        target_path=target_path,
        language=language,
        source_specs=source_specs,
        sink_specs=sink_specs,
        adapter_factory=_create_adapter,
    )
    adapter = phase1_result.adapter

    if phase1_result.missing_match_graph is not None:
        logger.warning("[Phase 1] Missing sources/sinks - generating empty report.")
        return _write_empty_report(
            graph=phase1_result.missing_match_graph,
            reason="No sources or sinks matched",
            resolved_output_dir=resolved_output_dir,
            engine=adapter.engine_name,
        )

    analysis_graph = phase1_result.analysis_graph

    if iterative_resolution_enabled(cfg):
        iterative_result = resolve_iterative_phase2_phase3(
            graph=analysis_graph,
            cfg=cfg,
            budget=budget,
            config_path=config,
            default_config=_DEFAULT_CONFIG,
            no_llm_patches=False,
        )
        selection = iterative_result.selection
        evidence = iterative_result.evidence
    else:
        selection_budget = phase2_llm_candidate_task_budget(cfg, budget)
        selection = ResolutionTaskSelector(
            phase2_task_selection_config(
                cfg,
                budget,
                max_tasks_override=selection_budget,
            )
        ).select(analysis_graph)
        selection = maybe_apply_phase2_llm_selection(
            graph=analysis_graph,
            selection=selection,
            cfg=cfg,
            budget=budget,
            config_path=config,
            default_config=_DEFAULT_CONFIG,
            no_llm_patches=False,
        )

        phase3_result = resolve_phase3_evidence(
            graph=analysis_graph,
            selection=selection,
            cfg=cfg,
            config_path=config,
            default_config=_DEFAULT_CONFIG,
            no_llm_patches=False,
        )
        evidence = phase3_result.evidence

    assembly = EvidenceAssembler().assemble(analysis_graph, evidence)

    if not assembly.chains:
        logger.warning("[Phase 4] No evidence chains assembled - generating empty report.")
        return _write_empty_report(
            graph=analysis_graph,
            reason="No vulnerability evidence chains assembled",
            resolved_output_dir=resolved_output_dir,
            engine=adapter.engine_name,
        )

    return build_and_write_success_report(
        graph=analysis_graph,
        assembly=assembly,
        adapter=adapter,
        resolved_output_dir=resolved_output_dir,
    )


def main() -> None:
    from core.cli.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
