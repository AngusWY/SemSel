from __future__ import annotations

from pathlib import Path
from typing import Any

from core.phase4_assembly import materialize_audit_paths
from core.phase4_assembly.reporting import write_report
from core.phase1_pfg_extraction.pfg.raw_graph import ResolutionReport


def build_and_write_success_report(
    *,
    graph: Any,
    assembly: Any,
    adapter: Any,
    resolved_output_dir: Path,
) -> ResolutionReport:
    audit_paths = materialize_audit_paths(graph, assembly.chains)

    report = ResolutionReport(
        internal_vulnerable=bool(assembly.chains),
        is_vulnerable=bool(audit_paths.reported_vulnerability_chains),
        vulnerability_paths=audit_paths.vulnerability_paths,
        reported_vulnerability_chains=audit_paths.reported_vulnerability_chains,
        audit_path_summaries=audit_paths.audit_path_summaries,
        primary_audit_path=audit_paths.primary_audit_path,
        description=None,
        engine=adapter.engine_name,
    )

    write_report(report, output_dir=str(resolved_output_dir))
    return report
