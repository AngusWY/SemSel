from __future__ import annotations

from pathlib import Path

from core.phase4_assembly.reporting import make_empty_report, write_report
from core.phase1_pfg_extraction.pfg.raw_graph import ResolutionReport

_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_repo_relative_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


def write_empty_report(
    *,
    graph,
    reason: str,
    resolved_output_dir: Path,
    engine: str = "",
) -> ResolutionReport:
    report = make_empty_report(
        graph,
        reason=reason,
        engine=engine,
    )
    write_report(report, output_dir=str(resolved_output_dir))
    return report
