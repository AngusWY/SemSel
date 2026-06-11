from __future__ import annotations

import json
import os
from pathlib import Path

from core.phase4_assembly.audit_path import (
    audit_path_display_role,
    audit_path_key_evidence_items,
    audit_path_missing_binding_markdown,
    audit_path_node_brief,
    audit_path_role_sections,
    build_audit_path_selection,
)
from core.phase1_pfg_extraction.pfg.raw_graph import ResolutionReport
from core.config.logging import logger


_REPO_ROOT = Path(__file__).resolve().parents[3]


def make_empty_report(
    graph,
    reason: str = "No sources or sinks matched",
    engine: str = "",
) -> ResolutionReport:
    return ResolutionReport(
        internal_vulnerable=False,
        is_vulnerable=False,
        description=reason,
        engine=engine,
    )


def generate_json(report: ResolutionReport) -> dict:
    payload = report.model_dump(mode="json")
    payload["system_result"] = (
        "success" if payload.get("reported_vulnerability_chains") or payload.get("vulnerability_paths") else "failure"
    )
    payload["reported_chain_count"] = len(payload.get("reported_vulnerability_chains") or [])
    return payload


def write_report(
    report: ResolutionReport,
    output_dir: str = "reports",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    md_path = os.path.join(output_dir, "vulnerability_report.md")
    json_path = os.path.join(output_dir, "break_report.json")

    display_report = _report_with_relative_paths(report)
    markdown = _generate_markdown(display_report)
    json_payload = generate_json(display_report)

    Path(md_path).write_text(markdown, encoding="utf-8")
    Path(json_path).write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("[Report] wrote markdown=%s json=%s", md_path, json_path)
    return json_path


def _report_with_relative_paths(report: ResolutionReport) -> ResolutionReport:
    vulnerability_paths = [_relative_path(path) for path in report.vulnerability_paths]
    reported_chains = [_relative_path(path) for path in report.reported_vulnerability_chains]
    selected_paths = reported_chains or vulnerability_paths
    selection = build_audit_path_selection(selected_paths)
    return report.model_copy(
        update={
            "vulnerability_paths": vulnerability_paths,
            "reported_vulnerability_chains": list(selection["reported_chains"]),
            "audit_path_summaries": list(selection["summaries"]),
            "primary_audit_path": dict(selection["primary"]),
        }
    )


def _relative_path(path: list) -> list:
    return [_relative_path_node(node) for node in path]


def _relative_path_node(node):
    file_path = getattr(node, "file_path", "")
    return node.model_copy(update={"file_path": _relative_file_path(file_path)})


def _relative_file_path(file_path: str) -> str:
    if not file_path:
        return ""
    try:
        path = Path(file_path)
        if path.is_absolute():
            return str(path.resolve().relative_to(_REPO_ROOT))
    except ValueError:
        return file_path
    return file_path


def _generate_markdown(report: ResolutionReport) -> str:
    audit_selection = _report_audit_selection(report)
    summaries = [summary for summary in audit_selection["summaries"] if summary.get("path")]
    reported_chain_count = len(summaries)
    system_result = (
        "potential vulnerability chains generated"
        if reported_chain_count
        else "failed to generate vulnerability chain"
    )
    lines = [
        "# Vulnerability Report",
        "",
        "## Summary",
        "",
        f"- Engine: `{report.engine or 'N/A'}`",
        f"- System Result: `{system_result}`",
        f"- Reported Vulnerability Chains: `{reported_chain_count}`",
    ]
    lines.append("")

    if summaries:
        lines.extend(["## Reported Vulnerability Chains", ""])
        for index, summary in enumerate(summaries, 1):
            path = summary["path"]
            lines.extend(_reported_chain_markdown(index, summary))
            lines.extend(audit_path_missing_binding_markdown(path))
            lines.extend(
                audit_path_role_sections(
                    path,
                    suffix=f"Chain #{index}" if len(summaries) > 1 else "",
                )
            )
    else:
        lines.extend(
            [
                "## Reported Vulnerability Chains",
                "",
                "The system did not produce a source-to-sink vulnerability chain.",
                "",
            ]
        )

    lines.extend(["## Result", ""])
    if summaries:
        lines.append(
            "The report contains deduplicated source-to-sink chains for manual audit."
        )
    else:
        lines.append("No source-to-sink chain was generated.")
    lines.append("")

    return "\n".join(lines)


def _report_audit_selection(report: ResolutionReport) -> dict:
    if report.reported_vulnerability_chains and report.audit_path_summaries:
        return {
            "primary": report.primary_audit_path,
            "reported_chains": list(report.reported_vulnerability_chains),
            "summaries": list(report.audit_path_summaries),
        }
    if report.primary_audit_path and report.audit_path_summaries:
        return {
            "primary": report.primary_audit_path,
            "reported_chains": [summary["path"] for summary in report.audit_path_summaries if summary.get("path")],
            "summaries": list(report.audit_path_summaries),
        }
    return build_audit_path_selection(report.vulnerability_paths)


def _path_markdown(index: int, path, *, clean: bool = False, title: str | None = None) -> list[str]:
    title = title or (f"Clean Path #{index}" if clean else f"Path #{index}")
    lines = [
        f"### {title}",
        "",
        "| Step | Role | File | Line | Symbol | Evidence |",
        "|---:|---|---|---:|---|---|",
    ]
    for step, node in enumerate(path, 1):
        location = _node_location(node)
        file_path, line = _split_location(location)
        role = audit_path_display_role(node, path, step)
        symbol = _escape_table_cell(node.symbol or node.node_id)
        snippet = _escape_table_cell(node.code_snippet or "")
        lines.append(f"| {step} | `{role}` | `{file_path}` | {line} | `{symbol}` | {snippet} |")
    lines.append("")
    return lines


def _reported_chain_markdown(index: int, summary: dict) -> list[str]:
    path_index = summary.get("path_index", index)
    lines = [
        f"### Chain #{index}",
        "",
        f"- Source Chain: `#{path_index}`",
        "",
    ]
    lines.extend(_key_evidence_markdown(summary))
    lines.extend(_path_markdown(index, summary["path"], clean=True, title=f"Chain Steps #{index}"))
    return lines


def _key_evidence_markdown(summary_or_path) -> list[str]:
    if isinstance(summary_or_path, dict):
        items = [
            item
            for item in summary_or_path.get("key_evidence") or []
            if isinstance(item, dict) and item.get("node") is not None
        ]
        if not items:
            items = audit_path_key_evidence_items(list(summary_or_path.get("path") or []))
    else:
        items = audit_path_key_evidence_items(list(summary_or_path or []))

    lines = ["### Key Evidence", ""]
    for item in items:
        lines.append(f"- {item.get('role', 'Evidence')}: {audit_path_node_brief(item['node'])}")
    lines.append("")
    return lines


def _split_location(location: str) -> tuple[str, str]:
    if ":" not in location:
        return location, "0"
    file_path, line = location.rsplit(":", 1)
    return file_path, line


def _escape_table_cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def _node_location(node) -> str:
    if not node.file_path:
        return "unknown:0"
    if node.end_line is not None and node.end_line != node.line_number:
        return f"{node.file_path}:{node.line_number}-{node.end_line}"
    return f"{node.file_path}:{node.line_number}"
