from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from core.phase4_assembly.audit_path import build_audit_path_selection
from core.phase1_pfg_extraction.pfg import EvidenceChain, ProgramFactGraph, ProgramNode, ProgramNodeKind
from core.phase1_pfg_extraction.pfg.raw_graph import PathNode


@dataclass(frozen=True)
class AuditPathMaterialization:
    vulnerability_paths: list[list[PathNode]]
    reported_vulnerability_chains: list[list[PathNode]]
    audit_path_summaries: list[dict[str, Any]]
    primary_audit_path: dict[str, Any]


def materialize_audit_paths(
    graph: ProgramFactGraph,
    chains: list[EvidenceChain],
    *,
    max_paths: int | None = None,
) -> AuditPathMaterialization:
    paths = materialize_vulnerability_paths(graph, chains, max_paths=max_paths)
    selection = build_audit_path_selection(
        paths,
        max_reported_chains=max_paths,
    )
    reported = list(selection["reported_chains"])
    return AuditPathMaterialization(
        vulnerability_paths=reported,
        reported_vulnerability_chains=reported,
        audit_path_summaries=list(selection["summaries"]),
        primary_audit_path=dict(selection["primary"]),
    )


def materialize_vulnerability_paths(
    graph: ProgramFactGraph,
    chains: list[EvidenceChain],
    *,
    max_paths: int | None = None,
) -> list[list[PathNode]]:
    selected = _select_chains(graph, chains, max_paths=max_paths)
    paths: list[list[PathNode]] = []
    for chain in selected:
        node_ids = _dedupe_preserving_order(expanded_node_path_for_chain(graph, chain))
        if not node_ids:
            continue
        paths.append([
            _path_node_for_id(
                graph,
                node_id,
                chain_role=_chain_role(graph, node_id, index, len(node_ids)),
            )
            for index, node_id in enumerate(node_ids)
            if node_id in graph.nodes
        ])
    return paths


def expanded_node_path_for_chain(
    graph: ProgramFactGraph,
    chain: EvidenceChain,
) -> list[str]:


    if not chain.node_path:
        return []
    support_by_segment: dict[tuple[str, str], list[str]] = {}
    for fact in chain.semantic_evidence:
        target_id = fact.relation.target_id
        if target_id is None:
            continue
        support_ids = list((fact.proof.support_node_ids if fact.proof is not None else []) or [])
        support_ids.extend(str(item) for item in fact.relation.properties.get("support_node_ids", []) or [])
        support_by_segment.setdefault((fact.relation.source_id, target_id), []).extend(
            node_id for node_id in support_ids if node_id in graph.nodes
        )

    expanded: list[str] = []
    for source_id, target_id in zip(chain.node_path, chain.node_path[1:]):
        _append_once(expanded, source_id)
        for support_id in support_by_segment.get((source_id, target_id), []):
            if support_id not in {source_id, target_id}:
                _append_once(expanded, support_id)
    _append_once(expanded, chain.node_path[-1])
    return _with_local_assignment_context(graph, expanded)


def _with_local_assignment_context(
    graph: ProgramFactGraph,
    node_ids: list[str],
) -> list[str]:
    enriched: list[str] = []
    original = set(node_ids)
    source_ids = set(graph.source_ids)
    for node_id in node_ids:
        if node_id in source_ids:
            _append_once(enriched, node_id)
            continue
        for dependency_id in _local_assignment_dependencies(graph, node_id, original):
            _append_once(enriched, dependency_id)
        _append_once(enriched, node_id)
    return enriched


def _local_assignment_dependencies(
    graph: ProgramFactGraph,
    node_id: str,
    original_path: set[str],
    *,
    depth: int = 0,
) -> list[str]:
    if depth >= 3:
        return []
    node = graph.nodes.get(node_id)
    if node is None or node.source_span is None:
        return []
    symbols = _dependency_symbols_for_node(node, include_assignment_text=depth > 0)
    if not symbols:
        return []

    dependencies: list[str] = []
    for symbol in symbols:
        assignment_id = _nearest_prior_assignment(graph, node, symbol, original_path)
        if assignment_id is None:
            continue
        for nested_id in _local_assignment_dependencies(
            graph,
            assignment_id,
            original_path | {assignment_id},
            depth=depth + 1,
        ):
            _append_once(dependencies, nested_id)
        _append_once(dependencies, assignment_id)
    return dependencies


def _dependency_symbols_for_node(node: ProgramNode, *, include_assignment_text: bool = True) -> list[str]:
    props = node.properties
    text = " ".join(
        part
        for part in (
            _source_text_for_node(node),
            str(props.get("code_snippet") or ""),
            str(props.get("span_text") or ""),
            str(props.get("context_snippet") or ""),
            str(props.get("symbol") or node.label or ""),
        )
        if part
    )
    is_assignment = bool(props.get("assignment_lhs_tokens")) or props.get("assignment_side") == "expression"
    lhs_tokens = {str(token).lower() for token in props.get("assignment_lhs_tokens", []) or []}
    if is_assignment:
        lhs_tokens.update(
            token.lower()
            for token in (_symbol(node), node.label)
            if _is_simple_identifier(str(token))
        )
    raw_tokens = list(props.get("assignment_rhs_tokens", []) or [])
    if is_assignment or (include_assignment_text and "=" in text):
        raw_tokens.extend(_identifier_terms(text))
    else:
        raw_tokens.extend(_receiver_symbols(text))
        symbol = str(props.get("symbol") or node.label or "")
        if _is_simple_identifier(symbol):
            raw_tokens.append(symbol)

    symbols: list[str] = []
    for token in raw_tokens:
        value = str(token)
        if not _is_dependency_symbol(value):
            continue
        if value.lower() in lhs_tokens:
            continue
        if value not in symbols:
            symbols.append(value)
    return symbols[:8]


def _nearest_prior_assignment(
    graph: ProgramFactGraph,
    node: ProgramNode,
    symbol: str,
    original_path: set[str],
) -> str | None:
    span = node.source_span
    if span is None:
        return None
    same_scope_candidates: list[tuple[tuple[int, int, int, int, str], str]] = []
    fallback_candidates: list[tuple[tuple[int, int, int, int, str], str]] = []
    node_scope = str(node.properties.get("scope_name") or "")
    for candidate_id, candidate in graph.nodes.items():
        if candidate_id in original_path or candidate_id == node.id:
            continue
        candidate_span = candidate.source_span
        if candidate_span is None:
            continue
        if candidate_span.file_path != span.file_path:
            continue
        if candidate_span.start_line >= span.start_line:
            continue
        if span.start_line - candidate_span.start_line > 40:
            continue
        candidate_scope = str(candidate.properties.get("scope_name") or "")
        if node_scope and candidate_scope and node_scope != candidate_scope:
            continue
        lhs_tokens = {
            str(token)
            for token in candidate.properties.get("assignment_lhs_tokens", []) or []
        }
        if symbol not in lhs_tokens and _symbol(candidate) != symbol and candidate.label != symbol:
            continue
        item = (_assignment_context_rank(candidate, span.start_line), candidate_id)
        if node_scope and candidate_scope == node_scope:
            same_scope_candidates.append(item)
        else:
            fallback_candidates.append(item)
    candidates = same_scope_candidates or fallback_candidates
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def _assignment_context_rank(candidate: ProgramNode, target_line: int) -> tuple[int, int, int, int, str]:
    span = candidate.source_span
    line = span.start_line if span is not None else 0
    code = _code_snippet(candidate)
    side = str(candidate.properties.get("assignment_side") or "")
    expression = int(side == "expression")
    rich = int("=" in code or expression)
    span_lines = (span.end_line - span.start_line + 1) if span is not None else 1
    width = len(code)
    return (-line, -expression, -rich, -span_lines, -width, candidate.id)


def _identifier_terms(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or "")
        if token.lower() not in {"self", "cls", "none", "true", "false", "return"}
    ]


def _receiver_symbols(text: str) -> list[str]:
    symbols: list[str] = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.", text or ""):
        symbol = match.group(1)
        if symbol not in symbols:
            symbols.append(symbol)
    return symbols


def _is_dependency_symbol(value: str) -> bool:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
        return False
    return value.lower() not in {
        "as",
        "def",
        "for",
        "from",
        "if",
        "in",
        "is",
        "limit",
        "none",
        "not",
        "order",
        "return",
        "score",
        "select",
        "where",
    }


def _select_chains(
    graph: ProgramFactGraph,
    chains: list[EvidenceChain],
    *,
    max_paths: int | None,
) -> list[EvidenceChain]:
    ranked = sorted(
        enumerate(chains),
        key=lambda item: _chain_sort_key(graph, item[1], item[0]),
    )
    selected: list[EvidenceChain] = []
    seen: set[tuple[tuple[str, int], ...] | tuple[str, ...]] = set()
    for _index, chain in ranked:
        signature = _line_signature(graph, chain.node_path) or tuple(chain.node_path)
        if signature in seen:
            continue
        selected.append(chain)
        seen.add(signature)
        if max_paths is not None and max_paths > 0 and len(selected) >= max_paths:
            break
    return selected


def _chain_sort_key(
    graph: ProgramFactGraph,
    chain: EvidenceChain,
    index: int,
) -> tuple:
    node_set = set(chain.node_path)
    covers_source = bool(node_set & set(graph.source_ids))
    covers_sink = bool(node_set & set(graph.sink_ids))
    return (
        -int(covers_source and covers_sink),
        -_audit_chain_score(graph, chain),
        -len(chain.semantic_evidence),
        -len(chain.static_edge_ids),
        -chain.confidence,
        len(chain.node_path),
        index,
    )


def _path_node_for_id(
    graph: ProgramFactGraph,
    node_id: str,
    *,
    chain_role: str,
) -> PathNode:
    node = graph.nodes[node_id]
    span = node.source_span
    return PathNode(
        node_id=node.id,
        file_path=span.file_path if span is not None else "",
        line_number=span.start_line if span is not None else 0,
        end_line=span.end_line if span is not None else None,
        code_snippet=_code_snippet(node),
        node_type=chain_role,
        symbol=_display_symbol(node, chain_role),
        chain_role=chain_role,
        enclosing_method_signature=_optional_str(node.properties.get("enclosing_method_signature") or node.properties.get("scope_name")),
        enclosing_method_start_line=_optional_int(node.properties.get("enclosing_method_start_line") or node.properties.get("scope_start_line")),
        enclosing_method_end_line=_optional_int(node.properties.get("enclosing_method_end_line") or node.properties.get("scope_end_line")),
        anchor_match_status=_optional_str(node.properties.get("anchor_match_status")),
        anchor_match_kind=_optional_str(node.properties.get("anchor_match_kind")),
        anchor_match_reason=_optional_str(node.properties.get("anchor_match_reason")),
    )


def _chain_role(graph: ProgramFactGraph, node_id: str, index: int, path_len: int) -> str:
    if node_id in set(graph.source_ids) or index == 0:
        return "source"
    if node_id in set(graph.sink_ids) or index == path_len - 1:
        return "sink"
    return "propagation"


def _code_snippet(node: ProgramNode) -> str:
    raw = ""
    for key in ("code_snippet", "span_text", "context_snippet"):
        value = node.properties.get(key)
        if value:
            raw = " ".join(str(value).split())
            break
    if not raw:
        raw = node.label
    source_text = _source_text_for_node(node)
    if (
        node.kind == ProgramNodeKind.PARAMETER
        and source_text
        and _normalized_contains(source_text, raw)
        and _source_text_has_initial_handoff(source_text)
    ):
        return source_text
    if source_text and _source_text_is_more_auditable(raw, source_text):
        return source_text
    return raw


def _audit_chain_score(graph: ProgramFactGraph, chain: EvidenceChain) -> int:
    score = 0
    for node_id in _dedupe_preserving_order(expanded_node_path_for_chain(graph, chain)):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        score += _audit_code_score(_code_snippet(node), _symbol(node))
    return score


def _audit_code_score(code: str, symbol: str) -> int:
    text = " ".join((code or "").split())
    if not text:
        return -2
    lower = text.lower()
    symbol_lower = (symbol or "").strip().lower()
    score = 0
    if "=" in text:
        score += 4
    if "(" in text:
        score += 3
    if "return " in lower:
        score += 2
    if "[" in text or "." in text:
        score += 1
    if any(token in lower for token in (" + ", ".format(", "f'", 'f"')):
        score += 3
    if any(
        token in lower
        for token in (
            "class.forname",
            "eval(",
            "exec(",
            "execute(",
            "fileoutputstream",
            "new socket",
            "newinstance",
            "pickle.loads",
            ".post(",
            ".delete(",
            "popen(",
            "subprocess.",
        )
    ):
        score += 6
    if (
        text == symbol
        and "(" not in text
        and "=" not in text
        and "." not in text
        and "[" not in text
        and len(text) < 32
    ):
        score -= 2
    if symbol_lower in {"<dataflow_node>", "dataflow_node", "attribute", "name", "value"}:
        score -= 2
    return score


def _symbol(node: ProgramNode) -> str:
    value = node.properties.get("symbol") or node.properties.get("name") or node.label or node.id
    return str(value)


def _display_symbol(node: ProgramNode, chain_role: str) -> str:
    symbol = _symbol(node)
    if chain_role != "sink":
        return symbol
    if symbol.strip().lower() not in {"attribute", "call", "<dataflow_node>", "dataflow_node", "name", "value"}:
        return symbol
    call = _call_target_from_code(_code_snippet(node))
    return call or symbol


def _call_target_from_code(code: str) -> str:
    for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\s*\(", code or ""):
        target = match.group(0).rstrip("(").strip()
        if target in {"if", "for", "while", "with"}:
            continue
        return target
    return ""


def _source_text_for_node(node: ProgramNode) -> str:
    span = node.source_span
    if span is None or not span.file_path:
        return ""
    max_lines = 5
    start_line = span.start_line
    end_line = span.end_line
    if node.kind == ProgramNodeKind.PARAMETER:
        max_lines = 8
        scope_start = _optional_int(node.properties.get("scope_start_line"))
        if scope_start is not None and scope_start < span.start_line:
            start_line = max(scope_start, span.start_line - max_lines + 1)
        scope_end = _optional_int(
            node.properties.get("scope_end_line") or node.properties.get("enclosing_method_end_line")
        )
        if scope_end is not None and scope_end > end_line:
            end_line = min(scope_end, start_line + max_lines - 1)
        elif end_line == span.end_line:
            end_line = start_line + max_lines - 1
    lines: list[str] = []
    try:
        with open(span.file_path, "r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line_number < start_line:
                    continue
                if line_number > end_line or len(lines) >= max_lines:
                    break
                lines.append(line.rstrip("\n").strip())
    except OSError:
        return ""
    return " ".join(part for part in lines if part)


def _source_text_is_more_auditable(raw: str, source_text: str) -> bool:
    raw_text = " ".join((raw or "").split())
    full_text = " ".join((source_text or "").split())
    if not raw_text or not full_text or raw_text == full_text:
        return False
    raw_lower = raw_text.lower()
    full_lower = full_text.lower()
    if raw_lower in {"attribute", "attribute()", "<dataflow_node>", "dataflow_node", "name", "value", "call"}:
        return True
    if "def " in full_text and raw_text in full_text and "(" in full_text:
        return True
    if _is_simple_identifier(raw_text) and any(token in full_text for token in ("=", "(", "[", ".")):
        return True
    if not any(token in raw_text for token in ("(", "=", ".")) and any(
        token in full_lower
        for token in (
            "class.forname",
            "eval(",
            "exec(",
            "execute(",
            "fileoutputstream",
            "new socket",
            "newinstance",
            "pickle.loads",
            "popen(",
            ".get(",
            ".post(",
            ".delete(",
            "subprocess.",
        )
    ):
        return True
    return False


def _normalized_contains(text: str, fragment: str) -> bool:
    haystack = " ".join((text or "").split())
    needle = " ".join((fragment or "").split())
    return bool(needle and needle in haystack)


def _source_text_has_initial_handoff(source_text: str) -> bool:
    lower = (source_text or "").lower()
    return any(token in lower for token in ("return ", " = ", ".get(", ".post(", ".send", ".save", ".import", ".invite", ".set"))


def _is_simple_identifier(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""))


def _line_signature(
    graph: ProgramFactGraph,
    node_ids: list[str],
) -> tuple[tuple[str, int], ...]:
    signature: list[tuple[str, int]] = []
    for node_id in node_ids:
        node = graph.nodes.get(node_id)
        span = node.source_span if node is not None else None
        if span is not None:
            signature.append((span.file_path, span.start_line))
    return tuple(dict.fromkeys(signature))


def _dedupe_preserving_order(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        _append_once(result, item)
    return result


def _append_once(items: list[str], item: str) -> None:
    if item not in items:
        items.append(item)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
