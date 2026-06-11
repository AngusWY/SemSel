from __future__ import annotations

import re

from core.phase1_pfg_extraction.pfg import (
    ProgramEdge,
    ProgramEdgeKind,
    ProgramFactGraph,
    ProgramNode,
    ProgramNodeKind,
    Provenance,
    SemanticFact,
    SemanticFactKind,
    SemanticUnit,
    SemanticUnitKind,
    SourceSpan,
)
from core.phase1_pfg_extraction.pfg.raw_graph import Edge, EdgeType, Location, Node, NodeType, RawProgramGraph

from core.frontend.base import UnsupportedFactError, UnsupportedLanguageError
from core.frontend.common.static_admission import static_admission_properties


class ProgramFactGraphNormalizer:
    frontend_name = "codeql_csv"
    supported_languages = {"python"}

    def normalize(self, graph: RawProgramGraph, *, language: str) -> ProgramFactGraph:
        normalized_language = (language or "").strip().lower()
        if not normalized_language:
            raise UnsupportedLanguageError(
                f"{self.frontend_name} normalization requires an explicit language"
            )
        if normalized_language not in self.supported_languages:
            raise UnsupportedLanguageError(
                f"{self.frontend_name} normalization does not support language '{normalized_language}'"
            )

        pfg = ProgramFactGraph(language=normalized_language, frontend=self.frontend_name)
        for node_id, node in graph.nodes.items():
            pfg.add_node(
                self._normalize_node(node, language=normalized_language),
                source=node_id in graph.sources,
                sink=node_id in graph.sinks,
            )
        for index, edge in enumerate(graph.edges):
            pfg.add_edge(
                self._normalize_edge(edge, index=index, language=normalized_language)
            )
        _add_semantic_facts(pfg)
        pfg.metadata.update(
            {
                **dict(graph.metadata),
                "source_groups": dict(graph.source_groups),
                "sink_groups": dict(graph.sink_groups),
                "breakpoints": list(graph.breakpoints),
            }
        )
        return pfg

    def _normalize_node(self, node: Node, *, language: str) -> ProgramNode:
        kind = _node_kind(node)
        if kind is None:
            raise UnsupportedFactError(
                f"{self.frontend_name} node type '{node.type.value}' is unsupported"
            )
        properties = {
            "scope_name": node.scope_name or "",
            "scope_start_line": node.scope_start_line,
            "context_snippet": node.context_snippet or "",
            "frontend_node_id": node.id,
            "assignment_target": node.label if _is_call_result_node(node) else "",
            "breakpoint_kind": node.breakpoint_kind.value if node.breakpoint_kind else "",
        }
        properties.update(_semantic_properties(node, kind=kind))
        return ProgramNode(
            id=node.id,
            kind=kind,
            label=node.label,
            language=language,
            frontend=self.frontend_name,
            source_span=_span_from_location(node.location),
            confidence=_node_confidence(node),
            provenance=[
                Provenance(
                    frontend=self.frontend_name,
                    language=language,
                    raw_ids=[node.id],
                    details={
                        "node_type": node.type.value,
                        "breakpoint_kind": node.breakpoint_kind.value if node.breakpoint_kind else "",
                    },
                )
            ],
            properties=properties,
        )

    def _normalize_edge(self, edge: Edge, *, index: int, language: str) -> ProgramEdge:
        kind = _EDGE_KIND_MAP.get(edge.type)
        if kind is None:
            raise UnsupportedFactError(
                f"{self.frontend_name} edge type '{edge.type.value}' is unsupported"
            )
        edge_id = f"{self.frontend_name}:edge:{index}:{edge.source_id}->{edge.target_id}:{edge.type.value}"
        properties = {"is_virtual": edge.is_virtual, **edge.properties}
        properties.update(static_admission_properties(edge))
        return ProgramEdge(
            id=edge_id,
            source_id=edge.source_id,
            target_id=edge.target_id,
            kind=kind,
            language=language,
            frontend=self.frontend_name,
            confidence=max(0.0, min(1.0, edge.weight)),
            provenance=[
                Provenance(
                    frontend=self.frontend_name,
                    language=language,
                    raw_ids=[edge_id],
                    details={"edge_type": edge.type.value},
                )
            ],
            properties=properties,
        )


def _span_from_location(location: Location | None) -> SourceSpan | None:
    if location is None:
        return None
    return SourceSpan(
        file_path=location.file_path,
        start_line=location.start_line,
        end_line=location.end_line,
        start_column=location.start_column,
        end_column=location.end_column,
    )


def _node_confidence(node: Node) -> float:
    if node.type == NodeType.BREAKPOINT:
        return 0.45
    if node.breakpoint_kind is not None:
        return 0.55
    return 1.0


def _node_kind(node: Node) -> ProgramNodeKind | None:
    if _is_call_result_node(node):
        return ProgramNodeKind.RETURN
    return _NODE_KIND_MAP.get(node.type)


def _is_call_result_node(node: Node) -> bool:
    return node.type == NodeType.PROPAGATION and node.id.startswith("prop_call_")


_NODE_KIND_MAP = {
    NodeType.SOURCE: ProgramNodeKind.VALUE,
    NodeType.SINK: ProgramNodeKind.CALLSITE,
    NodeType.METHOD: ProgramNodeKind.METHOD,
    NodeType.PARAMETER: ProgramNodeKind.PARAMETER,
    NodeType.CALL_SITE: ProgramNodeKind.CALLSITE,
    NodeType.PROPAGATION: ProgramNodeKind.VALUE,
    NodeType.BREAKPOINT: ProgramNodeKind.CALLSITE,
}

_EDGE_KIND_MAP = {
    EdgeType.DATA_FLOW: ProgramEdgeKind.DATAFLOW,
    EdgeType.CALL: ProgramEdgeKind.CALLS,
}


def _semantic_properties(node: Node, *, kind: ProgramNodeKind) -> dict[str, object]:
    snippet = node.context_snippet or ""
    props: dict[str, object] = {}
    span_text = _node_span_text(node)
    if span_text:
        props["span_text"] = span_text
    identifier_tokens = set(_split_identifier_like(span_text or node.label or ""))
    if identifier_tokens:
        props["identifier_tokens"] = sorted(identifier_tokens)
    context_tokens = set(_split_identifier_like(" ".join([snippet, node.label or ""])))
    if context_tokens:
        props["context_identifier_tokens"] = sorted(context_tokens)
    declaration_name = _declaration_name_from_text(snippet)
    if declaration_name:
        props["declaration_name"] = declaration_name
    parameter = _parameter_properties_for_span(
        snippet,
        start_column=node.location.start_column if node.location else None,
        end_column=node.location.end_column if node.location else None,
        span_text=span_text,
        label=node.label or "",
    )
    if parameter:
        props.update(parameter)
    call_name = _call_name_for_node(node, kind=kind)
    if call_name:
        props["call_name"] = call_name
    domain = _domain_properties_for_text(
        node.label or "",
        snippet,
        span_text,
        kind=kind,
        call_name=call_name,
    )
    if domain:
        props.update(domain)
    assignment = _assignment_properties_for_node(node)
    if assignment:
        props.update(assignment)
    argument = _call_argument_properties_for_node(node)
    if argument:
        props.update(argument)
    carrier = _carrier_endpoint_for_node(node, kind=kind)
    if carrier:
        props.update(carrier)
    dispatch = _dispatch_properties_for_node(node)
    if dispatch:
        props.update(dispatch)
    iteration = _iteration_properties_for_node(node, kind=kind)
    if iteration:
        props.update(iteration)
    guard = _guard_properties_for_node(node, kind=kind)
    if guard:
        props.update(guard)
    input_config = _input_config_properties_for_text(
        node.label or "",
        snippet,
        span_text,
        kind=kind,
    )
    if input_config:
        props.update(input_config)
    value_categories = set(_value_categories_for_node(node))
    value_categories.update(str(item) for item in props.get("value_categories", []))
    if value_categories:
        props["value_categories"] = sorted(value_categories)
    return props


def _call_name_for_node(node: Node, *, kind: ProgramNodeKind) -> str:
    snippet = node.context_snippet or ""
    if kind == ProgramNodeKind.CALLSITE and node.label and node.label != "Attribute":
        return node.label.lower()
    span_text = _node_span_text(node)
    match = _CALL_NAME_RE.search(span_text)
    if match is None:
        match = _CALL_NAME_RE.search(snippet)
    return match.group(1).lower() if match else ""


def _carrier_endpoint_for_node(node: Node, *, kind: ProgramNodeKind) -> dict[str, object]:
    snippet = node.context_snippet or ""
    if not snippet:
        return {}
    channels: set[str] = set()
    role = ""
    for method_name, method_role in (
        ("send", "send"),
        ("recv", "receive"),
        ("store", "store"),
        ("load", "load"),
    ):
        channels = _carrier_channels(snippet, method_name)
        if channels:
            role = method_role
            break
    if not channels:
        return {}
    props: dict[str, object] = {
        "carrier_channel": sorted(channels)[0],
    }
    span_text = _node_span_text(node)
    if kind == ProgramNodeKind.CALLSITE:
        props["semantic_role"] = "carrier_endpoint"
        props["carrier_role"] = role
    elif role == "send" and span_text and _span_is_call_argument(node, snippet):
        props["semantic_role"] = "carrier_payload"
        props["carrier_role"] = "payload"
        props["value_categories"] = sorted(_value_categories_for_text(span_text) | {"carrier_payload"})
    elif role == "receive" and kind == ProgramNodeKind.RETURN:
        props["semantic_role"] = "carrier_payload"
        props["carrier_role"] = "received_payload"
        props["value_categories"] = sorted(_value_categories_for_text(span_text or snippet) | {"carrier_payload"})
    return props


def _dispatch_properties_for_node(node: Node) -> dict[str, object]:
    if node.breakpoint_kind is None or node.breakpoint_kind.value != "dynamic_dispatch":
        return {}
    key = _call_name_for_node(node, kind=ProgramNodeKind.CALLSITE) or _node_span_text(node) or node.label
    dispatch_key = str(key or "").strip().lower()
    if not dispatch_key:
        return {"dispatch_role": "dispatch"}
    return {
        "dispatch_role": "dispatch",
        "dispatch_key": dispatch_key,
    }


def _iteration_properties_for_node(node: Node, *, kind: ProgramNodeKind) -> dict[str, object]:
    snippet = node.context_snippet or ""
    bounds = _iteration_clause_bounds(snippet)
    if bounds is None or node.location is None:
        return {}
    variable_start, in_start = bounds
    start = node.location.start_column or 0
    end = node.location.end_column or 0
    if start >= variable_start and end < in_start and kind in {
        ProgramNodeKind.VALUE,
        ProgramNodeKind.FIELD,
        ProgramNodeKind.PARAMETER,
    }:
        tokens = _split_identifier_like(_node_span_text(node))
        return {
            "semantic_role": "iteration_variable",
            "iteration_role": "variable",
            "iteration_variables": tokens,
        }
    if start > in_start and kind in {ProgramNodeKind.VALUE, ProgramNodeKind.FIELD, ProgramNodeKind.CALLSITE}:
        return {
            "semantic_role": "iteration_iterable",
            "iteration_role": "iterable",
        }
    return {}


def _value_categories_for_node(node: Node) -> set[str]:
    return _value_categories_for_text(" ".join([node.label or "", node.context_snippet or "", _node_span_text(node)]))


def _guard_properties_for_node(node: Node, *, kind: ProgramNodeKind) -> dict[str, object]:
    if kind not in {ProgramNodeKind.VALUE, ProgramNodeKind.PARAMETER, ProgramNodeKind.CALLSITE}:
        return {}
    snippet = node.context_snippet or ""
    if not snippet:
        return {}
    match = _GUARD_RE.search(snippet)
    if match is None:
        return {}
    guard_kind = match.group(1).lower()
    condition_text = match.group(2)
    span_tokens = set(_split_identifier_like(_node_span_text(node)))
    condition_tokens = set(_split_identifier_like(condition_text))
    if span_tokens and condition_tokens and span_tokens.isdisjoint(condition_tokens):
        return {}
    return {
        "semantic_role": "guard_condition",
        "guard_kind": guard_kind,
        "guard_variables": sorted(condition_tokens),
    }


def _value_categories_for_text(text: str) -> set[str]:
    tokens = _expanded_token_set(text)
    categories: set[str] = set()
    if tokens & {"serialized", "serialized_obj", "pickle", "payload", "bytes", "buffer", "buf"}:
        categories.add("serialized_value")
    if tokens & {"code", "tmp_code", "exec", "eval"}:
        categories.add("code_value")
    if tokens & {"template", "render"}:
        categories.add("template_value")
    if tokens & {"mapping", "map", "dict"}:
        categories.add("mapping_like_container")
    if tokens & {"request", "response", "prompt", "input"}:
        categories.add("external_input_value")
    if tokens & {
        "request",
        "params",
        "param",
        "query",
        "body",
        "form",
        "payload",
        "input",
        "node_input",
        "upload",
        "uploaded",
        "file",
        "json",
    }:
        categories.add("request_payload")
    if tokens & {
        "config",
        "configs",
        "setting",
        "settings",
        "option",
        "options",
        "kwargs",
        "execute",
        "executor",
        "invoke",
        "dispatch",
        "workflow",
        "tool",
        "model",
    }:
        categories.add("execution_config")
    if tokens & _PERSISTENT_STATE_TOKENS:
        categories.add("persistent_state")
    if tokens & _ARTIFACT_CONTENT_TOKENS:
        categories.add("artifact_content")
    return categories


def _input_config_properties_for_text(
    label: str,
    snippet: str,
    span_text: str,
    *,
    kind: ProgramNodeKind,
) -> dict[str, object]:
    text = " ".join([label, snippet, span_text])
    categories = _value_categories_for_text(text)
    tokens = set(_split_identifier_like(span_text or label or snippet))
    context_tokens = set(_split_identifier_like(snippet))
    props: dict[str, object] = {}
    if kind == ProgramNodeKind.PARAMETER and categories & {"request_payload", "external_input_value"}:
        props["input_role"] = "input"
        props["input_tokens"] = sorted(tokens or context_tokens)
        props["value_categories"] = sorted(categories)
    if categories & {"execution_config"}:
        props["config_tokens"] = sorted(tokens | _call_argument_tokens_from_text(snippet))
        props["value_categories"] = sorted(categories | set(props.get("value_categories", [])))
    return props


def _ordinary_flow_properties_for_text(
    label: str,
    snippet: str,
    span_text: str,
    *,
    kind: ProgramNodeKind,
) -> dict[str, object]:
    text = " ".join([label, snippet, span_text])
    tokens = set(_split_identifier_like(span_text or label or snippet))
    context_tokens = _expanded_token_set(text)
    props: dict[str, object] = {}
    flow_roles: set[str] = set()
    resource_tokens: set[str] = set()
    resource_like_span = _resource_like_identifier_tokens(tokens)
    if context_tokens & _RESOURCE_HINT_TOKENS or resource_like_span:
        resource_tokens.update(tokens or context_tokens)
        if kind in {ProgramNodeKind.VALUE, ProgramNodeKind.PARAMETER, ProgramNodeKind.FIELD}:
            flow_roles.add("resource_identifier")
            flow_roles.add("resource_name")
        if context_tokens & {"path", "filepath", "filename", "file", "url", "uri"}:
            flow_roles.add("path_input")
    if kind == ProgramNodeKind.PARAMETER and tokens:
        flow_roles.add("parameter")
        if context_tokens & {"input", "body", "request", "payload", "data", "url", "path", "file", "name"}:
            flow_roles.add("input")
    if kind == ProgramNodeKind.CALLSITE:
        if context_tokens & {"get_path", "resolve", "join", "abspath", "path"}:
            flow_roles.add("path_derivation")
            resource_tokens.update(tokens or _call_argument_tokens_from_text(snippet))
        if context_tokens & {"get", "post", "request", "delete", "unlink", "open", "load"}:
            flow_roles.add("method_call")
            flow_roles.add("use")
    if flow_roles:
        props["flow_roles"] = sorted(flow_roles)
    if resource_tokens:
        props["resource_tokens"] = sorted(resource_tokens)
        props["path_tokens"] = sorted(resource_tokens)
    return props


def _resource_like_identifier_tokens(tokens: set[str]) -> bool:
    if not tokens:
        return False
    joined = "_".join(sorted(tokens))
    return bool(
        tokens & {"url", "uri", "path", "filepath", "filename", "file", "model"}
        or joined.endswith("_url")
        or joined.endswith("_uri")
        or joined.endswith("_path")
        or joined.endswith("_file")
        or joined.endswith("_name")
    )


def _domain_properties_for_text(
    label: str,
    snippet: str,
    span_text: str,
    *,
    kind: ProgramNodeKind,
    call_name: str,
) -> dict[str, object]:
    text = " ".join([label, snippet, span_text, call_name])
    tokens = set(_split_identifier_like(span_text or label or snippet))
    context_tokens = _expanded_token_set(text)
    props: dict[str, object] = {}
    if context_tokens & _RESOURCE_HINT_TOKENS:
        props["resource_tokens"] = sorted(tokens or context_tokens)
        props["value_categories"] = sorted({"resource_value"})
        if kind == ProgramNodeKind.RETURN and context_tokens & _RESOURCE_PRODUCER_TOKENS:
            props["resource_role"] = "resolved_resource"
    if context_tokens & _TEMPLATE_HINT_TOKENS:
        props["template_tokens"] = sorted(tokens or context_tokens)
        props["value_categories"] = sorted(set(props.get("value_categories", [])) | {"template_value"})
        if kind == ProgramNodeKind.CALLSITE and context_tokens & {"compile", "render"}:
            props["template_role"] = "render"
    return props


def _assignment_properties_for_node(node: Node) -> dict[str, object]:
    if node.location is None:
        return {}
    snippet = node.context_snippet or ""
    operator_column = _assignment_operator_column(snippet)
    if operator_column is None:
        return {}
    props: dict[str, object] = {"assignment_operator_column": operator_column}
    start = node.location.start_column or 0
    end = node.location.end_column or 0
    if end and end < operator_column:
        side = "lhs"
    elif start and start > operator_column:
        side = "rhs"
    else:
        side = "expression"
    props["assignment_side"] = side
    span_text = _node_span_text(node)
    span_fields = _dotted_field_names(span_text)
    if span_fields:
        props["field_accesses"] = span_fields
    left_fields = _dotted_field_names(snippet[: operator_column - 1])
    right_fields = _dotted_field_names(snippet[operator_column:])
    if left_fields:
        props["assignment_lhs_fields"] = left_fields
    if right_fields:
        props["assignment_rhs_fields"] = right_fields
    if side == "lhs":
        lhs_tokens = _split_identifier_like(span_text)
        if lhs_tokens:
            props["assignment_lhs_tokens"] = lhs_tokens
    elif side == "rhs":
        rhs_tokens = _split_identifier_like(span_text)
        if rhs_tokens:
            props["assignment_rhs_tokens"] = rhs_tokens
    return props


def _call_argument_properties_for_node(node: Node) -> dict[str, object]:
    if node.type not in {NodeType.SOURCE, NodeType.PARAMETER, NodeType.PROPAGATION}:
        return {}
    if node.location is None:
        return {}
    snippet = node.context_snippet or ""
    start = node.location.start_column
    end = node.location.end_column
    if not snippet or start is None or end is None:
        return {}
    if _DECLARATION_NAME_RE.search(snippet):
        return {}
    return _call_argument_properties_for_span(
        snippet,
        start_column=start,
        end_column=end,
        span_text=_node_span_text(node),
        label=node.label or "",
    )


def _node_span_text(node: Node) -> str:
    if node.location is None:
        return ""
    snippet = node.context_snippet or ""
    start = node.location.start_column
    end = node.location.end_column
    if not snippet or start is None or end is None or start <= 0 or end < start:
        return node.label or ""
    return snippet[start - 1:end]


def _span_is_call_argument(node: Node, snippet: str) -> bool:
    if node.location is None or node.location.start_column is None:
        return False
    call_match = re.search(r"\.\s*(?:send|recv)\s*\(", snippet)
    if call_match is None:
        return False
    return node.location.start_column > call_match.end()


def _assignment_operator_column(text: str) -> int | None:
    for index, char in enumerate(text):
        if char != "=":
            continue
        previous_char = text[index - 1] if index > 0 else ""
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if previous_char in {"!", "<", ">", "="} or next_char == "=":
            continue
        return index + 1
    return None


def _dotted_field_names(text: str) -> list[str]:
    return [
        match.group(2).lower()
        for match in _DOTTED_ACCESS_RE.finditer(text)
    ]


def _carrier_channels(snippet: str, method_name: str) -> set[str]:
    pattern = {
        "send": _CARRIER_SEND_RE,
        "recv": _CARRIER_RECV_RE,
        "store": _CARRIER_STORE_RE,
        "load": _CARRIER_LOAD_RE,
    }[method_name]
    return {
        re.sub(r"\s+", "", match.group(1).lower())
        for match in pattern.finditer(snippet)
    }


def _iteration_clause_bounds(snippet: str) -> tuple[int, int] | None:
    match = re.search(r"\bfor\s+(.+?)\s+(?:in|of)\s+", snippet)
    if match is None:
        return None
    return match.start(1) + 1, match.end(1) + 1


def _declaration_name_from_text(text: str) -> str:
    match = _DECLARATION_NAME_RE.search(text)
    return match.group(1).lower() if match else ""


def _split_identifier_like(text: str) -> list[str]:
    current: list[str] = []
    parts: list[str] = []
    for char in text.lower():
        if char.isalnum() or char == "_":
            current.append(char)
            continue
        if current:
            parts.append("".join(current))
            current = []
    if current:
        parts.append("".join(current))
    return parts


def _expanded_token_set(text: str) -> set[str]:
    tokens = set(_split_identifier_like(text))
    expanded = set(tokens)
    for token in tokens:
        expanded.update(part for part in token.split("_") if part)
    return expanded


_CALL_NAME_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_CALL_WITH_ARGS_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_DECLARATION_NAME_RE = re.compile(r"\b(?:def|function|fn|method)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_CARRIER_SEND_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*(?:\s*\.\s*[A-Za-z_$][A-Za-z0-9_$]*)*)\s*\.\s*send\s*\(")
_CARRIER_RECV_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*(?:\s*\.\s*[A-Za-z_$][A-Za-z0-9_$]*)*)\s*\.\s*recv\s*\(")
_CARRIER_STORE_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*(?:\s*\.\s*[A-Za-z_$][A-Za-z0-9_$]*)*)\s*\.\s*(?:store|register|save|set)\s*\(")
_CARRIER_LOAD_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*(?:\s*\.\s*[A-Za-z_$][A-Za-z0-9_$]*)*)\s*\.\s*(?:load|lookup|get|read|retrieve)\s*\(")
_DOTTED_ACCESS_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\b")
_GUARD_RE = re.compile(r"\b(if|while|assert)\b\s+(.+?)(?::|$)")
_RESOURCE_HINT_TOKENS = {
    "asset",
    "blob",
    "dir",
    "directory",
    "file",
    "filename",
    "filepath",
    "model",
    "path",
    "resource",
    "uri",
    "url",
}
_RESOURCE_PRODUCER_TOKENS = {
    "build",
    "fetch",
    "find",
    "get",
    "load",
    "open",
    "read",
    "resolve",
    "resolved",
}
_TEMPLATE_HINT_TOKENS = {
    "jinja",
    "render",
    "template",
    "view",
}
_PERSISTENT_STATE_TOKENS = {
    "collection",
    "database",
    "db",
    "deleteone",
    "deletemany",
    "findone",
    "findmany",
    "insertone",
    "mongodb",
    "mysql",
    "postgres",
    "query",
    "sqlite",
    "table",
    "updatemany",
}
_ARTIFACT_CONTENT_TOKENS = {
    "artifact",
    "checkpoint",
    "gguf",
    "metadata",
    "metadata_file",
    "modelcard",
    "safetensors",
    "yaml",
    "yml",
}


def _add_semantic_facts(graph: ProgramFactGraph) -> None:
    for node in graph.nodes.values():
        props = {**_semantic_properties_for_program_node(node), **node.properties}
        provenance = [
            Provenance(
                frontend=graph.frontend,
                language=graph.language,
                raw_ids=[node.id],
                extractor=f"{graph.frontend}_semantic_fact_extractor",
            )
        ]
        identifier_tokens = _property_list(props, "identifier_tokens")
        context_identifier_tokens = _property_list(props, "context_identifier_tokens")
        parameter_tokens = _property_list(props, "parameter_tokens")
        exact_identifier_tokens = set(identifier_tokens)
        if node.kind == ProgramNodeKind.PARAMETER:
            label_tokens = set(_split_identifier_like(node.label or ""))
            exact_identifier_tokens = parameter_tokens or label_tokens or exact_identifier_tokens
        if (identifier_tokens or context_identifier_tokens) and _should_emit_identifier_fact(node, props):
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:identifier:{node.id}",
                    kind=SemanticFactKind.IDENTIFIER,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "role": _identifier_role(node, props, graph),
                        "tokens": sorted(exact_identifier_tokens),
                        "context_tokens": sorted(context_identifier_tokens),
                        "declaration_name": props.get("declaration_name", ""),
                        "call_name": props.get("call_name", ""),
                        "resource_tokens": sorted(_property_list(props, "resource_tokens")),
                        "flow_roles": sorted(_property_list(props, "flow_roles")),
                    },
                )
            )
        assignment_side = str(props.get("assignment_side") or "").strip()
        assignment_target = str(props.get("assignment_target") or "").strip()
        if assignment_side or assignment_target:
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:assignment:{node.id}",
                    kind=SemanticFactKind.ASSIGNMENT,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "side": assignment_side,
                        "target": assignment_target,
                        "operator_column": props.get("assignment_operator_column"),
                        "lhs_tokens": sorted(_property_list(props, "assignment_lhs_tokens")),
                        "rhs_tokens": sorted(_property_list(props, "assignment_rhs_tokens")),
                        "lhs_fields": sorted(_property_list(props, "assignment_lhs_fields")),
                        "rhs_fields": sorted(_property_list(props, "assignment_rhs_fields")),
                    },
                )
            )
        call_name = str(props.get("call_name") or "").strip()
        argument_role = str(props.get("argument_role") or "").strip()
        dispatch_role = str(props.get("dispatch_role") or "").strip()
        result_tokens = _result_tokens_for_node(node, props)
        argument_tokens = _property_list(props, "argument_tokens")
        argument_details = _call_argument_details_from_text(str(props.get("context_snippet") or ""))
        if not argument_tokens:
            argument_tokens = {
                token
                for argument in argument_details
                for token in argument.get("tokens", [])
            } or _call_argument_tokens_from_text(str(props.get("context_snippet") or ""))
        call_role = dispatch_role
        if not call_role and result_tokens and node.kind == ProgramNodeKind.RETURN:
            call_role = "result"
        if not call_role and node.id in graph.sink_ids and node.kind == ProgramNodeKind.CALLSITE:
            call_role = "sink"
        if not call_role and argument_role:
            call_role = argument_role
        if not call_role and node.kind == ProgramNodeKind.CALLSITE:
            call_role = "callsite"
        if call_name or argument_role or dispatch_role or result_tokens or node.id in graph.sink_ids:
            call_categories = _property_list(props, "value_categories")
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:call:{node.id}",
                    kind=SemanticFactKind.CALL,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "role": call_role,
                        "call_name": call_name,
                        "containing_call_name": props.get("containing_call_name", ""),
                        "argument_name": props.get("argument_name", ""),
                        "argument_index": _optional_int(props.get("argument_index")),
                        "dispatch_key": props.get("dispatch_key", ""),
                        "arguments": argument_details,
                        "keyword_arguments": [
                            argument for argument in argument_details
                            if argument.get("name")
                        ],
                        "argument_tokens": sorted(argument_tokens),
                        "sink_argument_tokens": sorted(argument_tokens) if node.id in graph.sink_ids else [],
                        "config_tokens": sorted(_property_list(props, "config_tokens")),
                        "resource_tokens": sorted(_property_list(props, "resource_tokens")),
                        "resource_role": props.get("resource_role", ""),
                        "path_tokens": sorted(_property_list(props, "path_tokens")),
                        "flow_roles": sorted(_property_list(props, "flow_roles")),
                        "template_tokens": sorted(_property_list(props, "template_tokens")),
                        "value_categories": sorted(call_categories),
                        "result_tokens": sorted(result_tokens),
                    },
                )
            )
        declaration_name = str(props.get("declaration_name") or "").strip()
        if node.kind == ProgramNodeKind.PARAMETER:
            parameter_categories = _property_list(props, "value_categories")
            parameter_name = str(props.get("parameter_name") or "").strip()
            parameter_index = _optional_int(props.get("parameter_index"))
            label_tokens = set(_split_identifier_like(node.label or ""))
            exact_parameter_tokens = parameter_tokens or label_tokens or identifier_tokens
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:parameter:{node.id}",
                    kind=SemanticFactKind.PARAMETER,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "role": props.get("input_role", ""),
                        "declaration_name": declaration_name,
                        "parameter_name": parameter_name,
                        "parameter_index": parameter_index,
                        "parameter_tokens": sorted(exact_parameter_tokens),
                        "tokens": sorted(exact_parameter_tokens),
                        "input_tokens": sorted(_property_list(props, "input_tokens")),
                        "resource_tokens": sorted(_property_list(props, "resource_tokens")),
                        "flow_roles": sorted(_property_list(props, "flow_roles")),
                        "value_categories": sorted(parameter_categories),
                    },
                )
            )
        field_accesses = (
            _property_list(props, "field_accesses")
            | _property_list(props, "assignment_lhs_fields")
            | _property_list(props, "assignment_rhs_fields")
        )
        if field_accesses:
            lhs_fields = _property_list(props, "assignment_lhs_fields")
            rhs_fields = _property_list(props, "assignment_rhs_fields")
            if not rhs_fields and assignment_side == "rhs" and not lhs_fields:
                rhs_fields = set(field_accesses)
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:field:{node.id}",
                    kind=SemanticFactKind.FIELD_ACCESS,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "fields": sorted(field_accesses),
                        "side": assignment_side,
                        "lhs_fields": sorted(lhs_fields),
                        "rhs_fields": sorted(rhs_fields),
                    },
                )
            )
        iteration_role = str(props.get("iteration_role") or "").strip()
        if iteration_role:
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:iteration:{node.id}",
                    kind=SemanticFactKind.ITERATION,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "role": iteration_role,
                        "variables": sorted(_property_list(props, "iteration_variables")),
                        "resource_tokens": sorted(_property_list(props, "resource_tokens")),
                        "flow_roles": sorted(_property_list(props, "flow_roles")),
                    },
                )
            )
        carrier_role = str(props.get("carrier_role") or "").strip()
        carrier_channel = str(props.get("carrier_channel") or "").strip()
        if carrier_role and carrier_channel:
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:carrier:{node.id}",
                    kind=SemanticFactKind.CARRIER,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={"role": carrier_role, "channel": carrier_channel},
                )
            )
        categories = _property_list(props, "value_categories")
        if "template_value" in categories:
            template_role = str(props.get("template_role") or "").strip() or "template_value"
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:template:{node.id}",
                    kind=SemanticFactKind.TEMPLATE,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "role": template_role,
                        "template_tokens": sorted(_property_list(props, "template_tokens")),
                    },
                )
            )
        if "serialized_value" in categories or "code_value" in categories:
            input_tokens = (
                _property_list(props, "identifier_tokens")
                | _property_list(props, "argument_tokens")
                | _call_argument_tokens_from_text(str(props.get("context_snippet") or ""))
            )
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:deserialization:{node.id}",
                    kind=SemanticFactKind.DESERIALIZATION,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "categories": sorted(categories),
                        "input_tokens": sorted(input_tokens),
                        "config_tokens": sorted(_property_list(props, "config_tokens")),
                    },
                )
            )
        guard_kind = str(props.get("guard_kind") or "").strip()
        if guard_kind:
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:guard:{node.id}",
                    kind=SemanticFactKind.GUARD,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "kind": guard_kind,
                        "variables": sorted(_property_list(props, "guard_variables")),
                    },
                )
            )
        breakpoint_kind = str(props.get("breakpoint_kind") or "").strip()
        if breakpoint_kind or node.confidence < 1.0:
            graph.add_semantic_fact(
                _semantic_fact(
                    id=f"sf:diagnostic:{node.id}",
                    kind=SemanticFactKind.DIAGNOSTIC,
                    node_ids=[node.id],
                    language=node.language,
                    frontend=node.frontend,
                    source_span=node.source_span,
                    confidence=node.confidence,
                    provenance=provenance,
                    properties={
                        "reason": "frontend_uncertainty",
                        "breakpoint_kind": breakpoint_kind,
                    },
                )
            )
    _update_semantic_fact_summary(graph)
    _add_semantic_units(graph)


def _semantic_fact(**kwargs: object) -> SemanticFact:
    return SemanticFact.model_construct(**kwargs)


def _update_semantic_fact_summary(graph: ProgramFactGraph) -> None:
    counts = {kind.value: 0 for kind in SemanticFactKind}
    facts_by_node: dict[str, int] = {node_id: 0 for node_id in graph.nodes}
    for fact in graph.semantic_facts.values():
        counts[fact.kind.value] = counts.get(fact.kind.value, 0) + 1
        for node_id in fact.node_ids:
            if node_id in facts_by_node:
                facts_by_node[node_id] += 1
    missing_node_ids = sorted(
        node_id for node_id, count in facts_by_node.items()
        if count == 0 and graph.nodes[node_id].kind in {
            ProgramNodeKind.VALUE,
            ProgramNodeKind.RETURN,
            ProgramNodeKind.PARAMETER,
            ProgramNodeKind.CALLSITE,
        }
    )
    missing_anchor_ids = [
        node_id for node_id in [*graph.source_ids, *graph.sink_ids]
        if facts_by_node.get(node_id, 0) == 0
    ]
    diagnostics = []
    if missing_anchor_ids:
        diagnostics.append("phase1_missing_semantic_fact")
    graph.metadata["phase1_semantic_fact_summary"] = {
        "supported_fact_kinds": [kind.value for kind in SemanticFactKind],
        "emitted_fact_counts": counts,
        "missing_semantic_fact_node_count": len(missing_node_ids),
        "missing_semantic_fact_node_ids": missing_node_ids[:50],
        "missing_anchor_semantic_fact_ids": missing_anchor_ids,
        "diagnostics": diagnostics,
    }


def _add_semantic_units(graph: ProgramFactGraph) -> None:
    graph.semantic_units.clear()
    for fact in graph.semantic_facts.values():
        for unit in _semantic_units_for_fact(graph, fact):
            graph.semantic_units[unit.id] = unit.model_dump(mode="json")


def _semantic_units_for_fact(graph: ProgramFactGraph, fact: SemanticFact) -> list[SemanticUnit]:
    node_id = fact.node_ids[0] if fact.node_ids else ""
    if not node_id:
        return []
    node = graph.nodes.get(node_id)
    source_span = fact.source_span or (node.source_span if node is not None else None)
    common = {
        "node_ids": list(fact.node_ids),
        "semantic_fact_ids": [fact.id],
        "language": fact.language,
        "frontend": fact.frontend,
        "source_span": source_span,
        "provenance": fact.provenance,
    }
    props = fact.properties
    units: list[SemanticUnit] = []
    if fact.kind == SemanticFactKind.PARAMETER:
        tokens = sorted(_property_list(props, "parameter_tokens") or _property_list(props, "tokens"))
        parameter_name = str(props.get("parameter_name") or "").strip()
        parameter_index = _optional_int(props.get("parameter_index"))
        units.append(
            _semantic_unit(
                node_id=node_id,
                kind=SemanticUnitKind.PARAMETER,
                stable_key=_unit_stable_key("parameter", props.get("declaration_name", ""), parameter_name, parameter_index, tokens),
                tokens=tokens,
                properties={
                    "parameter_name": parameter_name,
                    "parameter_index": parameter_index,
                    "declaration_name": props.get("declaration_name", ""),
                },
                **common,
            )
        )
    if fact.kind == SemanticFactKind.CALL:
        argument_tokens = sorted(_property_list(props, "argument_tokens"))
        argument_name = str(props.get("argument_name") or "").strip()
        argument_index = _optional_int(props.get("argument_index"))
        if argument_tokens or argument_name or argument_index is not None:
            units.append(
                _semantic_unit(
                    node_id=node_id,
                    kind=SemanticUnitKind.ARGUMENT,
                    stable_key=_unit_stable_key("argument", props.get("call_name", ""), argument_name, argument_index, argument_tokens),
                    tokens=argument_tokens,
                    properties={
                        "argument_name": argument_name,
                        "argument_index": argument_index,
                        "call_name": props.get("call_name", ""),
                    },
                    **common,
                )
            )
        result_tokens = sorted(_property_list(props, "result_tokens"))
        if result_tokens or str(props.get("role") or "") == "result":
            units.append(
                _semantic_unit(
                    node_id=node_id,
                    kind=SemanticUnitKind.CALL_RESULT,
                    stable_key=_unit_stable_key("call_result", props.get("call_name", ""), "", None, result_tokens),
                    tokens=result_tokens,
                    properties={"call_name": props.get("call_name", "")},
                    **common,
                )
            )
        units.extend(
            _domain_units_for_tokens(
                node_id=node_id,
                fact=fact,
                common=common,
                props=props,
                key="resource_tokens",
                kind=SemanticUnitKind.RESOURCE,
                prefix="resource",
            )
        )
        units.extend(
            _domain_units_for_tokens(
                node_id=node_id,
                fact=fact,
                common=common,
                props=props,
                key="template_tokens",
                kind=SemanticUnitKind.TEMPLATE,
                prefix="template",
            )
        )
        units.extend(
            _domain_units_for_tokens(
                node_id=node_id,
                fact=fact,
                common=common,
                props=props,
                key="config_tokens",
                kind=SemanticUnitKind.CONFIG,
                prefix="config",
            )
        )
    if fact.kind == SemanticFactKind.FIELD_ACCESS:
        for field_name in sorted(_property_list(props, "fields")):
            units.append(
                _semantic_unit(
                    node_id=node_id,
                    kind=SemanticUnitKind.STATE_SLOT,
                    stable_key=f"state_slot:{field_name}",
                    tokens=[field_name],
                    properties={"field": field_name, "side": props.get("side", "")},
                    **common,
                )
            )
    if fact.kind in {SemanticFactKind.TEMPLATE, SemanticFactKind.DESERIALIZATION}:
        token_key = "template_tokens" if fact.kind == SemanticFactKind.TEMPLATE else "config_tokens"
        kind = SemanticUnitKind.TEMPLATE if fact.kind == SemanticFactKind.TEMPLATE else SemanticUnitKind.CONFIG
        prefix = "template" if fact.kind == SemanticFactKind.TEMPLATE else "config"
        units.extend(
            _domain_units_for_tokens(
                node_id=node_id,
                fact=fact,
                common=common,
                props=props,
                key=token_key,
                kind=kind,
                prefix=prefix,
            )
        )
    return units


def _semantic_unit(
    *,
    node_id: str,
    kind: SemanticUnitKind,
    stable_key: str,
    tokens: list[str],
    node_ids: list[str],
    semantic_fact_ids: list[str],
    language: str,
    frontend: str,
    source_span: SourceSpan | None,
    provenance: list[Provenance],
    properties: dict[str, object],
) -> SemanticUnit:
    return SemanticUnit(
        id=f"unit:{kind.value}:{node_id}:{_safe_unit_key(stable_key)}",
        kind=kind,
        stable_key=stable_key,
        node_ids=node_ids,
        semantic_fact_ids=semantic_fact_ids,
        tokens=tokens,
        language=language,
        frontend=frontend,
        source_span=source_span,
        provenance=provenance,
        properties=properties,
    )


def _domain_units_for_tokens(
    *,
    node_id: str,
    fact: SemanticFact,
    common: dict[str, object],
    props: dict[str, object],
    key: str,
    kind: SemanticUnitKind,
    prefix: str,
) -> list[SemanticUnit]:
    tokens = sorted(_property_list(props, key))
    if not tokens:
        return []
    return [
        _semantic_unit(
            node_id=node_id,
            kind=kind,
            stable_key=_unit_stable_key(prefix, props.get("call_name", ""), "", None, tokens),
            tokens=tokens,
            properties={
                "source_fact_kind": fact.kind.value,
                "token_key": key,
                "call_name": props.get("call_name", ""),
                "role": props.get("role", ""),
            },
            **common,
        )
    ]


def _unit_stable_key(
    prefix: str,
    owner: object,
    name: str,
    index: int | None,
    tokens: list[str],
) -> str:
    parts = [prefix]
    if str(owner or "").strip():
        parts.append(str(owner).strip().lower())
    if name:
        parts.append(name.lower())
    if index is not None:
        parts.append(f"index:{index}")
    if tokens:
        parts.append("tokens:" + ",".join(tokens))
    return ":".join(parts)


def _safe_unit_key(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.:-]+", "_", value).strip("_") or "unknown"


def _property_list(properties: dict[str, object], key: str) -> set[str]:
    values = properties.get(key, [])
    if isinstance(values, str):
        values = [values]
    return {
        str(value).strip().lower()
        for value in values
        if str(value).strip()
    }


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _call_argument_tokens_from_text(text: str) -> set[str]:
    match = _CALL_WITH_ARGS_RE.search(text)
    if match is None:
        return set()
    open_index = match.end()
    close_index = text.find(")", open_index)
    if close_index < 0:
        close_index = len(text)
    return set(_split_identifier_like(text[open_index:close_index]))


def _call_argument_details_from_text(text: str) -> list[dict[str, object]]:
    match = _CALL_WITH_ARGS_RE.search(text)
    if match is None:
        return []
    open_index = match.end()
    close_index = text.find(")", open_index)
    if close_index < 0:
        close_index = len(text)
    details: list[dict[str, object]] = []
    for index, _start, _end, segment in _argument_segments(
        text[open_index:close_index],
        base_column=open_index + 1,
    ):
        name = _argument_name_from_segment(segment)
        value_text = _argument_value_text(segment)
        tokens = _split_identifier_like(value_text or segment)
        details.append(
            {
                "index": index,
                "name": name,
                "value_text": value_text,
                "tokens": tokens,
            }
        )
    return details


def _result_tokens_for_node(node: ProgramNode, props: dict[str, object]) -> set[str]:
    tokens = set(_property_list(props, "identifier_tokens"))
    assignment_target = str(props.get("assignment_target") or "").strip()
    if assignment_target:
        tokens.update(_split_identifier_like(assignment_target))
    if node.kind != ProgramNodeKind.RETURN:
        return set()
    return {
        token for token in tokens
        if token
    }


def _should_emit_identifier_fact(node: ProgramNode, props: dict[str, object]) -> bool:
    if node.kind in {ProgramNodeKind.VALUE, ProgramNodeKind.FIELD, ProgramNodeKind.PARAMETER, ProgramNodeKind.RETURN}:
        return True
    if node.kind == ProgramNodeKind.CALLSITE and props.get("breakpoint_kind"):
        return True
    if props.get("semantic_role") in {"iteration_variable", "carrier_payload"}:
        return True
    if props.get("assignment_target") or props.get("argument_role"):
        return True
    if props.get("assignment_side") or props.get("field_accesses"):
        return True
    return False


def _identifier_role(node: ProgramNode, props: dict[str, object], graph: ProgramFactGraph) -> str:
    if node.id in graph.source_ids:
        return "input"
    semantic_role = str(props.get("semantic_role") or "").strip()
    if semantic_role == "iteration_variable":
        return "iteration_variable"
    if _property_list(props, "resource_tokens"):
        return "resource_identifier"
    return ""


def _semantic_properties_for_program_node(node: ProgramNode) -> dict[str, object]:
    snippet = str(node.properties.get("context_snippet") or "")
    props: dict[str, object] = {}
    span_text = _program_node_span_text(node)
    if span_text:
        props["span_text"] = span_text
    identifier_tokens = set(_split_identifier_like(span_text or node.label or ""))
    if identifier_tokens:
        props["identifier_tokens"] = sorted(identifier_tokens)
    context_tokens = set(_split_identifier_like(" ".join([snippet, node.label or ""])))
    if context_tokens:
        props["context_identifier_tokens"] = sorted(context_tokens)
    declaration_name = _declaration_name_from_text(snippet)
    if declaration_name:
        props["declaration_name"] = declaration_name
    parameter = _parameter_properties_for_span(
        snippet,
        start_column=node.source_span.start_column if node.source_span else None,
        end_column=node.source_span.end_column if node.source_span else None,
        span_text=span_text,
        label=node.label or "",
    )
    if parameter:
        props.update(parameter)
    call_name = _program_call_name_for_node(node)
    if call_name:
        props["call_name"] = call_name
    domain = _domain_properties_for_text(
        node.label or "",
        snippet,
        span_text,
        kind=node.kind,
        call_name=call_name,
    )
    if domain:
        props.update(domain)
    assignment = _program_assignment_properties_for_node(node)
    if assignment:
        props.update(assignment)
    argument = _program_call_argument_properties_for_node(node)
    if argument:
        props.update(argument)
    carrier = _program_carrier_endpoint_for_node(node)
    if carrier:
        props.update(carrier)
    dispatch = _program_dispatch_properties_for_node(node)
    if dispatch:
        props.update(dispatch)
    iteration = _program_iteration_properties_for_node(node)
    if iteration:
        props.update(iteration)
    guard = _program_guard_properties_for_node(node)
    if guard:
        props.update(guard)
    input_config = _input_config_properties_for_text(
        node.label or "",
        snippet,
        span_text,
        kind=node.kind,
    )
    if input_config:
        props.update(input_config)
    flow = _ordinary_flow_properties_for_text(
        node.label or "",
        snippet,
        span_text,
        kind=node.kind,
    )
    if flow:
        props.update(flow)
    value_categories = set(_value_categories_for_text(" ".join([node.label or "", snippet, span_text])))
    value_categories.update(str(item) for item in props.get("value_categories", []))
    if value_categories:
        props["value_categories"] = sorted(value_categories)
    return props


def _program_call_name_for_node(node: ProgramNode) -> str:
    snippet = str(node.properties.get("context_snippet") or "")
    if node.kind == ProgramNodeKind.CALLSITE and node.label and node.label != "Attribute":
        return node.label.lower()
    span_text = _program_node_span_text(node)
    match = _CALL_NAME_RE.search(span_text)
    if match is None:
        match = _CALL_NAME_RE.search(snippet)
    return match.group(1).lower() if match else ""


def _program_assignment_properties_for_node(node: ProgramNode) -> dict[str, object]:
    if node.source_span is None:
        return {}
    snippet = str(node.properties.get("context_snippet") or "")
    operator_column = _assignment_operator_column(snippet)
    assignment_target = str(node.properties.get("assignment_target") or "").strip()
    if operator_column is None and not assignment_target:
        return {}
    props: dict[str, object] = {}
    if operator_column is not None:
        props["assignment_operator_column"] = operator_column
        start = node.source_span.start_column or 0
        end = node.source_span.end_column or 0
        if end and end < operator_column:
            side = "lhs"
        elif start and start > operator_column:
            side = "rhs"
        else:
            side = "expression"
        props["assignment_side"] = side
        span_text = _program_node_span_text(node)
        span_fields = _dotted_field_names(span_text)
        if span_fields:
            props["field_accesses"] = span_fields
        left_fields = _dotted_field_names(snippet[: operator_column - 1])
        right_fields = _dotted_field_names(snippet[operator_column:])
        if left_fields:
            props["assignment_lhs_fields"] = left_fields
        if right_fields:
            props["assignment_rhs_fields"] = right_fields
        if side == "lhs":
            lhs_tokens = _split_identifier_like(span_text)
            if lhs_tokens:
                props["assignment_lhs_tokens"] = lhs_tokens
        elif side == "rhs":
            rhs_tokens = _split_identifier_like(span_text)
            if rhs_tokens:
                props["assignment_rhs_tokens"] = rhs_tokens
    if assignment_target:
        props["assignment_target"] = assignment_target
    return props


def _program_call_argument_properties_for_node(node: ProgramNode) -> dict[str, object]:
    if node.kind not in {ProgramNodeKind.VALUE, ProgramNodeKind.FIELD, ProgramNodeKind.PARAMETER}:
        return {}
    if node.source_span is None:
        return {}
    snippet = str(node.properties.get("context_snippet") or "")
    start = node.source_span.start_column
    end = node.source_span.end_column
    if not snippet or start is None or end is None:
        return {}
    if _DECLARATION_NAME_RE.search(snippet):
        return {}
    return _call_argument_properties_for_span(
        snippet,
        start_column=start,
        end_column=end,
        span_text=_program_node_span_text(node),
        label=node.label or "",
    )


def _program_carrier_endpoint_for_node(node: ProgramNode) -> dict[str, object]:
    snippet = str(node.properties.get("context_snippet") or "")
    if not snippet:
        return {}
    channels: set[str] = set()
    role = ""
    for method_name, method_role in (
        ("send", "send"),
        ("recv", "receive"),
        ("store", "store"),
        ("load", "load"),
    ):
        channels = _carrier_channels(snippet, method_name)
        if channels:
            role = method_role
            break
    if not channels:
        return {}
    props: dict[str, object] = {"carrier_channel": sorted(channels)[0]}
    span_text = _program_node_span_text(node)
    if node.kind == ProgramNodeKind.CALLSITE:
        props["semantic_role"] = "carrier_endpoint"
        props["carrier_role"] = role
    elif role == "send" and span_text and _program_span_is_call_argument(node, snippet):
        props["semantic_role"] = "carrier_payload"
        props["carrier_role"] = "payload"
        props["value_categories"] = sorted(_value_categories_for_text(span_text) | {"carrier_payload"})
    elif role == "receive" and node.kind == ProgramNodeKind.RETURN:
        props["semantic_role"] = "carrier_payload"
        props["carrier_role"] = "received_payload"
        props["value_categories"] = sorted(_value_categories_for_text(span_text or snippet) | {"carrier_payload"})
    return props


def _program_dispatch_properties_for_node(node: ProgramNode) -> dict[str, object]:
    if str(node.properties.get("breakpoint_kind") or "") != "dynamic_dispatch":
        return {}
    key = _program_call_name_for_node(node) or _program_node_span_text(node) or node.label
    dispatch_key = str(key or "").strip().lower()
    if not dispatch_key:
        return {"dispatch_role": "dispatch"}
    return {
        "dispatch_role": "dispatch",
        "dispatch_key": dispatch_key,
    }


def _program_iteration_properties_for_node(node: ProgramNode) -> dict[str, object]:
    snippet = str(node.properties.get("context_snippet") or "")
    bounds = _iteration_clause_bounds(snippet)
    if bounds is None or node.source_span is None:
        return {}
    variable_start, in_start = bounds
    start = node.source_span.start_column or 0
    end = node.source_span.end_column or 0
    if start >= variable_start and end < in_start and node.kind in {
        ProgramNodeKind.VALUE,
        ProgramNodeKind.FIELD,
        ProgramNodeKind.PARAMETER,
    }:
        tokens = _split_identifier_like(_program_node_span_text(node))
        return {
            "semantic_role": "iteration_variable",
            "iteration_role": "variable",
            "iteration_variables": tokens,
        }
    if start > in_start and node.kind in {ProgramNodeKind.VALUE, ProgramNodeKind.FIELD, ProgramNodeKind.CALLSITE}:
        return {
            "semantic_role": "iteration_iterable",
            "iteration_role": "iterable",
        }
    return {}


def _program_guard_properties_for_node(node: ProgramNode) -> dict[str, object]:
    if node.kind not in {ProgramNodeKind.VALUE, ProgramNodeKind.PARAMETER, ProgramNodeKind.CALLSITE}:
        return {}
    snippet = str(node.properties.get("context_snippet") or "")
    if not snippet:
        return {}
    match = _GUARD_RE.search(snippet)
    if match is None:
        return {}
    guard_kind = match.group(1).lower()
    condition_text = match.group(2)
    span_tokens = set(_split_identifier_like(_program_node_span_text(node)))
    condition_tokens = set(_split_identifier_like(condition_text))
    if span_tokens and condition_tokens and span_tokens.isdisjoint(condition_tokens):
        return {}
    return {
        "semantic_role": "guard_condition",
        "guard_kind": guard_kind,
        "guard_variables": sorted(condition_tokens),
    }


def _program_node_span_text(node: ProgramNode) -> str:
    if node.source_span is None:
        return node.label or ""
    snippet = str(node.properties.get("context_snippet") or "")
    start = node.source_span.start_column
    end = node.source_span.end_column
    if not snippet or start is None or end is None or start <= 0 or end < start:
        return node.label or ""
    return snippet[start - 1:end]


def _program_span_is_call_argument(node: ProgramNode, snippet: str) -> bool:
    if node.source_span is None or node.source_span.start_column is None:
        return False
    call_match = re.search(r"\.\s*(?:send|recv)\s*\(", snippet)
    if call_match is None:
        return False
    return node.source_span.start_column > call_match.end()


def _parameter_properties_for_span(
    snippet: str,
    *,
    start_column: int | None,
    end_column: int | None,
    span_text: str,
    label: str,
) -> dict[str, object]:
    match = _DECLARATION_NAME_RE.search(snippet)
    if match is None:
        return {}
    close_index = snippet.find(")", match.end())
    if close_index < 0:
        close_index = len(snippet)
    argument_text = snippet[match.end():close_index]
    span_tokens = set(_split_identifier_like(" ".join([span_text, label])))
    for index, segment_start, segment_end, segment in _argument_segments(
        argument_text,
        base_column=match.end() + 1,
    ):
        parameter_name = _parameter_name_from_segment(segment)
        parameter_tokens = set(_split_identifier_like(parameter_name or segment))
        if not parameter_tokens:
            continue
        overlaps = (
            start_column is not None
            and end_column is not None
            and start_column <= segment_end
            and end_column >= segment_start
        )
        token_match = bool(span_tokens and span_tokens & parameter_tokens)
        if not overlaps and not token_match:
            continue
        return {
            "parameter_name": parameter_name,
            "parameter_index": index,
            "parameter_tokens": sorted(parameter_tokens),
        }
    return {}


def _call_argument_properties_for_span(
    snippet: str,
    *,
    start_column: int | None,
    end_column: int | None,
    span_text: str,
    label: str,
) -> dict[str, object]:
    if not snippet or start_column is None or end_column is None:
        return {}
    if _DECLARATION_NAME_RE.search(snippet):
        return {}
    match = _CALL_WITH_ARGS_RE.search(snippet)
    if match is None:
        return _keyword_argument_fragment_properties(
            snippet,
            start_column=start_column,
            end_column=end_column,
            span_text=span_text,
            label=label,
        )
    close_index = snippet.find(")", match.end())
    if close_index < 0:
        close_index = len(snippet)
    argument_text = snippet[match.end():close_index]
    span_tokens = set(_split_identifier_like(" ".join([span_text, label])))
    for index, segment_start, segment_end, segment in _argument_segments(
        argument_text,
        base_column=match.end() + 1,
    ):
        value_text = _argument_value_text(segment)
        argument_tokens = set(_split_identifier_like(value_text or segment))
        overlaps = start_column <= segment_end and end_column >= segment_start
        token_match = bool(span_tokens and span_tokens & argument_tokens)
        if not overlaps and not token_match:
            continue
        props: dict[str, object] = {
            "argument_role": "argument",
            "containing_call_name": match.group(1).lower(),
            "argument_index": index,
            "argument_tokens": sorted(argument_tokens),
        }
        argument_name = _argument_name_from_segment(segment)
        if argument_name:
            props["argument_name"] = argument_name
        return props
    return {}


def _keyword_argument_fragment_properties(
    snippet: str,
    *,
    start_column: int,
    end_column: int,
    span_text: str,
    label: str,
) -> dict[str, object]:
    stripped = snippet.strip()
    if not stripped.endswith(","):
        return {}
    argument_name = _argument_name_from_segment(stripped.rstrip(","))
    if not argument_name:
        return {}
    value_text = _argument_value_text(stripped.rstrip(","))
    argument_tokens = set(_split_identifier_like(value_text or stripped))
    span_tokens = set(_split_identifier_like(" ".join([span_text, label])))
    if not argument_tokens or not span_tokens or argument_tokens.isdisjoint(span_tokens):
        return {}
    return {
        "argument_role": "argument",
        "argument_name": argument_name,
        "argument_tokens": sorted(argument_tokens),
        "argument_index": -1,
    }


def _argument_segments(text: str, *, base_column: int) -> list[tuple[int, int, int, str]]:
    segments: list[tuple[int, int, int, str]] = []
    depth = 0
    segment_start = 0
    index = 0
    for offset, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}" and depth > 0:
            depth -= 1
        elif char == "," and depth == 0:
            segment = text[segment_start:offset]
            _append_argument_segment(segments, index, segment, base_column + segment_start)
            index += 1
            segment_start = offset + 1
    segment = text[segment_start:]
    _append_argument_segment(segments, index, segment, base_column + segment_start)
    return segments


def _append_argument_segment(
    segments: list[tuple[int, int, int, str]],
    index: int,
    segment: str,
    base_column: int,
) -> None:
    leading = len(segment) - len(segment.lstrip())
    trailing = len(segment.rstrip())
    clean_segment = segment.strip()
    if not clean_segment:
        return
    start_column = base_column + leading
    end_column = base_column + max(leading, trailing) - 1
    segments.append((index, start_column, end_column, clean_segment))


def _parameter_name_from_segment(segment: str) -> str:
    name = segment.strip().split(":", 1)[0].split("=", 1)[0].strip()
    name = name.lstrip("*&.")
    parts = _split_identifier_like(name)
    return parts[-1] if parts else ""


def _argument_name_from_segment(segment: str) -> str:
    operator_column = _assignment_operator_column(segment)
    if operator_column is None:
        return ""
    left = segment[: operator_column - 1].strip()
    if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", left):
        return ""
    return left.lower()


def _argument_value_text(segment: str) -> str:
    operator_column = _assignment_operator_column(segment)
    if operator_column is None:
        return segment.strip()
    return segment[operator_column:].strip()
