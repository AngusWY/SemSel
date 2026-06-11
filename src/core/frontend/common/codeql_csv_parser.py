import ast
import csv
import os
import re
from pathlib import Path
from collections.abc import Sequence

from core.phase1_pfg_extraction.pfg.raw_graph import (
    BreakpointKind,
    Edge,
    EdgeType,
    Location,
    Node,
    NodeType,
    RawProgramGraph,
    TaintSpec,
    TaintSpecKind,
)


class CodeQLCsvParser:

    _BOUNDING_EDGE_FAMILIES = {
        "assignment_rhs_to_lhs",
        "call_argument_to_call",
        "call_argument_to_parameter",
        "call_resolution",
        "call_result",
        "cross_method_field_state",
        "definition_use",
        "field_state",
        "local_data_flow",
        "resolved_return_to_call_result",
        "resolved_return_to_callsite",
        "return_to_call_result",
    }
    _DYNAMIC_CONFIG_EXECUTION_TOKENS = {
        "code",
        "compile",
        "eval",
        "exec",
        "function",
        "global",
        "globals",
        "imports",
        "lambda",
    }
    _DYNAMIC_CONFIG_TRIGGER_TOKENS = {
        "component",
        "config",
        "configuration",
        "provider",
        "model",
        "plugin",
        "request",
        "tool",
        "validation",
        "validate",
        "instantiate",
        "instantiation",
    }
    _DYNAMIC_CONFIG_LOADER_TOKENS = {
        "build",
        "class",
        "create",
        "factory",
        "from",
        "getattr",
        "import",
        "importlib",
        "instantiate",
        "instantiation",
        "load",
        "loader",
        "resolve",
    }
    _DYNAMIC_CONFIG_SCOPE_LINE_WINDOW = 220
    _CALL_TARGET_SCOPE_MAX_SCOPES_PER_LABEL = 8
    _CALL_TARGET_SCOPE_MAX_NODES = 1600
    _CALL_TARGET_SCOPE_MIN_LABEL_LENGTH = 4
    _CALL_TARGET_SCOPE_IGNORED_LABELS = {
        "equals",
        "get",
        "hashcode",
        "init",
        "set",
        "size",
        "tostring",
    }

    def __init__(self) -> None:
        self.last_parse_stats: dict[str, int | str] = {}

    @staticmethod
    def _parse_location_id(node_id: str) -> tuple[str, int, int, int, int] | None:
        try:
            cleaned = node_id
            if node_id.startswith("prop_call_"):
                cleaned = node_id[len("prop_call_"):]
            rel_path, sl, sc, el, ec = cleaned.rsplit(":", 4)
            return rel_path, int(sl), int(sc), int(el), int(ec)
        except ValueError:
            return None

    def to_raw_program_graph(
        self,
        nodes_csv_path: str,
        edges_csv_path: str,
        source_root: str,
    ) -> RawProgramGraph:
        self.last_parse_stats = {"bounded_extraction": 0}
        nodes: dict[str, Node] = {}
        edges: list[Edge] = []
        sources: list[str] = []
        sinks: list[str] = []
        breakpoints: list[str] = []
        edge_keys: set[tuple[str, str, EdgeType, str]] = set()

        source_root_path = Path(source_root).resolve()
        file_to_lines: dict[str, list[str]] = {}

        with open(nodes_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "nodeType":
                    continue
                if len(row) == 8:
                    node_type_str, node_id, label, rel_path, start_line, end_line, scope_name, scope_start = row
                    breakpoint_kind_raw = ""
                elif len(row) == 9:
                    (
                        node_type_str,
                        node_id,
                        label,
                        rel_path,
                        start_line,
                        end_line,
                        scope_name,
                        scope_start,
                        breakpoint_kind_raw,
                    ) = row
                else:
                    raise ValueError(
                        f"Unexpected nodes CSV row width {len(row)} for row={row!r}"
                    )
                if _is_test_rel_path(rel_path):
                    continue
                start_line = int(start_line)
                end_line = int(end_line)

                parsed_loc = self._parse_location_id(node_id)
                start_column = None
                end_column = None
                if parsed_loc is not None:
                    _, parsed_start_line, parsed_start_col, parsed_end_line, parsed_end_col = parsed_loc
                    start_line = parsed_start_line
                    end_line = parsed_end_line
                    start_column = parsed_start_col
                    end_column = parsed_end_col

                abs_path = str((source_root_path / rel_path).resolve())
                source_lines = file_to_lines.setdefault(abs_path, self._read_lines(abs_path))
                snippet = self._read_code_line(source_lines, start_line)
                node_type = NodeType(node_type_str)
                breakpoint_kind = None
                if breakpoint_kind_raw:
                    breakpoint_kind = BreakpointKind(breakpoint_kind_raw)

                nodes[node_id] = Node(
                    id=node_id, type=node_type, label=label,
                    location=Location(
                        file_path=abs_path,
                        start_line=start_line,
                        end_line=end_line,
                        start_column=start_column,
                        end_column=end_column,
                    ),
                    scope_name=scope_name or None,
                    scope_start_line=int(scope_start) if scope_start else None,
                    context_snippet=snippet,
                    breakpoint_kind=breakpoint_kind,
                )

                if node_type == NodeType.SOURCE:
                    if node_id not in sources:
                        sources.append(node_id)
                elif node_type == NodeType.SINK:
                    if node_id not in sinks:
                        sinks.append(node_id)
                elif node_type == NodeType.BREAKPOINT:
                    breakpoints.append(node_id)

        with open(edges_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "sourceId":
                    continue
                if len(row) == 3:
                    source_id, target_id, edge_type_str = row
                    edge_family = ""
                elif len(row) == 4:
                    source_id, target_id, edge_type_str, edge_family = row
                else:
                    raise ValueError(
                        f"Unexpected edges CSV row width {len(row)} for row={row!r}"
                    )
                if self._is_test_node_id(source_id) or self._is_test_node_id(target_id):
                    continue
                edge_type = EdgeType(edge_type_str)
                if source_id not in nodes:
                    self._create_dummy_node(source_id, nodes, source_root_path, file_to_lines)
                if target_id not in nodes:
                    self._create_dummy_node(target_id, nodes, source_root_path, file_to_lines)
                self._add_edge(edges, edge_keys, source_id, target_id, edge_type, edge_family=edge_family)


        resolved_caller_ids = {
            e.source_id for e in edges if e.type == EdgeType.CALL
        }
        for node_id, node in nodes.items():
            if node.type == NodeType.CALL_SITE and node_id not in resolved_caller_ids:
                nodes[node_id] = node.model_copy(
                    update={
                        "type": NodeType.BREAKPOINT,
                        "breakpoint_kind": node.breakpoint_kind or self._infer_promoted_breakpoint_kind(node),
                    }
                )
                if node_id not in breakpoints:
                    breakpoints.append(node_id)

        return RawProgramGraph(nodes=nodes, edges=edges, sources=sources, sinks=sinks, breakpoints=breakpoints)

    def to_raw_program_graph_for_specs(
        self,
        nodes_csv_path: str,
        edges_csv_path: str,
        source_root: str,
        *,
        source_specs: Sequence[TaintSpec] | None = None,
        sink_specs: Sequence[TaintSpec] | None = None,
        line_window: int = 600,
        expansion_rounds: int = 2,
        max_nodes: int = 20_000,
        max_edges: int = 80_000,
    ) -> RawProgramGraph:
        anchors = _line_anchors_from_specs(source_specs, sink_specs)
        if not anchors:
            graph = self.to_raw_program_graph(nodes_csv_path, edges_csv_path, source_root)
            graph.metadata["bounded_extraction"] = False
            graph.metadata["bounded_fallback_reason"] = "no_file_line_anchors"
            self.last_parse_stats = {
                **self.last_parse_stats,
                "bounded_extraction": 0,
                "bounded_fallback_reason": "no_file_line_anchors",
            }
            return graph

        selected, stats = self._select_bounded_node_ids(
            nodes_csv_path,
            edges_csv_path,
            anchors=anchors,
            line_window=max(0, line_window),
            expansion_rounds=max(0, expansion_rounds),
            max_nodes=max_nodes,
        )
        if not selected:
            graph = self.to_raw_program_graph(nodes_csv_path, edges_csv_path, source_root)
            graph.metadata["bounded_extraction"] = False
            graph.metadata["bounded_fallback_reason"] = "no_selected_anchor_nodes"
            self.last_parse_stats = {
                **self.last_parse_stats,
                "bounded_extraction": 0,
                "bounded_fallback_reason": "no_selected_anchor_nodes",
            }
            return graph
        if len(selected) > max_nodes:
            graph = self.to_raw_program_graph(nodes_csv_path, edges_csv_path, source_root)
            graph.metadata["bounded_extraction"] = False
            graph.metadata["bounded_fallback_reason"] = "max_nodes_exceeded"
            self.last_parse_stats = {
                **self.last_parse_stats,
                "bounded_extraction": 0,
                "bounded_fallback_reason": "max_nodes_exceeded",
            }
            return graph

        graph = self._to_raw_program_graph_selected(
            nodes_csv_path,
            edges_csv_path,
            source_root,
            selected_node_ids=selected,
            max_edges=max_edges,
        )
        graph.metadata.update(
            {
                "bounded_extraction": True,
                "bounded_anchor_file_count": len(anchors),
                "bounded_anchor_count": sum(len(lines) for lines in anchors.values()),
                **stats,
                "bounded_output_nodes": len(graph.nodes),
                "bounded_output_edges": len(graph.edges),
            }
        )
        self.last_parse_stats = {
            key: int(value) if isinstance(value, bool) else value
            for key, value in graph.metadata.items()
            if key.startswith("bounded_")
        }
        return graph

    def _select_bounded_node_ids(
        self,
        nodes_csv_path: str,
        edges_csv_path: str,
        *,
        anchors: dict[str, list[int]],
        line_window: int,
        expansion_rounds: int,
        max_nodes: int,
    ) -> tuple[set[str], dict[str, int]]:
        selected: set[str] = set()
        node_rows = 0
        with open(nodes_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "nodeType":
                    continue
                node_rows += 1
                parsed = _parse_node_row(row)
                if parsed is None:
                    continue
                _, node_id, _, rel_path, start_line, _, _, _, _ = parsed
                if _is_test_rel_path(rel_path):
                    continue
                anchor_lines = anchors.get(_normalize_rel_path(rel_path))
                if not anchor_lines:
                    continue
                if any(abs(start_line - anchor_line) <= line_window for anchor_line in anchor_lines):
                    selected.add(node_id)
                    if len(selected) > max_nodes:
                        return selected, {
                            "bounded_input_node_rows": node_rows,
                            "bounded_initial_nodes": len(selected),
                            "bounded_expansion_rounds": 0,
                        }

        initial_count = len(selected)
        completed_rounds = 0
        for _ in range(expansion_rounds):
            additions: set[str] = set()
            edge_rows = 0
            with open(edges_csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or row[0] == "sourceId":
                        continue
                    edge_rows += 1
                    parsed = _parse_edge_row(row)
                    if parsed is None:
                        continue
                    source_id, target_id, edge_type_str, edge_family = parsed
                    if not self._is_bounding_edge(edge_type_str, edge_family):
                        continue
                    if source_id in selected or target_id in selected:
                        additions.add(source_id)
                        additions.add(target_id)
                        if len(selected) + len(additions - selected) > max_nodes:
                            selected.update(additions)
                            return selected, {
                                "bounded_input_node_rows": node_rows,
                                "bounded_input_edge_rows": edge_rows,
                                "bounded_initial_nodes": initial_count,
                                "bounded_expansion_rounds": completed_rounds,
                            }
            new_nodes = additions.difference(selected)
            if not new_nodes:
                break
            selected.update(new_nodes)
            completed_rounds += 1

        call_scope_nodes, call_scope_stats = self._call_target_scope_node_ids(
            nodes_csv_path,
            selected_node_ids=selected,
            max_nodes=max_nodes,
        )
        selected.update(call_scope_nodes)

        dynamic_scope_nodes, dynamic_scope_stats = self._dynamic_config_scope_node_ids(
            nodes_csv_path,
            selected_node_ids=selected,
            max_nodes=max_nodes,
        )
        selected.update(dynamic_scope_nodes)

        return selected, {
            "bounded_input_node_rows": node_rows,
            "bounded_initial_nodes": initial_count,
            "bounded_expansion_rounds": completed_rounds,
            "bounded_selected_nodes": len(selected),
            **call_scope_stats,
            **dynamic_scope_stats,
        }

    def _call_target_scope_node_ids(
        self,
        nodes_csv_path: str,
        *,
        selected_node_ids: set[str],
        max_nodes: int,
    ) -> tuple[set[str], dict[str, int]]:
        if len(selected_node_ids) >= max_nodes:
            return set(), {
                "bounded_call_target_scope_nodes": 0,
                "bounded_call_target_scope_files": 0,
                "bounded_call_target_scope_count": 0,
                "bounded_call_target_scope_labels": 0,
            }

        rows: list[tuple[str, str, int, str, str, str, str]] = []
        selected_call_labels: set[str] = set()
        method_scopes_by_label: dict[str, list[tuple[str, int]]] = {}
        with open(nodes_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "nodeType":
                    continue
                parsed = _parse_node_row(row)
                if parsed is None:
                    continue
                node_type, node_id, label, rel_path, start_line, _, scope_name, scope_start, _ = parsed
                if _is_test_rel_path(rel_path):
                    continue
                rows.append((node_id, rel_path, start_line, node_type, label, scope_name, scope_start))
                normalized_label = _normalized_call_label(label)
                if node_id in selected_node_ids and node_type == NodeType.CALL_SITE.value:
                    if self._is_specific_call_label(normalized_label):
                        selected_call_labels.add(normalized_label)
                if node_type == NodeType.METHOD.value and self._is_specific_call_label(normalized_label):
                    method_scopes_by_label.setdefault(normalized_label, []).append((rel_path, start_line))

        if not selected_call_labels:
            return set(), {
                "bounded_call_target_scope_nodes": 0,
                "bounded_call_target_scope_files": 0,
                "bounded_call_target_scope_count": 0,
                "bounded_call_target_scope_labels": 0,
            }

        target_scopes: set[tuple[str, int]] = set()
        for label in sorted(selected_call_labels):
            scopes = method_scopes_by_label.get(label) or []
            for scope in scopes[: self._CALL_TARGET_SCOPE_MAX_SCOPES_PER_LABEL]:
                target_scopes.add(scope)

        if not target_scopes:
            return set(), {
                "bounded_call_target_scope_nodes": 0,
                "bounded_call_target_scope_files": 0,
                "bounded_call_target_scope_count": 0,
                "bounded_call_target_scope_labels": len(selected_call_labels),
            }

        additions: set[str] = set()
        added_files: set[str] = set()
        max_additions = min(
            self._CALL_TARGET_SCOPE_MAX_NODES,
            max(0, max_nodes - len(selected_node_ids)),
        )
        for node_id, rel_path, start_line, node_type, _, _, scope_start in rows:
            if node_id in selected_node_ids:
                continue
            parsed_scope_start = _parse_optional_int(scope_start)
            in_target_scope = (
                parsed_scope_start is not None
                and (rel_path, parsed_scope_start) in target_scopes
            )
            is_target_method = node_type == NodeType.METHOD.value and (rel_path, start_line) in target_scopes
            if not in_target_scope and not is_target_method:
                continue
            additions.add(node_id)
            added_files.add(rel_path)
            if len(additions) >= max_additions:
                break

        return additions, {
            "bounded_call_target_scope_nodes": len(additions),
            "bounded_call_target_scope_files": len(added_files),
            "bounded_call_target_scope_count": len(target_scopes),
            "bounded_call_target_scope_labels": len(selected_call_labels),
        }

    def _is_specific_call_label(self, label: str) -> bool:
        if len(label) < self._CALL_TARGET_SCOPE_MIN_LABEL_LENGTH:
            return False
        if label in self._CALL_TARGET_SCOPE_IGNORED_LABELS:
            return False
        return bool(re.search(r"[a-z]", label))

    def _dynamic_config_scope_node_ids(
        self,
        nodes_csv_path: str,
        *,
        selected_node_ids: set[str],
        max_nodes: int,
    ) -> tuple[set[str], dict[str, int]]:
        if len(selected_node_ids) >= max_nodes:
            return set(), {
                "bounded_dynamic_config_scope_nodes": 0,
                "bounded_dynamic_config_scope_files": 0,
            }

        rows: list[tuple[str, str, int, str, str, str]] = []
        selected_tokens: set[str] = set()
        scope_starts: list[tuple[str, int]] = []
        with open(nodes_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "nodeType":
                    continue
                parsed = _parse_node_row(row)
                if parsed is None:
                    continue
                node_type, node_id, label, rel_path, start_line, _, scope_name, _, _ = parsed
                if _is_test_rel_path(rel_path):
                    continue
                rows.append((node_id, rel_path, start_line, node_type, label, scope_name))
                if node_id in selected_node_ids:
                    selected_tokens.update(_csv_identifier_tokens(node_id, label, rel_path, scope_name))
                if node_type == NodeType.METHOD.value and self._is_dynamic_config_scope_label(label):
                    scope_starts.append((rel_path, start_line))

        has_execution_endpoint = bool(selected_tokens & self._DYNAMIC_CONFIG_EXECUTION_TOKENS)
        has_config_input = bool(selected_tokens & self._DYNAMIC_CONFIG_TRIGGER_TOKENS)
        if not has_execution_endpoint or not has_config_input or not scope_starts:
            return set(), {
                "bounded_dynamic_config_scope_nodes": 0,
                "bounded_dynamic_config_scope_files": 0,
            }

        scope_starts_by_file: dict[str, list[int]] = {}
        for rel_path, start_line in scope_starts:
            scope_starts_by_file.setdefault(rel_path, []).append(start_line)

        additions: set[str] = set()
        added_files: set[str] = set()
        for node_id, rel_path, start_line, _, _, _ in rows:
            if node_id in selected_node_ids:
                continue
            starts = scope_starts_by_file.get(rel_path)
            if not starts:
                continue
            if any(
                scope_start <= start_line <= scope_start + self._DYNAMIC_CONFIG_SCOPE_LINE_WINDOW
                for scope_start in starts
            ):
                additions.add(node_id)
                added_files.add(rel_path)
                if len(selected_node_ids) + len(additions) >= max_nodes:
                    break

        return additions, {
            "bounded_dynamic_config_scope_nodes": len(additions),
            "bounded_dynamic_config_scope_files": len(added_files),
        }

    def _is_dynamic_config_scope_label(self, label: str) -> bool:
        tokens = _csv_identifier_tokens(label)
        if not tokens:
            return False
        has_config_input = bool(tokens & self._DYNAMIC_CONFIG_TRIGGER_TOKENS)
        has_loader = bool(tokens & self._DYNAMIC_CONFIG_LOADER_TOKENS)
        has_config_validation = bool(tokens & {"validate", "validation"}) and bool(
            tokens & {"component", "config", "configuration", "model", "plugin", "provider", "tool"}
        )
        return (has_config_input and has_loader) or has_config_validation

    def _to_raw_program_graph_selected(
        self,
        nodes_csv_path: str,
        edges_csv_path: str,
        source_root: str,
        *,
        selected_node_ids: set[str],
        max_edges: int,
    ) -> RawProgramGraph:
        nodes: dict[str, Node] = {}
        edges: list[Edge] = []
        sources: list[str] = []
        sinks: list[str] = []
        breakpoints: list[str] = []
        edge_keys: set[tuple[str, str, EdgeType, str]] = set()

        source_root_path = Path(source_root).resolve()
        file_to_lines: dict[str, list[str]] = {}

        with open(nodes_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "nodeType":
                    continue
                parsed = _parse_node_row(row)
                if parsed is None:
                    raise ValueError(
                        f"Unexpected nodes CSV row width {len(row)} for row={row!r}"
                    )
                (
                    node_type_str,
                    node_id,
                    label,
                    rel_path,
                    start_line,
                    end_line,
                    scope_name,
                    scope_start,
                    breakpoint_kind_raw,
                ) = parsed
                if node_id not in selected_node_ids or _is_test_rel_path(rel_path):
                    continue

                parsed_loc = self._parse_location_id(node_id)
                start_column = None
                end_column = None
                if parsed_loc is not None:
                    _, parsed_start_line, parsed_start_col, parsed_end_line, parsed_end_col = parsed_loc
                    start_line = parsed_start_line
                    end_line = parsed_end_line
                    start_column = parsed_start_col
                    end_column = parsed_end_col

                abs_path = str((source_root_path / rel_path).resolve())
                source_lines = file_to_lines.setdefault(abs_path, self._read_lines(abs_path))
                snippet = self._read_code_line(source_lines, start_line)
                node_type = NodeType(node_type_str)
                breakpoint_kind = BreakpointKind(breakpoint_kind_raw) if breakpoint_kind_raw else None
                nodes[node_id] = Node(
                    id=node_id, type=node_type, label=label,
                    location=Location(
                        file_path=abs_path,
                        start_line=start_line,
                        end_line=end_line,
                        start_column=start_column,
                        end_column=end_column,
                    ),
                    scope_name=scope_name or None,
                    scope_start_line=int(scope_start) if scope_start else None,
                    context_snippet=snippet,
                    breakpoint_kind=breakpoint_kind,
                )
                if node_type == NodeType.SOURCE and node_id not in sources:
                    sources.append(node_id)
                elif node_type == NodeType.SINK and node_id not in sinks:
                    sinks.append(node_id)
                elif node_type == NodeType.BREAKPOINT:
                    breakpoints.append(node_id)

        with open(edges_csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "sourceId":
                    continue
                parsed = _parse_edge_row(row)
                if parsed is None:
                    raise ValueError(
                        f"Unexpected edges CSV row width {len(row)} for row={row!r}"
                    )
                source_id, target_id, edge_type_str, edge_family = parsed
                if source_id not in selected_node_ids or target_id not in selected_node_ids:
                    continue
                if self._is_test_node_id(source_id) or self._is_test_node_id(target_id):
                    continue
                edge_type = EdgeType(edge_type_str)
                if source_id not in nodes:
                    self._create_dummy_node(source_id, nodes, source_root_path, file_to_lines)
                if target_id not in nodes:
                    self._create_dummy_node(target_id, nodes, source_root_path, file_to_lines)
                self._add_edge(edges, edge_keys, source_id, target_id, edge_type, edge_family=edge_family)
                if len(edges) > max_edges:
                    raise ValueError(
                        f"Bounded graph exceeded max_edges={max_edges}; selected_nodes={len(selected_node_ids)}"
                    )

        resolved_caller_ids = {
            e.source_id for e in edges if e.type == EdgeType.CALL
        }
        for node_id, node in list(nodes.items()):
            if node.type == NodeType.CALL_SITE and node_id not in resolved_caller_ids:
                nodes[node_id] = node.model_copy(
                    update={
                        "type": NodeType.BREAKPOINT,
                        "breakpoint_kind": node.breakpoint_kind or self._infer_promoted_breakpoint_kind(node),
                    }
                )
                if node_id not in breakpoints:
                    breakpoints.append(node_id)

        return RawProgramGraph(
            nodes=nodes,
            edges=edges,
            sources=sources,
            sinks=sinks,
            breakpoints=breakpoints,
        )

    def _is_bounding_edge(self, edge_type: str, edge_family: str) -> bool:
        return edge_type == EdgeType.CALL.value or edge_family in self._BOUNDING_EDGE_FAMILIES

    def _create_dummy_node(self, node_id: str, nodes: dict, root: Path, cache: dict) -> None:
        parsed = self._parse_location_id(node_id)
        if parsed is None:
            return
        rel_path, start_line, _, end_line, _ = parsed
        _, start_line, start_col, end_line, end_col = parsed
        abs_path = str((root / rel_path).resolve())
        source_lines = cache.setdefault(abs_path, self._read_lines(abs_path))
        snippet = self._read_code_line(source_lines, start_line)
        nodes[node_id] = Node(
            id=node_id, type=NodeType.PROPAGATION, label="<dataflow_node>",
            location=Location(
                file_path=abs_path,
                start_line=start_line,
                end_line=end_line,
                start_column=start_col,
                end_column=end_col,
            ),
            scope_name=None,
            scope_start_line=None,
            context_snippet=snippet,
        )

    def _is_test_node_id(self, node_id: str) -> bool:
        parsed = self._parse_location_id(node_id)
        return parsed is not None and _is_test_rel_path(parsed[0])

    def _read_lines(self, file_path: str) -> list[str]:
        if not os.path.exists(file_path):
            return []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()

    def _read_code_line(self, source_lines: list[str], line_number: int) -> str:
        if 1 <= line_number <= len(source_lines):
            return source_lines[line_number - 1]
        return ""

    def _infer_promoted_breakpoint_kind(self, node: Node) -> BreakpointKind | None:
        snippet = (node.context_snippet or "").strip()
        label = (node.label or "").strip()
        if not snippet and not label:
            return None
        if "getattr(" in snippet:
            return BreakpointKind.DYNAMIC_DISPATCH

        try:
            wrapped = f"def _f():\n    {snippet}"
            tree = ast.parse(wrapped)
            for candidate in ast.walk(tree):
                if not isinstance(candidate, ast.Call):
                    continue
                func = candidate.func
                if isinstance(func, ast.Name):
                    return BreakpointKind.UNRESOLVED_NAME
                if isinstance(func, ast.Attribute):
                    return BreakpointKind.UNRESOLVED_ATTR
                return BreakpointKind.INDIRECT_CALL
        except SyntaxError:
            pass

        if label == "Attribute" or "." in snippet:
            return BreakpointKind.UNRESOLVED_ATTR
        if label:
            return BreakpointKind.UNRESOLVED_NAME
        return None

    def _add_edge(
        self,
        edges: list,
        keys: set,
        src: str,
        tgt: str,
        etype: EdgeType,
        *,
        edge_family: str = "",
    ) -> None:
        key = (src, tgt, etype, edge_family)
        if key in keys:
            return
        properties = {"edge_family": edge_family} if edge_family else {}
        edges.append(Edge(source_id=src, target_id=tgt, type=etype, properties=properties))
        keys.add(key)


def _parse_node_row(row: list[str]) -> tuple[str, str, str, str, int, int, str, str, str] | None:
    if len(row) == 8:
        node_type_str, node_id, label, rel_path, start_line, end_line, scope_name, scope_start = row
        breakpoint_kind_raw = ""
    elif len(row) == 9:
        (
            node_type_str,
            node_id,
            label,
            rel_path,
            start_line,
            end_line,
            scope_name,
            scope_start,
            breakpoint_kind_raw,
        ) = row
    else:
        return None
    return (
        node_type_str,
        node_id,
        label,
        rel_path,
        int(start_line),
        int(end_line),
        scope_name,
        scope_start,
        breakpoint_kind_raw,
    )


def _parse_edge_row(row: list[str]) -> tuple[str, str, str, str] | None:
    if len(row) == 3:
        source_id, target_id, edge_type_str = row
        edge_family = ""
    elif len(row) == 4:
        source_id, target_id, edge_type_str, edge_family = row
    else:
        return None
    return source_id, target_id, edge_type_str, edge_family


_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _csv_identifier_tokens(*values: str) -> set[str]:
    tokens: set[str] = set()
    for value in values:
        for token in _IDENTIFIER_TOKEN_RE.findall(str(value or "").lower()):
            tokens.add(token)
            tokens.update(part for part in token.split("_") if part)
    return tokens


def _normalized_call_label(label: str) -> str:
    raw = str(label or "").strip()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return re.sub(r"[^A-Za-z0-9_]", "", raw).lower()


def _parse_optional_int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _line_anchors_from_specs(
    source_specs: Sequence[TaintSpec] | None,
    sink_specs: Sequence[TaintSpec] | None,
) -> dict[str, list[int]]:
    anchors: dict[str, list[int]] = {}
    for specs in (source_specs or (), sink_specs or ()):
        for spec in specs:
            if not isinstance(spec, TaintSpec):
                continue
            anchor = _line_anchor_from_spec(spec)
            if anchor is None:
                continue
            rel_path, line = anchor
            anchors.setdefault(rel_path, []).append(line)
    return {rel_path: sorted(set(lines)) for rel_path, lines in anchors.items()}


def _line_anchor_from_spec(spec: TaintSpec) -> tuple[str, int] | None:
    if spec.file and spec.line is not None:
        return _normalize_rel_path(spec.file), int(spec.line)
    if spec.kind == TaintSpecKind.FILE and spec.value and spec.line is not None:
        return _normalize_rel_path(spec.value), int(spec.line)
    if spec.kind == TaintSpecKind.LOCATION:
        parsed = CodeQLCsvParser._parse_location_id(spec.value)
        if parsed is not None:
            rel_path, start_line, _, _, _ = parsed
            return _normalize_rel_path(rel_path), start_line
    return None


def _normalize_rel_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def _is_test_rel_path(path: str) -> bool:
    parts = [part.lower() for part in _normalize_rel_path(path).split("/") if part]
    if any(part in {"test", "tests", "__tests__"} for part in parts):
        return True
    if not parts:
        return False
    filename = parts[-1]
    return filename.startswith("test_") or filename.endswith("_test.py")
