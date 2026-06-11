from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence

from core.phase1_pfg_extraction.pfg.raw_graph import Node, NodeType, RawProgramGraph, TaintSpec, TaintSpecKind
from core.config.logging import logger

_MAX_LINE_DRIFT = 10

_GENERIC_SOURCE_CONTEXT_NAMES = {
    "add",
    "delete",
    "execute",
    "get",
    "load",
    "loads",
    "open",
    "parse",
    "post",
    "preparestatement",
    "read",
    "run",
    "write",
}

_EXTERNAL_INPUT_HINTS = (
    "@formparam",
    "@headerparam",
    "@pathparam",
    "@queryparam",
    "@requestbody",
    "@requestparam",
    "form.get",
    "getheader(",
    "getinputstream(",
    "getparameter(",
    "headerparam",
    "httprequest",
    "httpservletrequest",
    "multipart",
    "pathparam",
    "queryparam",
    "request.",
    "requestbody",
    "requestparam",
    "upload",
)

class TaintSpecMatcher:
    def __init__(self, graph: RawProgramGraph):
        self.graph = graph

    def match_with_details(self, specs: Sequence[TaintSpec], *, role: str | None = None) -> list[dict[str, object]]:

        records: list[dict[str, object]] = []
        for spec in specs:
            hits = self._match_one(spec, role=role)
            if not hits:
                records.append(_missing_match_record(spec, role=role))
                continue
            for node_id in hits:
                records.append(self._match_record(spec, node_id, role=role))
        return records

    def match(self, specs: Sequence[TaintSpec], *, role: str | None = None) -> List[str]:

        matched: dict[str, None] = {}
        for spec in specs:
            hits = self._match_one(spec, role=role)
            for nid in hits:
                matched[nid] = None
            if hits:
                logger.debug(
                    "taint-matcher: spec %s:%s -> %d hit(s): %s",
                    spec.kind.value, spec.value, len(hits), hits[:3],
                )
            else:
                logger.warning(
                    "taint-matcher: NO match for spec %s:%s "
                    "(graph has %d nodes - check file path / function name)",
                    spec.kind.value, spec.value, len(self.graph.nodes),
                )
        result = list(matched)
        logger.info(
            "taint-matcher: total matched %d unique node(s) from %d spec(s)",
            len(result), len(specs),
        )
        return result

    def _match_record(self, spec: TaintSpec, node_id: str, *, role: str | None) -> dict[str, object]:
        node = self.graph.nodes.get(node_id)
        status, match_kind, reason, line_distance = _match_quality_for_node(node, spec)
        if role == "sink" and node is not None and _node_is_exact_sink_call(node, spec):
            status = "exact"
            match_kind = "sink_call"
            reason = "sink call selected from exact sink rule line"
            line_distance = 0
        elif role == "sink" and node is not None and _node_is_exact_sink_argument(node, spec):
            status = "exact"
            match_kind = "sink_argument"
            reason = "sink argument selected from exact sink call"
            line_distance = 0
        return {
            "role": role or "",
            "spec_kind": spec.kind.value,
            "spec_value": spec.value,
            "spec_file": spec.file or "",
            "spec_line": spec.line,
            "spec_group": spec.group or "",
            "node_id": node_id,
            "exists_in_graph": node is not None,
            "status": status,
            "match_kind": match_kind,
            "line_distance": line_distance,
            "fallback_used": status in {"nearby", "fuzzy", "invalid"},
            "reason": reason,
        }

    def _match_one(self, spec: TaintSpec, *, role: str | None = None) -> list[str]:
        if spec.kind == TaintSpecKind.LOCATION:
            return self._match_location(spec.value)
        if spec.kind == TaintSpecKind.FUNCTION:
            candidates = self._match_function(spec.value)
            filtered = self._apply_file_line_filter(candidates, spec)
            if role == "sink":
                return self._prefer_sink_argument_nodes(filtered, spec)
            return filtered
        if spec.kind == TaintSpecKind.NAME:

            if spec.file or spec.line is not None:
                exact_candidates = self._match_name_exact(spec.value)
                filtered = self._apply_file_line_filter(
                    exact_candidates,
                    spec,
                    allow_nearby=False,
                    allow_same_scope=False,
                )
                if filtered:
                    if role == "source":
                        filtered = self._filter_source_context_fallback(filtered, spec)
                    if not filtered:
                        logger.info(
                            "taint-matcher: source NAME %s exact generic match rejected as non-input",
                            spec.value,
                        )
                    elif role == "sink":
                        return self._prefer_sink_argument_nodes(filtered, spec)
                    else:
                        return filtered




                fuzzy_candidates = self._match_name(spec.value)
                filtered = self._apply_file_line_filter(
                    fuzzy_candidates,
                    spec,
                    allow_nearby=False,
                    allow_same_scope=False,
                )
                if filtered:
                    if role == "source":
                        filtered = self._filter_source_context_fallback(filtered, spec)
                    if not filtered:
                        logger.info(
                            "taint-matcher: source NAME %s context fallback rejected as non-input",
                            spec.value,
                        )
                    elif role == "sink":
                        return self._prefer_sink_argument_nodes(filtered, spec)
                    else:
                        return filtered



                filtered = self._apply_file_line_filter(
                    exact_candidates,
                    spec,
                    allow_nearby=True,
                    allow_same_scope=True,
                )
                if filtered:
                    if role == "source":
                        filtered = self._filter_source_context_fallback(filtered, spec)
                    if not filtered:
                        logger.info(
                            "taint-matcher: source NAME %s nearby generic match rejected as non-input",
                            spec.value,
                        )
                    elif role == "sink":
                        return self._prefer_sink_argument_nodes(filtered, spec)
                    else:
                        return filtered

                logger.info(
                    "taint-matcher: NAME %s exact label match failed, trying fuzzy match",
                    spec.value
                )
                candidates = fuzzy_candidates
            else:
                candidates = self._match_name(spec.value)
            filtered = self._apply_file_line_filter(candidates, spec)
            if role == "source":
                filtered = self._filter_source_context_fallback(filtered, spec)
            if role == "sink":
                return self._prefer_sink_argument_nodes(filtered, spec)
            return filtered
        if spec.kind == TaintSpecKind.FILE:
            return self._match_file(spec.value, spec.line)
        return []

    def _match_location(self, location_id: str) -> list[str]:
        if location_id in self.graph.nodes:
            return [location_id]
        for nid, node in self.graph.nodes.items():
            if nid.endswith(location_id) or (
                node.location and _location_str(node) == location_id
            ):
                return [nid]

        if _is_codeql_five_part_location(location_id):
            logger.debug(
                "taint-matcher: LOCATION %s not in graph nodes or edges, kept as raw ID",
                location_id,
            )
            return [location_id]
        return []





    def _match_function(self, func_name: str) -> list[str]:
        results: list[str] = []
        for nid, node in self.graph.nodes.items():
            if _label_matches_function(node, func_name):
                results.append(nid)
                continue
            if node.context_snippet and _snippet_contains_call(
                node.context_snippet, func_name
            ):
                results.append(nid)
        return results





    def _match_name_exact(self, name: str) -> list[str]:

        results: list[str] = []
        for nid, node in self.graph.nodes.items():
            if _node_matches_name_semantically(node, name):
                results.append(nid)
        return results

    def _match_name(self, name: str) -> list[str]:
        results: list[str] = []
        for nid, node in self.graph.nodes.items():
            if _node_matches_name_semantically(node, name):
                results.append(nid)
                continue
            if (
                node.context_snippet
                and _node_label_is_consistent_with_snippet(node)
                and _snippet_contains_name_token(node.context_snippet, name)
            ):
                results.append(nid)
        return results

    def _filter_source_context_fallback(self, candidates: list[str], spec: TaintSpec) -> list[str]:
        target = (_terminal_identifier(spec.value) or spec.value).strip().lower()
        if target not in _GENERIC_SOURCE_CONTEXT_NAMES:
            return candidates
        exact_or_tight = [
            nid
            for nid in candidates
            if (
                (node := self.graph.nodes.get(nid)) is not None
                and (
                    node.label == spec.value
                    or (
                        node.type == NodeType.PARAMETER
                        and _terminal_identifier(node.label or "") == target
                    )
                    or _node_tightly_matches_name_token(node, spec.value)
                )
            )
        ]
        if exact_or_tight:
            return exact_or_tight
        accepted = [
            nid
            for nid in candidates
            if _source_context_has_external_input_hint(self.graph.nodes.get(nid))
        ]
        if candidates and not accepted:
            logger.warning(
                "taint-matcher: source NAME %s refused generic context-only fallback "
                "without external-input hints",
                spec.value,
            )
        return accepted





    def _apply_file_line_filter(
        self,
        candidates: list[str],
        spec: TaintSpec,
        *,
        allow_nearby: bool = True,
        allow_same_scope: bool = True,
    ) -> list[str]:

        if not spec.file and spec.line is None:

            logger.info(
                "taint-matcher: %s:%s no file/line filter, returning all %d candidates",
                spec.kind.value, spec.value, len(candidates)
            )
            return candidates

        logger.info(
            "taint-matcher: %s:%s applying file=%s line=%s filter to %d candidates",
            spec.kind.value, spec.value, spec.file, spec.line, len(candidates)
        )

        filtered: list[str] = []
        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if not node or not node.location:
                continue


            if spec.file and not _file_matches(node.location.file_path, spec.file):
                logger.debug(
                    "taint-matcher: %s rejected (file mismatch: %s != %s)",
                    nid, node.location.file_path, spec.file
                )
                continue


            if spec.line is not None:
                loc = node.location

                if not (loc.start_line <= spec.line <= loc.end_line):
                    logger.debug(
                        "taint-matcher: %s rejected (line mismatch: %d not in [%d, %d])",
                        nid, spec.line, loc.start_line, loc.end_line
                    )
                    continue

            logger.debug("taint-matcher: %s accepted", nid)
            filtered.append(nid)

        if allow_nearby and not filtered and spec.file and spec.line is not None and candidates:
            filtered = self._nearby_file_line_candidates(candidates, spec)

        if allow_same_scope and not filtered and spec.file and spec.line is not None and candidates:
            filtered = self._same_scope_declaration_candidates(candidates, spec)

        if allow_same_scope and not filtered and spec.file and spec.line is not None and candidates:
            filtered = self._source_line_semantic_candidates(candidates, spec)

        if spec.kind in {TaintSpecKind.FUNCTION, TaintSpecKind.NAME} and spec.file and spec.line is not None and len(filtered) > 1:
            ranked = self._rank_name_candidates(filtered, spec.value, kind=spec.kind)
            if ranked:
                best_score = ranked[0][0]
                best = [nid for score, nid in ranked if score == best_score]
                if len(best) != len(filtered):
                    logger.info(
                        "taint-matcher: %s:%s narrowed %d -> %d candidates using semantic ranking",
                        spec.kind.value, spec.value, len(filtered), len(best)
                    )
                filtered = best

        if filtered:
            logger.info(
                "taint-matcher: %s:%s filtered %d -> %d nodes by file=%s line=%s",
                spec.kind.value, spec.value, len(candidates), len(filtered),
                spec.file, spec.line
            )
        elif candidates:
            logger.warning(
                "taint-matcher: %s:%s file+line filter eliminated all %d candidates "
                "(file=%s line=%s) - check if location is correct",
                spec.kind.value, spec.value, len(candidates), spec.file, spec.line
            )

        return filtered

    def _nearby_file_line_candidates(
        self,
        candidates: list[str],
        spec: TaintSpec,
    ) -> list[str]:
        nearby: list[tuple[int, str]] = []
        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if not node or not node.location or not spec.file:
                continue
            if not _file_matches(node.location.file_path, spec.file):
                continue
            distance = _line_distance(spec.line, node.location.start_line, node.location.end_line)
            if distance <= _MAX_LINE_DRIFT:
                nearby.append((distance, nid))

        if not nearby:
            return []

        best_distance = min(distance for distance, _nid in nearby)
        best = [nid for distance, nid in nearby if distance == best_distance]
        logger.warning(
            "taint-matcher: %s:%s accepted %d nearby file+line candidate(s) "
            "at distance %d for file=%s line=%s",
            spec.kind.value,
            spec.value,
            len(best),
            best_distance,
            spec.file,
            spec.line,
        )
        return best

    def _same_scope_declaration_candidates(
        self,
        candidates: list[str],
        spec: TaintSpec,
    ) -> list[str]:
        target_name = _terminal_identifier(spec.value) or spec.value
        scoped: list[str] = []
        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if not node or not node.location or not spec.file or spec.line is None:
                continue
            if not _file_matches(node.location.file_path, spec.file):
                continue
            line_text = _read_source_line(node.location.file_path, spec.line)
            if not _snippet_contains_name_token(line_text, target_name):
                continue
            scope_name = _terminal_identifier(node.scope_name or "") or (node.scope_name or "")
            if not scope_name or not _snippet_contains_name_token(line_text, scope_name):
                continue
            scoped.append(nid)

        if scoped:
            logger.warning(
                "taint-matcher: %s:%s accepted %d same-scope candidate(s) "
                "after frontend line/span drift for file=%s line=%s",
                spec.kind.value,
                spec.value,
                len(scoped),
                spec.file,
                spec.line,
            )
        return scoped

    def _source_line_semantic_candidates(
        self,
        candidates: list[str],
        spec: TaintSpec,
    ) -> list[str]:
        target_name = _terminal_identifier(spec.value) or spec.value
        aligned: list[str] = []
        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if not node or not node.location or not spec.file or spec.line is None:
                continue
            if not _file_matches(node.location.file_path, spec.file):
                continue
            line_text = _read_source_line(node.location.file_path, spec.line)
            if not (
                _snippet_contains_name_token(line_text, target_name)
                or _snippet_contains_call(line_text, target_name)
            ):
                continue
            if not _node_matches_name_semantically(node, spec.value):
                continue
            aligned.append(nid)

        if not aligned:
            return []
        if len(aligned) > 1:
            ranked = self._rank_name_candidates(aligned, spec.value, kind=spec.kind)
            if not ranked:
                return []
            best_score = ranked[0][0]
            aligned = [nid for score, nid in ranked if score == best_score]
            if len(aligned) > 1:
                logger.warning(
                    "taint-matcher: %s:%s refusing ambiguous source-line semantic "
                    "repair for file=%s line=%s (%d tied candidates)",
                    spec.kind.value,
                    spec.value,
                    spec.file,
                    spec.line,
                    len(aligned),
                )
                return []

        logger.warning(
            "taint-matcher: %s:%s accepted source-line semantic candidate "
            "after frontend line/span drift for file=%s line=%s",
            spec.kind.value,
            spec.value,
            spec.file,
            spec.line,
        )
        return aligned

    def _rank_name_candidates(
        self,
        candidates: list[str],
        name: str,
        *,
        kind: TaintSpecKind | None = None,
    ) -> list[tuple[int, str]]:
        ranked: list[tuple[int, str]] = []
        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if node is None:
                continue
            loc = node.location
            score = 0
            label = node.label or ""
            snippet = node.context_snippet or ""
            terminal = _terminal_identifier(label)
            line_text = _read_source_line_raw(loc.file_path, loc.start_line) if loc is not None else ""
            token_spans = _name_token_spans(line_text, name) or _name_token_spans(snippet, name)
            target_terminal = _terminal_identifier(name)
            terminal_spans: list[tuple[int, int]] = []
            if target_terminal and target_terminal != name and token_spans:
                terminal_width = len(target_terminal)
                terminal_spans = [
                    (max(token_start, token_end - terminal_width + 1), token_end)
                    for token_start, token_end in token_spans
                ]

            if label == name:
                score += 100
            if terminal == name:
                score += 80
            if _call_target_name(label) == name:
                score += 70
            if _snippet_contains_call(snippet, name):
                score += 60
            if _snippet_contains_name_token(snippet, name):
                score += 20

            type_priority = {
                NodeType.SINK: 50,
                NodeType.SOURCE: 50,
                NodeType.CALL_SITE: 40,
                NodeType.BREAKPOINT: 35,
                NodeType.PROPAGATION: 25,
                NodeType.PARAMETER: 20,
                NodeType.METHOD: 15,
                NodeType.UNKNOWN: 0,
            }
            score += type_priority.get(node.type, 0)

            if kind == TaintSpecKind.FUNCTION and _snippet_contains_call(snippet, name):
                if node.type in {
                    NodeType.CALL_SITE,
                    NodeType.BREAKPOINT,
                    NodeType.SINK,
                    NodeType.SOURCE,
                }:
                    score += 180
                if _location_covers_call_expression(loc, token_spans):
                    score += 180
                elif node.type == NodeType.PROPAGATION and _location_tightly_matches_any_token(loc, token_spans):
                    score -= 120

            if loc is not None:
                span = max(0, loc.end_line - loc.start_line)
                score -= min(span, 5)
                if terminal_spans and _location_tightly_matches_any_token(loc, terminal_spans):
                    score += 260
                elif terminal_spans and _location_tightly_matches_any_token(loc, token_spans):
                    score -= 80
                if token_spans and loc.start_line == loc.end_line:
                    width = _column_width(loc.start_column, loc.end_column)
                    for token_start, token_end in token_spans:
                        if _location_overlaps_token(loc.start_column, loc.end_column, token_start, token_end):
                            token_width = max(1, token_end - token_start + 1)
                            if width <= token_width + 2:
                                score += 190
                            elif width <= token_width + 12:
                                score += 120
                            else:
                                score += 45
                            break
                        distance = _column_distance_to_token(
                            loc.start_column,
                            loc.end_column,
                            token_start,
                            token_end,
                        )
                        score += max(0, 20 - min(distance, 20))
                    if width > 0:
                        score -= min(max(0, width - 20), 60)
            if label == "<dataflow_node>" and not _location_tightly_matches_any_token(loc, token_spans):
                score -= 40

            ranked.append((score, nid))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked

    def _prefer_sink_argument_nodes(self, candidates: list[str], spec: TaintSpec) -> list[str]:
        if not candidates or spec.kind not in {TaintSpecKind.FUNCTION, TaintSpecKind.NAME}:
            return candidates
        if spec.kind == TaintSpecKind.FUNCTION:
            exact_calls = [
                node_id
                for node_id in candidates
                if (
                    (node := self.graph.nodes.get(node_id)) is not None
                    and _node_is_exact_sink_call(node, spec)
                )
            ]
            if exact_calls:
                return exact_calls
        argument_candidates: list[str] = []
        for candidate_id in candidates:
            call_node = self.graph.nodes.get(candidate_id)
            if call_node is None or call_node.location is None:
                continue
            span = _first_call_argument_span(call_node.location.file_path, call_node.location.start_line, spec.value)
            if span is None:
                continue
            arg_start, arg_end = span
            for node_id, node in self.graph.nodes.items():
                if node_id == candidate_id or node.location is None:
                    continue
                if node.location.start_line != call_node.location.start_line:
                    continue
                if not _file_matches(node.location.file_path, call_node.location.file_path):
                    continue
                if not _location_overlaps_token(node.location.start_column, node.location.end_column, arg_start, arg_end):
                    continue
                if _node_matches_name_semantically(node, spec.value):
                    continue
                if node.type in {NodeType.METHOD, NodeType.UNKNOWN}:
                    continue
                argument_candidates.append(node_id)
        if not argument_candidates:
            return candidates
        ranked = sorted(
            set(argument_candidates),
            key=lambda node_id: _sink_argument_rank_key(self.graph.nodes[node_id]),
        )
        logger.info(
            "taint-matcher: FUNCTION sink %s added %d first-argument node(s)",
            spec.value,
            len(ranked),
        )
        selected: list[str] = []
        for node_id in ranked + candidates:
            if node_id not in selected:
                selected.append(node_id)
        return selected





    def _match_file(
        self, file_path: str, line: int | None
    ) -> list[str]:
        exact: list[str] = []
        file_only: list[str] = []

        for nid, node in self.graph.nodes.items():
            loc = node.location
            if loc is None:
                continue
            if not _file_matches(loc.file_path, file_path):
                continue

            if line is None:
                file_only.append(nid)
                continue

            if loc.start_line == line:
                exact.append(nid)
            elif loc.start_line <= line <= loc.end_line:
                exact.append(nid)
            else:
                file_only.append(nid)

        if exact:
            return exact

        return file_only





_FUNC_CALL_RE_CACHE: dict[str, re.Pattern[str]] = {}
_NAME_TOKEN_RE_CACHE: dict[str, re.Pattern[str]] = {}

def _label_matches_function(node: Node, func_name: str) -> bool:

    label = node.label
    if label == func_name:
        return True
    if "." in func_name:
        if label == func_name or label.endswith("." + func_name):
            return True
    else:
        if label.endswith("." + func_name):
            return True
        parts = label.rsplit(".", 1)
        if len(parts) == 2 and parts[1] == func_name:
            return True
    return False

def _snippet_contains_call(snippet: str, func_name: str) -> bool:

    if func_name not in snippet:
        return False
    pat = _FUNC_CALL_RE_CACHE.get(func_name)
    if pat is None:
        escaped = re.escape(func_name)
        pat = re.compile(r"(?:^|[^.\w])" + escaped + r"\s*\(")
        _FUNC_CALL_RE_CACHE[func_name] = pat
    return bool(pat.search(snippet))

def _snippet_contains_name_token(snippet: str, name: str) -> bool:
    if name not in snippet:
        return False
    pat = _NAME_TOKEN_RE_CACHE.get(name)
    if pat is None:
        escaped = re.escape(name)


        pat = re.compile(r"(?<![\w])" + escaped + r"(?![\w])")
        _NAME_TOKEN_RE_CACHE[name] = pat
    return bool(pat.search(snippet))

def _name_token_spans(snippet: str, name: str) -> list[tuple[int, int]]:
    if not snippet or name not in snippet:
        return []
    pat = _NAME_TOKEN_RE_CACHE.get(name)
    if pat is None:
        escaped = re.escape(name)
        pat = re.compile(r"(?<![\w])" + escaped + r"(?![\w])")
        _NAME_TOKEN_RE_CACHE[name] = pat
    return [(m.start() + 1, m.end()) for m in pat.finditer(snippet)]

def _location_overlaps_token(
    start_column: int | None,
    end_column: int | None,
    token_start: int,
    token_end: int,
) -> bool:
    if start_column is None or end_column is None:
        return False
    return not (end_column < token_start or start_column > token_end)

def _location_tightly_matches_any_token(
    loc: Location | None,
    token_spans: list[tuple[int, int]],
) -> bool:
    if loc is None or loc.start_column is None or loc.end_column is None:
        return False
    for token_start, token_end in token_spans:
        if not _location_overlaps_token(loc.start_column, loc.end_column, token_start, token_end):
            continue
        token_width = max(1, token_end - token_start + 1)
        width = _column_width(loc.start_column, loc.end_column)
        if width <= token_width + 2:
            return True
    return False

def _location_covers_call_expression(
    loc: Location | None,
    token_spans: list[tuple[int, int]],
) -> bool:
    if loc is None or loc.start_column is None or loc.end_column is None:
        return False
    for token_start, token_end in token_spans:
        if loc.start_column <= token_start and loc.end_column > token_end:
            return True
    return False

def _column_width(start_column: int | None, end_column: int | None) -> int:
    if start_column is None or end_column is None:
        return 0
    return max(0, end_column - start_column + 1)

def _column_distance_to_token(
    start_column: int | None,
    end_column: int | None,
    token_start: int,
    token_end: int,
) -> int:
    if start_column is None or end_column is None:
        return 999
    if _location_overlaps_token(start_column, end_column, token_start, token_end):
        return 0
    if end_column < token_start:
        return token_start - end_column
    return start_column - token_end

def _first_call_argument_span(file_path: str, line: int, func_name: str) -> tuple[int, int] | None:
    source_line = _read_source_line_raw(file_path, line)
    if not source_line:
        return None
    call_start = _find_call_start(source_line, func_name)
    if call_start is None:
        return None
    open_index = source_line.find("(", call_start)
    if open_index < 0:
        return None
    arg_start = open_index + 1
    while arg_start < len(source_line) and source_line[arg_start].isspace():
        arg_start += 1
    if arg_start >= len(source_line):
        return None
    depth = 0
    arg_end = arg_start
    for index in range(arg_start, len(source_line)):
        char = source_line[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                arg_end = index
                break
            depth -= 1
        elif char == "," and depth == 0:
            arg_end = index
            break
    else:
        arg_end = len(source_line)
    while arg_end > arg_start and source_line[arg_end - 1].isspace():
        arg_end -= 1
    if arg_end <= arg_start:
        return None
    return arg_start + 1, arg_end

def _find_call_start(source_line: str, func_name: str) -> int | None:
    escaped = re.escape(func_name)
    pattern = re.compile(r"(?<![\w])" + escaped + r"\s*\(")
    match = pattern.search(source_line)
    if match:
        return match.start()
    terminal = _terminal_identifier(func_name)
    if terminal and terminal != func_name:
        escaped_terminal = re.escape(terminal)
        pattern = re.compile(r"(?<![\w])" + escaped_terminal + r"\s*\(")
        match = pattern.search(source_line)
        if match:
            return match.start()
    return None

def _sink_argument_rank_key(node: Node) -> tuple[int, int, str]:
    loc = node.location
    width = _column_width(loc.start_column if loc else None, loc.end_column if loc else None)
    type_priority = {
        NodeType.PROPAGATION: 0,
        NodeType.PARAMETER: 1,
        NodeType.CALL_SITE: 2,
        NodeType.BREAKPOINT: 3,
        NodeType.SOURCE: 4,
        NodeType.SINK: 5,
        NodeType.METHOD: 6,
        NodeType.UNKNOWN: 7,
    }
    return (type_priority.get(node.type, 8), width, node.id)

def _line_distance(target: int, start: int, end: int) -> int:
    if start <= target <= end:
        return 0
    if target < start:
        return start - target
    return target - end

def _read_source_line(file_path: str, line: int) -> str:
    return _read_source_line_raw(file_path, line).strip()

def _read_source_line_raw(file_path: str, line: int) -> str:
    if line <= 0:
        return ""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
            for current, text in enumerate(handle, start=1):
                if current == line:
                    return text.rstrip("\n")
    except OSError:
        return ""
    return ""

def _terminal_identifier(text: str) -> str | None:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = cleaned.rstrip(")")
    if "(" in cleaned:
        cleaned = cleaned.split("(", 1)[0]
    if "." in cleaned:
        cleaned = cleaned.rsplit(".", 1)[-1]
    if "[" in cleaned:
        cleaned = cleaned.split("[", 1)[0]
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", cleaned)
    return match.group(0) if match else None

def _call_target_name(text: str) -> str | None:
    if not text or "(" not in text:
        return None
    return _terminal_identifier(text)

def _node_matches_name_semantically(node: Node, name: str) -> bool:
    label = node.label or ""
    if label == name:
        return True
    if _terminal_identifier(label) == name:
        return True
    if _call_target_name(label) == name:
        return True
    return False

def _source_context_has_external_input_hint(node: Node | None) -> bool:
    if node is None:
        return False
    text = " ".join(
        part
        for part in (
            node.label,
            node.context_snippet,
            node.scope_name,
        )
        if part
    ).lower()
    return any(hint in text for hint in _EXTERNAL_INPUT_HINTS)

def _missing_match_record(spec: TaintSpec, *, role: str | None) -> dict[str, object]:
    return {
        "role": role or "",
        "spec_kind": spec.kind.value,
        "spec_value": spec.value,
        "spec_file": spec.file or "",
        "spec_line": spec.line,
        "spec_group": spec.group or "",
        "node_id": None,
        "exists_in_graph": False,
        "status": "missing",
        "match_kind": "missing",
        "line_distance": None,
        "fallback_used": False,
        "reason": "rule did not match any graph node",
    }

def _match_quality_for_node(
    node: Node | None,
    spec: TaintSpec,
) -> tuple[str, str, str, int | None]:
    if node is None:
        return "invalid", "raw_location", "matched raw id does not exist in graph", None

    if spec.kind == TaintSpecKind.LOCATION:
        return "exact", "location", "location id exists in graph", 0

    exact_symbol = _node_symbol_matches_spec(node, spec)
    loc = node.location
    if spec.file or spec.line is not None:
        if loc is None:
            return "fuzzy", "no_location", "matched node has no location for requested file/line rule", None
        if spec.file and not _file_matches(loc.file_path, spec.file):
            return "fuzzy", "file_mismatch", "matched node file differs from rule file", None
        if spec.line is not None:
            distance = _line_distance(spec.line, loc.start_line, loc.end_line)
            if distance == 0:
                if exact_symbol:
                    return "exact", "exact_file_line_symbol", "rule matched node at requested file and line", 0
                return "fuzzy", "exact_line_context", "rule matched by context on requested line, not exact node symbol", 0
            if distance <= _MAX_LINE_DRIFT:
                return "nearby", "nearby_file_line", "rule matched via nearby file/line fallback", distance
            return "nearby", "same_scope_or_source_line_fallback", "rule matched after large frontend line/span drift", distance

    if exact_symbol:
        return "exact", "symbol", "rule matched node symbol or call target", None
    return "fuzzy", "context", "rule matched context snippet rather than exact node symbol", None

def _node_is_exact_sink_argument(node: Node, spec: TaintSpec) -> bool:
    if spec.kind not in {TaintSpecKind.FUNCTION, TaintSpecKind.NAME}:
        return False
    loc = node.location
    if loc is None:
        return False
    if spec.file and not _file_matches(loc.file_path, spec.file):
        return False
    if spec.line is not None and not (loc.start_line <= spec.line <= loc.end_line):
        return False
    line = spec.line if spec.line is not None else loc.start_line
    span = _first_call_argument_span(loc.file_path, line, spec.value)
    if span is None:
        return False
    return _location_overlaps_token(loc.start_column, loc.end_column, span[0], span[1])

def _node_is_exact_sink_call(node: Node, spec: TaintSpec) -> bool:
    if spec.kind not in {TaintSpecKind.FUNCTION, TaintSpecKind.NAME}:
        return False
    loc = node.location
    if loc is None:
        return False
    if node.type not in {NodeType.SINK, NodeType.CALL_SITE, NodeType.BREAKPOINT, NodeType.PROPAGATION}:
        return False
    if spec.file and not _file_matches(loc.file_path, spec.file):
        return False
    if spec.line is not None and not (loc.start_line <= spec.line <= loc.end_line):
        return False
    line = spec.line if spec.line is not None else loc.start_line
    line_text = _read_source_line_raw(loc.file_path, line)
    if _snippet_contains_call(line_text, spec.value):
        return True
    return bool(node.context_snippet and _snippet_contains_call(node.context_snippet, spec.value))

def _node_symbol_matches_spec(node: Node, spec: TaintSpec) -> bool:
    if spec.kind == TaintSpecKind.NAME:
        return (
            _node_matches_name_semantically(node, spec.value)
            or _node_tightly_matches_name_token(node, spec.value)
            or _node_expression_matches_spec(node, spec)
        )
    if spec.kind == TaintSpecKind.FUNCTION:
        return _label_matches_function(node, spec.value)
    if spec.kind == TaintSpecKind.FILE:
        return bool(node.location and _file_matches(node.location.file_path, spec.value))
    return False

def _node_expression_matches_spec(node: Node, spec: TaintSpec) -> bool:
    value = (spec.value or "").strip()
    if not value or not any(char in value for char in ".([\"'"):
        return False
    return bool(node.context_snippet and value in node.context_snippet)

def _node_tightly_matches_name_token(node: Node, name: str) -> bool:
    loc = node.location
    snippet = node.context_snippet or ""
    if snippet.strip() == name and node.label in {"<dataflow_node>", name}:
        return True
    if loc is not None:
        line_text = _read_source_line_raw(loc.file_path, loc.start_line)
        if _location_tightly_matches_any_token(loc, _name_token_spans(line_text, name)):
            return True
    return _location_tightly_matches_any_token(loc, _name_token_spans(snippet, name))

def _node_label_is_consistent_with_snippet(node: Node) -> bool:
    snippet = node.context_snippet or ""
    if not snippet:
        return False
    label = node.label or ""
    terminal = _terminal_identifier(label)
    if not terminal:
        return True
    if label == "<dataflow_node>":
        return True
    if _snippet_contains_name_token(snippet, terminal):
        return True
    return bool(label and _snippet_contains_call(snippet, label))

def _file_matches(node_file: str, spec_file: str) -> bool:


    nf = node_file.replace("\\", "/")
    sf = spec_file.replace("\\", "/")

    if nf == sf:
        return True


    nf_strip = nf.lstrip("./")
    sf_strip = sf.lstrip("./")

    if nf_strip == sf_strip:
        return True

    sep_sf = "/" + sf_strip
    sep_nf = "/" + nf_strip
    if nf.endswith(sep_sf) or nf.endswith(sf_strip):
        return True
    if sf.endswith(sep_nf) or sf.endswith(nf_strip):
        return True






    if ("/" + sf_strip) in nf:
        return True
    if ("/" + nf_strip) in sf:
        return True


    try:
        nf_path = Path(node_file)
        sf_path = Path(spec_file)
        if nf_path.is_absolute() and not sf_path.is_absolute():

            sf_parts = sf_path.parts
            nf_parts = nf_path.parts
            if len(sf_parts) <= len(nf_parts):
                return nf_parts[-len(sf_parts):] == sf_parts
        elif sf_path.is_absolute() and not nf_path.is_absolute():
            nf_parts = nf_path.parts
            sf_parts = sf_path.parts
            if len(nf_parts) <= len(sf_parts):
                return sf_parts[-len(nf_parts):] == nf_parts
    except Exception:
        pass

    return False

def _location_str(node: Node) -> str:

    loc = node.location
    if loc is None:
        return ""
    sc = loc.start_column if loc.start_column is not None else 0
    ec = loc.end_column if loc.end_column is not None else 0
    return f"{loc.file_path}:{loc.start_line}:{sc}:{loc.end_line}:{ec}"

_CODEQL_LOC_RE = re.compile(r"^.+:\d+:\d+:\d+:\d+$")

def _is_codeql_five_part_location(s: str) -> bool:
    if not s or s.startswith("prop_call_"):
        return False
    return bool(_CODEQL_LOC_RE.match(s))
