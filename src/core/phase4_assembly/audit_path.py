from __future__ import annotations

from collections import defaultdict
import re
from typing import Any


def build_audit_path_selection(
    paths: list[list],
    *,
    max_reported_chains: int | None = None,
) -> dict:
    clean_paths = [_clean_path_nodes(path) for path in paths if path]
    clean_paths = [path for path in clean_paths if _is_reportable_audit_path(path)]
    clean_paths = _dedupe_paths(clean_paths)
    clean_paths.sort(key=_audit_path_quality_key, reverse=True)
    if max_reported_chains is not None and max_reported_chains > 0:
        clean_paths = clean_paths[:max_reported_chains]
    summaries = [_audit_path_summary(index, path) for index, path in enumerate(clean_paths, 1)]
    return {
        "primary": summaries[0] if summaries else {},
        "reported_chains": clean_paths,
        "summaries": summaries,
    }


def audit_path_display_role(node, path: list, step: int) -> str:
    return _display_role(node, path, step)


def audit_path_node_brief(node) -> str:
    return _node_brief(node)


def audit_path_key_evidence_items(path: list) -> list[dict[str, Any]]:
    return _key_evidence_items(path)


def audit_path_role_sections(path: list, *, suffix: str = "") -> list[str]:
    return _role_sections(path, suffix=suffix)


def audit_path_missing_binding_markdown(path: list) -> list[str]:
    return _missing_binding_markdown(path)


def _audit_path_summary(path_index: int, path: list) -> dict:
    return {
        "path_index": path_index,
        "path": path,
        "source": _node_brief(_first_role_node(path, "source")) if path else "",
        "sink": _node_brief(_first_role_node(path, "sink", reverse=True)) if path else "",
        "key_evidence": _key_evidence_items(path),
        "missing_bindings": _missing_binding_pairs(path),
    }


def _clean_path_nodes(path) -> list:
    cleaned = []
    for node in path:
        if _is_noise_node(node):
            continue
        _append_node(cleaned, node)
    if not cleaned:
        return list(path)
    cleaned = _prefer_dangerous_call_sink(cleaned)
    return _ensure_endpoint_roles(cleaned)


def _prefer_dangerous_call_sink(path: list) -> list:
    if len(path) < 2:
        return path
    last = path[-1]
    if _is_dangerous_sink_call(last):
        return path
    for index in range(len(path) - 2, -1, -1):
        node = path[index]
        if _is_dangerous_sink_call(node):
            return path[: index + 1]
    return path


def _is_dangerous_sink_call(node) -> bool:
    text = _logic_code(node)
    symbol = str(getattr(node, "symbol", "") or "").lower()
    return any(
        token in text or token in symbol
        for token in (
            "executequery",
            "executeupdate",
            "execute(",
            "sendmessage",
            "internetaddress",
            "resolvefile",
            "class.forname",
            "newinstance",
            "fileoutputstream",
            "objectinputstream",
            "readobject",
            "runtime.getruntime().exec",
            "processbuilder",
            "popen",
            "subprocess.",
            "eval(",
            "exec(",
            "pickle.loads",
        )
    )


def _is_reportable_audit_path(path: list) -> bool:
    if not path:
        return False
    if _first_role_node(path, "source") is None or _first_role_node(path, "sink", reverse=True) is None:
        return False
    if _is_internal_temp_delete_cleanup(path):
        return False
    if _is_delete_sink_without_target_binding(path):
        return False
    return True


def _is_internal_temp_delete_cleanup(path: list) -> bool:
    sink = _first_role_node(path, "sink", reverse=True)
    sink_text = _logic_code(sink) if sink is not None else ""
    if "delete(" not in sink_text and ".delete" not in sink_text:
        return False
    text = " ".join(_logic_code(node) for node in path)
    if not any(token in text for token in ("createtempdirectory", "createtempfile")):
        return False
    target = _delete_target_symbol(sink_text)
    if target and _has_temp_creation_binding(path, path.index(sink), target):
        return True
    return not any(
        token in text
        for token in (
            "getoptions",
            "outputfolder\")",
            "outputfolder']",
            "outputfolder\"]",
            "getparameter",
            "@queryparam",
            "@formparam",
            "@pathparam",
        )
    )


def _is_delete_sink_without_target_binding(path: list) -> bool:
    sink = _first_role_node(path, "sink", reverse=True)
    if sink is None:
        return False
    sink_text = _logic_code(sink)
    if "delete(" not in sink_text and ".delete" not in sink_text:
        return False
    target = _delete_target_symbol(sink_text)
    if not target:
        return False
    sink_index = path.index(sink)
    return not _has_prior_target_binding(path, sink_index, target)


def _delete_target_symbol(sink_text: str) -> str:
    for pattern in (
        r"new\s+file\s*\(\s*([a-z_][a-z0-9_]*)\s*\)\s*\.delete",
        r"\b([a-z_][a-z0-9_]*)\s*\.delete\s*\(",
    ):
        match = re.search(pattern, sink_text)
        if match:
            return match.group(1)
    return ""


def _has_prior_target_binding(path: list, sink_index: int, target: str) -> bool:
    wanted = target.lower()
    for node in path[:sink_index]:
        code = _logic_code(node)
        if not re.search(rf"\b{re.escape(wanted)}\b", code):
            continue
        role = _node_role(node)
        if role == "source" or "=" in code or "return " in code:
            return True
    return False


def _has_temp_creation_binding(path: list, sink_index: int, target: str) -> bool:
    wanted = target.lower()
    for node in path[:sink_index]:
        code = _logic_code(node)
        if not re.search(rf"\b{re.escape(wanted)}\b", code):
            continue
        if "=" not in code:
            continue
        if "createtempdirectory" in code or "createtempfile" in code:
            return True
    return False


def _dedupe_paths(paths: list[list]) -> list[list]:
    kept_by_signature: dict[tuple[tuple[str, str, int, str], ...], list] = {}
    order: list[tuple[tuple[str, str, int, str], ...]] = []
    for path in paths:
        signature = _logic_signature(path) or _endpoint_signature(path) or _exact_signature(path)
        similar_signature = _similar_kept_signature(path, kept_by_signature, order)
        if similar_signature is not None:
            if _audit_path_quality_key(path) > _audit_path_quality_key(kept_by_signature[similar_signature]):
                kept_by_signature[similar_signature] = path
            continue
        if signature not in kept_by_signature:
            kept_by_signature[signature] = path
            order.append(signature)
            continue
        if _audit_path_quality_key(path) > _audit_path_quality_key(kept_by_signature[signature]):
            kept_by_signature[signature] = path
    return [kept_by_signature[signature] for signature in order]


def _similar_kept_signature(
    path: list,
    kept_by_signature: dict[tuple[tuple[str, str, int, str], ...], list],
    order: list[tuple[tuple[str, str, int, str], ...]],
) -> tuple[tuple[str, str, int, str], ...] | None:
    endpoint = _endpoint_signature(path)
    logic = set(_logic_signature(path))
    if not endpoint or not logic:
        return None
    for signature in order:
        existing = kept_by_signature[signature]
        if _endpoint_signature(existing) != endpoint:
            continue
        existing_logic = set(_logic_signature(existing))
        if not existing_logic:
            continue
        if logic <= existing_logic or existing_logic <= logic:
            return signature
    return None


def _audit_path_quality_key(path: list) -> tuple[int, int, int, int]:
    return (
        -_branch_noise_score(path),
        _audit_path_signal_score(path),
        -len(_missing_binding_pairs(path)),
        -_low_value_step_count(path),
        -len(path),
    )


def _audit_path_signal_score(path: list) -> int:
    score = 0
    for index, node in enumerate(path, 1):
        role = _display_role(node, path, index)
        code = _logic_code(node)
        if role in {"source", "sink"}:
            score += 4
        if _is_informative_propagation(node):
            score += 2
        if "=" in code:
            score += 2
        if "(" in code:
            score += 1
        if any(
            token in code
            for token in (
                ".set",
                ".get",
                "retrieve",
                "build",
                "create",
                "import",
                "invite",
                "save",
                "send",
                "resolve",
                "string.format",
            )
        ):
            score += 3
    return score


def _branch_noise_score(path: list) -> int:
    score = 0
    for node in path:
        code = _logic_code(node)
        if code.startswith(("if ", "for ", "while ", "switch ")):
            score += 4
        if any(token in code for token in ("len(", "size()", "max_", "min_", ">=", "<=", "local_socket")):
            score += 2
    return score


def _low_value_step_count(path: list) -> int:
    count = 0
    for node in path:
        code = _logic_code(node)
        if code in {"string", "long", "boolean", "map", "list", "value"}:
            count += 1
        elif not _is_informative_propagation(node) and _node_role(node) == "propagation":
            count += 1
    return count


def _endpoint_signature(path: list) -> tuple[tuple[str, str, int, str], ...]:
    source = _first_role_node(path, "source")
    sink = _first_role_node(path, "sink", reverse=True)
    if source is None or sink is None:
        return tuple()
    return (
        _endpoint_signature_item("source", source),
        _endpoint_signature_item("sink", sink),
    )


def _endpoint_signature_item(role: str, node) -> tuple[str, str, int, str]:
    return (
        role,
        str(getattr(node, "file_path", "")),
        int(getattr(node, "line_number", 0) or 0),
        _logic_code(node),
    )


def _logic_signature(path: list) -> tuple[tuple[str, str, int, str], ...]:
    signature: list[tuple[str, str, int, str]] = []
    for step, node in enumerate(path, 1):
        role = _display_role(node, path, step)
        if role not in {"source", "sink"} and not _is_informative_propagation(node):
            continue
        code = _logic_code(node)
        if not code:
            continue
        signature.append((
            role,
            str(getattr(node, "file_path", "")),
            int(getattr(node, "line_number", 0) or 0),
            code,
        ))
    return tuple(signature)


def _exact_signature(path: list) -> tuple[tuple[str, str, int, str], ...]:
    return tuple(
        (
            _display_role(node, path, index + 1),
            str(getattr(node, "file_path", "")),
            int(getattr(node, "line_number", 0) or 0),
            _logic_code(node),
        )
        for index, node in enumerate(path)
    )


def _ensure_endpoint_roles(path: list) -> list:
    if not path:
        return []
    updated = list(path)
    for index, node in enumerate(updated):
        if index == 0:
            updated[index] = node.model_copy(update={"chain_role": "source", "node_type": "source"})
        elif index == len(updated) - 1:
            updated[index] = node.model_copy(update={"chain_role": "sink", "node_type": "sink"})
        elif _node_role(node) in {"source", "sink"}:
            updated[index] = node.model_copy(update={"chain_role": "propagation", "node_type": "propagation"})
    return updated


def _is_noise_node(node) -> bool:
    code = " ".join(str(getattr(node, "code_snippet", "") or "").split())
    if not code:
        return True
    lower = code.lower()
    if lower in {"<dataflow_node>", "dataflow_node", "name", "call", "value"}:
        return True
    symbol = str(getattr(node, "symbol", "") or "").strip().lower()
    if _node_role(node) == "propagation" and symbol in {"<dataflow_node>", "dataflow_node"}:
        return True
    if lower.startswith(("stdout=", "stderr=", "cwd=", "timeout=", "headers=")):
        return True
    return False


def _logic_code(node) -> str:
    code = " ".join(str(getattr(node, "code_snippet", "") or "").split())
    if not code:
        code = " ".join(str(getattr(node, "symbol", "") or "").split())
    return code.lower()


def _append_node(path: list, node) -> None:
    identity = _node_identity(node)
    if all(_node_identity(existing) != identity for existing in path):
        path.append(node)


def _first_role_node(path: list, role: str, *, reverse: bool = False):
    items = list(enumerate(path, 1))
    if reverse:
        items.reverse()
    for step, node in items:
        if _display_role(node, path, step) == role:
            return node
    return None


def _display_role(node, path: list, step: int) -> str:
    role = str(getattr(node, "chain_role", "") or getattr(node, "node_type", "") or "").lower()
    if role in {"source", "sink", "propagation"}:
        return role
    if step == 1:
        return "source"
    if step == len(path):
        return "sink"
    return "propagation"


def _node_identity(node) -> tuple[str, int, str, str]:
    return (
        str(getattr(node, "file_path", "")),
        int(getattr(node, "line_number", 0) or 0),
        str(getattr(node, "node_id", "")),
        str(getattr(node, "code_snippet", "")),
    )


def _node_brief(node) -> str:
    if node is None:
        return ""
    location = _node_location(node)
    snippet = _escape_table_cell(" ".join((getattr(node, "code_snippet", "") or "").split()))
    symbol = _escape_table_cell(getattr(node, "symbol", None) or getattr(node, "node_id", ""))
    return f"`{location}` `{symbol}`: {snippet}"


def _key_evidence_items(path: list) -> list[dict[str, Any]]:
    if not path:
        return []
    selected = []
    source = _first_role_node(path, "source")
    sink = _first_role_node(path, "sink", reverse=True)
    for label, node in (("source", source), ("sink", sink)):
        if node is not None:
            selected.append({"label": label, "node": node, "reason": label})
    endpoint_keys = {
        _node_identity(node)
        for node in (source, sink)
        if node is not None
    }
    for node in path:
        if _node_identity(node) in endpoint_keys:
            continue
        if _is_informative_propagation(node):
            selected.insert(-1 if sink is not None else len(selected), {
                "label": "propagation",
                "node": node,
                "reason": "data handoff",
            })
        if len(selected) >= 5:
            break
    return selected


def _is_informative_propagation(node) -> bool:
    code = " ".join((getattr(node, "code_snippet", "") or "").split())
    if not code:
        return False
    return any(token in code for token in ("=", "return ", "(", "[", ".", "->"))


def _role_sections(path: list, *, suffix: str = "") -> list[str]:
    grouped: dict[str, list] = defaultdict(list)
    for step, node in enumerate(path, 1):
        grouped[_display_role(node, path, step)].append(node)

    title_suffix = f" - {suffix}" if suffix else ""
    lines: list[str] = []
    for role, title in (("source", "Source"), ("propagation", "Propagation"), ("sink", "Sink")):
        nodes = grouped.get(role, [])
        if not nodes:
            continue
        lines.extend([f"### {title}{title_suffix}", ""])
        for node in nodes:
            lines.append(f"- {_node_brief(node)}")
        lines.append("")
    return lines


def _has_prior_binding(path: list, index: int, symbol: str) -> bool:
    wanted = symbol.lower()
    for node in path[:index]:
        code = str(getattr(node, "code_snippet", "") or "").lower()
        if re.search(rf"\b{re.escape(wanted)}\b", code):
            return True
    return False


def _missing_binding_pairs(path: list) -> list[dict[str, str]]:
    missing: list[dict[str, str]] = []
    for index, node in enumerate(path):
        role = _display_role(node, path, index + 1)
        if role == "source":
            continue
        for symbol in sorted(_required_node_symbols(node)):
            if not _has_prior_binding(path, index, symbol):
                missing.append({"symbol": symbol, "location": _node_location(node)})
    return missing[:8]


def _missing_binding_markdown(path: list) -> list[str]:
    missing = _missing_binding_pairs(path)
    if not missing:
        return []
    lines = ["### Binding Notes", ""]
    for item in missing:
        lines.append(f"- `{item['symbol']}` first appears near `{item['location']}`.")
    lines.append("")
    return lines


def _required_node_symbols(node) -> set[str]:
    role = _node_role(node)
    if role == "source":
        return set()
    symbol = getattr(node, "symbol", "") or ""
    terms = _identifier_terms(symbol)
    return {term for term in terms if len(term) >= 3}


def _identifier_terms(text: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or "")
        if token.lower() not in {"self", "cls", "none", "true", "false", "return"}
    }


def _escape_table_cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def _node_location(node) -> str:
    if not getattr(node, "file_path", ""):
        return "unknown:0"
    end_line = getattr(node, "end_line", None)
    line_number = getattr(node, "line_number", 0)
    if end_line is not None and end_line != line_number:
        return f"{node.file_path}:{line_number}-{end_line}"
    return f"{node.file_path}:{line_number}"


def _node_role(node) -> str:
    role = str(getattr(node, "chain_role", None) or getattr(node, "node_type", None) or "propagation").lower()
    if "source" in role:
        return "source"
    if "sink" in role:
        return "sink"
    return "propagation"
