from __future__ import annotations

import json
import re
from typing import Any


def _relation_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
    support_node_ids = payload.get("support_node_ids", [])
    if not isinstance(support_node_ids, list):
        support_node_ids = []
    shared_support_node_ids = [
        str(item)
        for item in support_node_ids
        if str(item)
    ]
    if isinstance(payload.get("relations"), list):
        relations = [
            dict(item)
            for item in payload["relations"][:3]
            if isinstance(item, dict)
        ]
        if relations:
            if shared_support_node_ids:
                for relation in relations:
                    relation.setdefault("support_node_ids", shared_support_node_ids)
            return relations
    if isinstance(payload.get("relation"), dict):
        relation = dict(payload["relation"])
        if shared_support_node_ids:
            relation.setdefault("support_node_ids", shared_support_node_ids)
        return [relation]
    if any(key in payload for key in ("kind", "source_id", "target_id")):
        relation = {
            key: payload[key]
            for key in ("kind", "source_id", "target_id")
            if key in payload
        }
        if shared_support_node_ids:
            relation["support_node_ids"] = shared_support_node_ids
        if "kind" in relation and "source_id" in relation:
            return [relation]
    return []


def _extract_payload(response: Any) -> dict[str, Any]:
    if isinstance(response, str):
        parsed = _parse_json_object(response)
        if not isinstance(parsed, dict):
            raise ValueError("LLM response JSON is not an object")
        return parsed
    if not isinstance(response, dict):
        raise TypeError(f"unsupported LLM response type {type(response).__name__}")
    choices = response.get("choices")
    if choices:
        content = choices[0].get("message", {}).get("content", "")
        parsed = _parse_json_object(content)
        if not isinstance(parsed, dict):
            raise ValueError("LLM message JSON is not an object")
        return parsed
    return response


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    decoder = json.JSONDecoder(strict=False)
    try:
        payload, _end = decoder.raw_decode(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        payload, _end = decoder.raw_decode(fenced.group(1).strip())
        if isinstance(payload, dict):
            return payload
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        payload, _end = decoder.raw_decode(text[start : end + 1])
        if isinstance(payload, dict):
            return payload
    raise ValueError("LLM response content is not a JSON object")


def _raw_response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    try:
        return json.dumps(response, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(response)
