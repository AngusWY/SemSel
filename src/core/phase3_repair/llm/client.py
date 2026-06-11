from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

_DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "default_setting" / "config.yaml"


class LLMClient:
    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg = Path(config_path) if config_path else _DEFAULT_CONFIG
        with cfg.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}

        versions_cfg = config.get("versions") if isinstance(config.get("versions"), dict) else {}
        api_cfg = config.get("api") if isinstance(config.get("api"), dict) else {}
        llm_cfg = config.get("llm") or {}
        self.model = str(
            llm_cfg.get("model")
            or api_cfg.get("model")
            or versions_cfg.get("llm_model")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()
        api_key = str(
            llm_cfg.get("api_key")
            or api_cfg.get("api_key")
            or _api_key_from_config(config)
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        base_url = (
            llm_cfg.get("base_url")
            or api_cfg.get("base_url")
            or config.get("api_base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or None
        )
        self.timeout_seconds = float(
            llm_cfg.get("timeout_seconds")
            or llm_cfg.get("request_timeout")
            or 1800
        )
        self.temperature = float(llm_cfg.get("temperature", 0.0) or 0.0)
        self.max_retries = int(llm_cfg.get("max_retries", 3) or 3)
        self.transient_retries = int(llm_cfg.get("transient_retries", 1) or 1)
        self.max_tokens = int(
            llm_cfg.get("max_tokens")
            or llm_cfg.get("max_completion_tokens")
            or 4096
        )

        if not api_key:
            raise ValueError(f"LLMClient: api_key is required in {cfg}")
        if not self.model:
            raise ValueError(
                f"LLMClient: model is required in {cfg} "
                "or OPENAI_MODEL in the environment"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "timeout": self.timeout_seconds,
        }
        if response_format in {"json", "json_object"}:
            kwargs["response_format"] = {"type": "json_object"}
        if self.max_tokens > 0:
            kwargs["max_tokens"] = self.max_tokens

        client = self.client
        if hasattr(client, "with_options"):
            client = client.with_options(
                timeout=self.timeout_seconds,
                max_retries=self.max_retries,
            )
        response = self._create_with_retry(client, **kwargs)
        payload = _minimal_chat_payload(response)
        if payload is not None:
            return payload
        if hasattr(response, "model_dump_json"):
            return json.loads(response.model_dump_json())
        if hasattr(response, "model_dump"):
            return response.model_dump()
        raise TypeError(f"Unsupported OpenAI response object: {type(response).__name__}")

    def _create_with_retry(self, client, **kwargs):
        attempts = max(1, self.transient_retries + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt == attempts - 1:
                    break
                time.sleep(min(2 ** attempt, 8))
        assert last_exc is not None
        raise last_exc


def _minimal_chat_payload(
    response: Any,
) -> dict[str, Any] | None:


    choices = _get_field(response, "choices")
    if not choices:
        return None
    first_choice = choices[0]
    message = _get_field(first_choice, "message")
    if message is None:
        return None
    content = _get_field(message, "content")
    if content is None:
        return None
    payload: dict[str, Any] = {
        "choices": [{"message": {"content": content}}],
    }
    finish_reason = _get_field(first_choice, "finish_reason")
    if finish_reason is not None:
        payload["choices"][0]["finish_reason"] = finish_reason
    return payload


def _api_key_from_config(config: dict) -> str:
    value = config.get("api_key")
    if isinstance(value, dict):
        hardcoded = str(value.get("hardcoded") or "").strip()
        if hardcoded:
            return hardcoded
        if value.get("use_system_default", True):
            return os.environ.get("OPENAI_API_KEY") or ""
        return ""
    return str(value or "").strip()


def _get_field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)
