from __future__ import annotations

from pathlib import Path

import yaml

from core.config.logging import logger

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG: Path = _REPO_ROOT / "default_setting" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_file():
        logger.warning("Config file not found: %s - using empty defaults.", cfg_path)
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        logger.warning("Config root must be a mapping: %s", cfg_path)
        return {}
    return raw


def repo_root() -> Path:
    return _REPO_ROOT
