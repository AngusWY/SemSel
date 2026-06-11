import os
import shutil
from pathlib import Path

from core.frontend.base import EngineAdapter
from core.frontend.codeql import CodeQLAdapter
from core.config.loader import repo_root


def _resolve_repo_relative_path(path_value: str | None, default: str) -> str:
    raw = path_value or default
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    return str((repo_root() / path).resolve())


def create_adapter(cfg: dict) -> EngineAdapter:
    return _create_codeql_adapter(cfg)


def _create_codeql_adapter(cfg: dict) -> CodeQLAdapter:
    paths_cfg = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
    codeql_cfg = cfg.get("codeql") or {}
    cq_bin = (
        paths_cfg.get("codeql_bin")
        or codeql_cfg.get("binary_path")
        or codeql_cfg.get("bin")
        or os.environ.get("CODEQL_BIN")
        or shutil.which("codeql")
    )

    if not cq_bin or not Path(cq_bin).exists():
        raise RuntimeError(
            f"CodeQL binary not found at {cq_bin}. "
            "Install CodeQL or configure codeql.bin in config.yaml."
        )

    try:
        return CodeQLAdapter(
            codeql_bin=cq_bin,
            cache_dir=_resolve_repo_relative_path(
                paths_cfg.get("codeql_cache_dir") or codeql_cfg.get("cache_dir"),
                ".break_cache/codeql",
            ),
            search_path=_resolve_repo_relative_path(
                paths_cfg.get("codeql_search_path") or codeql_cfg.get("search_path"),
                ".break_cache/codeql-repo",
            ),
            ram_mb=codeql_cfg.get("ram_mb"),
            threads=codeql_cfg.get("threads"),
            allow_installation_anywhere=codeql_cfg.get("allow_installation_anywhere", True),
            refresh_cache=bool(codeql_cfg.get("refresh_cache", False)),
            bounded_parse=bool(codeql_cfg.get("bounded_parse", True)),
            bounded_line_window=int(codeql_cfg.get("bounded_line_window", 600)),
            bounded_expansion_rounds=int(codeql_cfg.get("bounded_expansion_rounds", 2)),
            bounded_max_nodes=int(codeql_cfg.get("bounded_max_nodes", 20_000)),
            bounded_max_edges=int(codeql_cfg.get("bounded_max_edges", 80_000)),
        )
    except Exception as exc:
        raise RuntimeError(f"CodeQLAdapter initialization failed: {exc}.") from exc
