from __future__ import annotations

import shutil
from pathlib import Path


def cleanup_codeql_project_databases(
    project_dir: Path,
    *,
    keep_recent: int = 2,
    dry_run: bool = False,
) -> int:
    if keep_recent < 1:
        keep_recent = 1
    if not project_dir.is_dir():
        return 0

    children = [path for path in project_dir.iterdir() if path.is_dir()]
    database_dirs = sorted(
        [path for path in children if _is_codeql_database_dir(path)],
        key=_cache_mtime,
        reverse=True,
    )
    protected = {path.name for path in database_dirs[:keep_recent]}
    stale_databases = [path for path in database_dirs if path.name not in protected]
    stale_database_names = {path.name for path in stale_databases}

    stale_attached = [
        path
        for path in children
        if any(
            path.name.startswith(f"{database_name}_query")
            or path.name.startswith(f"{database_name}_verify")
            or path.name.startswith(f"{database_name}_workspace")
            for database_name in stale_database_names
        )
    ]

    deleted = 0
    for path in [*stale_attached, *stale_databases]:
        if not dry_run:
            shutil.rmtree(path, ignore_errors=True)
        deleted += 1
    return deleted


def _is_codeql_database_dir(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("database_")
        and "_query_" not in name
        and not name.endswith("_query")
        and not name.endswith("_verify")
    )


def _cache_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
