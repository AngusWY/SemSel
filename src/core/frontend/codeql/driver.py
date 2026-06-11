import hashlib
import os
import json
import shutil
import subprocess
from pathlib import Path

from core.config.logging import logger
from core.frontend.codeql.cache_policy import cleanup_codeql_project_databases


class CodeQLDriver:
    _KEEP_RECENT_DATABASES_PER_PROJECT = 2

    def __init__(
        self,
        codeql_bin: str = "codeql",
        cache_dir: str = ".break_cache/codeql",
        search_path: str = ".break_cache/codeql-repo",
        ram_mb: int | None = None,
        threads: int | None = None,
        allow_installation_anywhere: bool = True,
        refresh_cache: bool = False,
    ) -> None:
        self.codeql_bin = codeql_bin
        self.cache_dir = Path(cache_dir).resolve()
        self.search_path = self._resolve_search_path(search_path)
        self.additional_packs = self._resolve_additional_packs(search_path)
        self.ram_mb = ram_mb
        self.threads = threads
        self.refresh_cache = refresh_cache
        self._base_env = os.environ.copy()
        if allow_installation_anywhere:
            self._base_env.setdefault("CODEQL_ALLOW_INSTALLATION_ANYWHERE", "true")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_database_path: Path | None = None
        self._codeql_version_cache: str | None = None

    def create_database(
        self,
        target_path: str,
        language: str = "python",
    ) -> Path:
        abs_target = Path(target_path).resolve()
        project_dir = self._project_cache_dir(abs_target)
        project_dir.mkdir(parents=True, exist_ok=True)
        cache_key = self._database_cache_key(abs_target, language)
        db_path = project_dir / f"database_{cache_key[:16]}"

        if (
            not self.refresh_cache
            and db_path.is_dir()
        ):
            self.last_database_path = db_path
            self._touch_cache_path(db_path)
            self._cleanup_project_cache(project_dir, protected_database=db_path)
            logger.info("CodeQLDriver: reusing cached database %s", db_path)
            return db_path

        if db_path.exists():
            shutil.rmtree(db_path, ignore_errors=True)

        command = [
            self.codeql_bin, "database", "create", str(db_path),
            f"--language={language}", "--source-root", str(abs_target), "--overwrite",
        ]
        command = self._with_resource_flags(command)
        self._run(command, cwd=abs_target.parent)
        db_path.mkdir(parents=True, exist_ok=True)
        self.last_database_path = db_path
        self._touch_cache_path(db_path)
        self._cleanup_project_cache(project_dir, protected_database=db_path)
        return db_path

    def run_queries(self, database_path: Path, nodes_query: str, edges_query: str) -> tuple[Path, Path]:
        query_hash = self._query_hash(nodes_query, edges_query)
        query_dir = database_path.parent / f"{database_path.name}_query_{query_hash[:16]}"
        query_dir.mkdir(parents=True, exist_ok=True)

        nodes_bqrs = query_dir / "nodes.bqrs"
        nodes_csv = query_dir / "nodes.csv"
        edges_bqrs = query_dir / "edges.bqrs"
        edges_csv = query_dir / "edges.csv"

        if (
            not self.refresh_cache
            and nodes_csv.is_file()
            and edges_csv.is_file()
            and self._csv_cache_files_complete(nodes_csv, edges_csv)
        ):
            self._touch_cache_path(query_dir)
            logger.info("CodeQLDriver: reusing cached graph CSVs %s", query_dir)
            return nodes_csv, edges_csv
        if not self.refresh_cache and nodes_csv.is_file() and edges_csv.is_file():
            logger.warning("CodeQLDriver: cached graph CSVs are incomplete or stale; rebuilding %s", query_dir)

        for p in [nodes_bqrs, nodes_csv, edges_bqrs, edges_csv]:
            if p.exists():
                p.unlink()

        nodes_run_cmd = [
            self.codeql_bin, "query", "run",
            "--database", str(database_path),
            "--search-path", str(self.search_path),
            "--output", str(nodes_bqrs), nodes_query,
        ]
        if self.additional_packs is not None:
            nodes_run_cmd[6:6] = ["--additional-packs", str(self.additional_packs)]
        nodes_run_cmd = self._with_resource_flags(nodes_run_cmd)
        self._run(nodes_run_cmd, cwd=Path(nodes_query).resolve().parent)
        self._run([
            self.codeql_bin, "bqrs", "decode",
            str(nodes_bqrs), "--format=csv", "--output", str(nodes_csv),
        ], cwd=query_dir)

        edges_run_cmd = [
            self.codeql_bin, "query", "run",
            "--database", str(database_path),
            "--search-path", str(self.search_path),
            "--output", str(edges_bqrs), edges_query,
        ]
        if self.additional_packs is not None:
            edges_run_cmd[6:6] = ["--additional-packs", str(self.additional_packs)]
        edges_run_cmd = self._with_resource_flags(edges_run_cmd)
        self._run(edges_run_cmd, cwd=Path(edges_query).resolve().parent)
        self._run([
            self.codeql_bin, "bqrs", "decode",
            str(edges_bqrs), "--format=csv", "--output", str(edges_csv),
        ], cwd=query_dir)

        return nodes_csv, edges_csv

    def _project_cache_dir(self, abs_target: Path) -> Path:
        project_name = self._sanitize_name(abs_target.name if abs_target.is_dir() else abs_target.stem)
        target_hash = hashlib.sha256(str(abs_target).encode()).hexdigest()[:8]
        return self.cache_dir / f"{project_name}_{target_hash}"

    def _sanitize_name(self, name: str) -> str:
        sanitized = "".join(c if c.isalnum() or c in {"_", "-"} else "_" for c in name)
        return sanitized.strip("_") or "unknown_project"

    def _resolve_search_path(self, configured_path: str) -> Path:
        configured = Path(configured_path).resolve()
        if not configured.exists():
            logger.warning(
                "CodeQLDriver: configured search path %s missing; keeping configured path without fallback.",
                configured,
            )
        return configured

    def _resolve_additional_packs(self, configured_path: str) -> Path | None:
        configured = Path(configured_path).resolve()
        if configured.exists():
            return configured






        logger.warning(
            "CodeQLDriver: additional packs %s missing; using CLI built-in packs only",
            configured,
        )
        return None

    def _run(self, command: list[str], cwd: Path) -> None:
        logger.info("CodeQLDriver: %s", " ".join(command))
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            env=self._base_env,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"CodeQL command failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}")
        if completed.stdout.strip():
            logger.debug(completed.stdout.strip())

    def _with_resource_flags(self, command: list[str]) -> list[str]:
        enriched = list(command)
        if self.ram_mb is not None and "--ram" not in enriched:
            enriched.extend(["--ram", str(self.ram_mb)])
        if self.threads is not None and "--threads" not in enriched:
            enriched.extend(["--threads", str(self.threads)])
        return enriched

    def _database_cache_key(
        self,
        abs_target: Path,
        language: str,
    ) -> str:
        payload = {
            "language": language,
            "codeql_version": self._codeql_version(),
            "source_fingerprint": self._source_fingerprint(abs_target, language),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _touch_cache_path(self, path: Path) -> None:
        try:
            os.utime(path, None)
        except OSError:
            pass

    def _cleanup_project_cache(self, project_dir: Path, *, protected_database: Path) -> None:
        deleted = cleanup_codeql_project_databases(
            project_dir,
            keep_recent=self._KEEP_RECENT_DATABASES_PER_PROJECT,
            dry_run=False,
        )
        if deleted and not protected_database.exists():
            logger.warning(
                "CodeQLDriver: cache cleanup removed active database unexpectedly: %s",
                protected_database,
            )
        if deleted:
            logger.info(
                "CodeQLDriver: removed %d stale database cache directories under %s",
                deleted,
                project_dir,
            )

    def _query_hash(self, nodes_query: str, edges_query: str) -> str:
        digest = hashlib.sha256()
        for query_path in (Path(nodes_query), Path(edges_query)):
            digest.update(str(query_path.name).encode("utf-8"))
            digest.update(b"\0")
            digest.update(query_path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    def _csv_cache_files_complete(self, *paths: Path) -> bool:
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                return False
            try:
                with path.open("rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    if handle.read(1) not in {b"\n", b"\r"}:
                        return False
            except OSError:
                return False
        return True

    def _codeql_version(self) -> str:
        if self._codeql_version_cache is not None:
            return self._codeql_version_cache
        try:
            completed = subprocess.run(
                [self.codeql_bin, "version", "--format=json"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                env=self._base_env,
            )
        except Exception:
            completed = None
        version = ""
        if completed is not None and completed.returncode == 0 and completed.stdout.strip():
            try:
                payload = json.loads(completed.stdout)
                version = str(payload.get("version") or "").strip()
            except (TypeError, json.JSONDecodeError):
                version = completed.stdout.strip().splitlines()[0]
        if not version:
            try:
                stat = Path(self.codeql_bin).stat()
                version = f"unknown:{Path(self.codeql_bin).resolve()}:{stat.st_mtime_ns}"
            except OSError:
                version = f"unknown:{self.codeql_bin}"
        self._codeql_version_cache = version
        return version

    def _source_fingerprint(self, abs_target: Path, language: str) -> str:
        digest = hashlib.sha256()
        for path in self._iter_fingerprint_files(abs_target, language):
            rel = path.relative_to(abs_target) if abs_target.is_dir() else path.name
            digest.update(str(rel).encode("utf-8", errors="surrogateescape"))
            digest.update(b"\0")
            try:
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError:
                digest.update(b"<unreadable>")
            digest.update(b"\0")
        return digest.hexdigest()

    def _iter_fingerprint_files(self, abs_target: Path, language: str) -> list[Path]:
        if abs_target.is_file():
            return [abs_target]
        ignored_dirs = {
            ".git",
            ".break_cache",
            "__pycache__",
        }
        suffixes = {".py", ".pyi", ".toml", ".cfg", ".ini", ".txt"}
        special_names = {
            "pyproject.toml",
            "setup.py",
            "setup.cfg",
        }
        files: list[Path] = []
        for path in abs_target.rglob("*"):
            if any(part in ignored_dirs for part in path.parts):
                continue
            if not path.is_file():
                continue
            if path.name in special_names or path.suffix in suffixes:
                files.append(path)
        return sorted(files)
