from __future__ import annotations

import shutil
import time
from pathlib import Path

from core.frontend.base import EngineAdapter
from core.frontend.common import CodeQLCsvParser
from core.frontend.codeql.driver import CodeQLDriver
from core.frontend.codeql.normalizer import CodeQLProgramGraphNormalizer
from core.phase1_pfg_extraction.pfg import ProgramFactGraph
from core.phase1_pfg_extraction.pfg.raw_graph import RawProgramGraph, TaintSpec
from core.phase1_pfg_extraction.rules.marking import mark_sources_and_sinks
from core.config.logging import logger

_QUERY_FILES: dict[str, tuple[str, str]] = {
    "python": ("break_nodes.ql", "break_edges.ql"),
}

_CODEQL_LIBRARY_DEPENDENCIES: dict[str, str] = {
    "python": "codeql/python-all",
}


class CodeQLAdapter(EngineAdapter):

    def __init__(
        self,
        codeql_bin: str = "codeql",
        cache_dir: str = ".break_cache/codeql",
        search_path: str = ".break_cache/codeql-repo",
        ram_mb: int | None = None,
        threads: int | None = None,
        allow_installation_anywhere: bool = True,
        refresh_cache: bool = False,
        bounded_parse: bool = True,
        bounded_line_window: int = 600,
        bounded_expansion_rounds: int = 2,
        bounded_max_nodes: int = 20_000,
        bounded_max_edges: int = 80_000,
    ) -> None:
        self.driver = CodeQLDriver(
            codeql_bin=codeql_bin,
            cache_dir=cache_dir,
            search_path=search_path,
            ram_mb=ram_mb,
            threads=threads,
            allow_installation_anywhere=allow_installation_anywhere,
            refresh_cache=refresh_cache,
        )
        self.parser = CodeQLCsvParser()
        self.normalizer = CodeQLProgramGraphNormalizer()
        self._queries_dir = Path(__file__).resolve().parent / "queries"
        self._workspace_dir = Path(cache_dir).resolve() / "workspace"
        self.last_extraction_stats: dict[str, float | int] = {}
        self.bounded_parse = bounded_parse
        self.bounded_line_window = max(0, int(bounded_line_window))
        self.bounded_expansion_rounds = max(0, int(bounded_expansion_rounds))
        self.bounded_max_nodes = max(1, int(bounded_max_nodes))
        self.bounded_max_edges = max(1, int(bounded_max_edges))

    def extract_program_graph_for_specs(
        self,
        target_path: str,
        *,
        language: str,
        source_specs: list[TaintSpec],
        sink_specs: list[TaintSpec],
    ) -> ProgramFactGraph:
        factual_graph = self.extract_raw_graph_for_specs(
            target_path=target_path,
            language=language,
            source_specs=source_specs,
            sink_specs=sink_specs,
        )
        pfg = self.normalize_graph(factual_graph, language=language)
        pfg.metadata["raw_breakpoint_count"] = len(factual_graph.breakpoints)
        return pfg

    def extract_raw_graph_for_specs(
        self,
        target_path: str,
        *,
        language: str,
        source_specs: list[TaintSpec],
        sink_specs: list[TaintSpec],
    ) -> RawProgramGraph:
        raw_graph = self._extract_raw_graph(
            target_path=target_path,
            language=language,
            source_specs=source_specs,
            sink_specs=sink_specs,
            bounded=bool(self.bounded_parse),
        )
        return mark_sources_and_sinks(raw_graph, source_specs, sink_specs)

    def extract_raw_graph(
        self,
        target_path: str,
        *,
        language: str,
    ) -> RawProgramGraph:
        return self._extract_raw_graph(target_path=target_path, language=language, bounded=False)

    def normalize_graph(
        self,
        graph: RawProgramGraph,
        *,
        language: str,
    ) -> ProgramFactGraph:
        return self.normalizer.normalize(graph, language=language)

    def _extract_raw_graph(
        self,
        target_path: str,
        language: str = "python",
        *,
        source_specs: list[TaintSpec] | None = None,
        sink_specs: list[TaintSpec] | None = None,
        bounded: bool = False,
    ) -> RawProgramGraph:
        abs_target = str(Path(target_path).resolve())
        logger.info("CodeQLAdapter: extracting graph from %s (lang=%s)", abs_target, language)

        language = self._normalize_language(language)
        db_path = self.driver.create_database(
            abs_target,
            language=language,
        )

        workspace_dir = self._deploy_queries(db_path, language)

        nodes_name, edges_name = self._query_files_for_language(language)
        nodes_ql = str(workspace_dir / nodes_name)
        edges_ql = str(workspace_dir / edges_name)
        nodes_csv, edges_csv = self.driver.run_queries(db_path, nodes_ql, edges_ql)
        parse_start = time.perf_counter()
        if bounded:
            try:
                graph = self.parser.to_raw_program_graph_for_specs(
                    str(nodes_csv),
                    str(edges_csv),
                    abs_target,
                    source_specs=source_specs,
                    sink_specs=sink_specs,
                    line_window=self.bounded_line_window,
                    expansion_rounds=self.bounded_expansion_rounds,
                    max_nodes=self.bounded_max_nodes,
                    max_edges=self.bounded_max_edges,
                )
            except Exception as exc:
                logger.warning(
                    "CodeQLAdapter: bounded CSV parse failed (%s); falling back to full graph parse",
                    exc,
                )
                graph = self.parser.to_raw_program_graph(
                    str(nodes_csv), str(edges_csv), abs_target,
                )
                graph.metadata["bounded_extraction"] = False
                graph.metadata["bounded_fallback_reason"] = "bounded_parse_error"
        else:
            graph = self.parser.to_raw_program_graph(
                str(nodes_csv), str(edges_csv), abs_target,
            )
        parse_seconds = round(time.perf_counter() - parse_start, 3)
        self.last_extraction_stats = dict(getattr(self.driver, "last_cache_stats", {}) or {})
        self.last_extraction_stats["frontend_cache_hit"] = int(
            bool(self.last_extraction_stats.get("frontend_database_cache_hit"))
            and bool(self.last_extraction_stats.get("frontend_graph_csv_cache_hit"))
        )
        self.last_extraction_stats["frontend_graph_parse_seconds"] = parse_seconds
        for key, value in (getattr(self.parser, "last_parse_stats", {}) or {}).items():
            if isinstance(value, (int, float, bool)):
                self.last_extraction_stats[f"frontend_{key}"] = int(value) if isinstance(value, bool) else value
        logger.info(
            "CodeQLAdapter: graph has %d nodes, %d edges, %d breakpoints",
            len(graph.nodes), len(graph.edges), len(graph.breakpoints),
        )
        return graph

    @property
    def engine_name(self) -> str:
        return "codeql"

    def _deploy_queries(self, db_path: Path, language: str = "python") -> Path:
        language = self._normalize_language(language)
        workspace_dir = self._workspace_for_database(db_path, language)
        workspace_dir.mkdir(parents=True, exist_ok=True)
        qlpack_path = workspace_dir / "qlpack.yml"
        lib_dep = _CODEQL_LIBRARY_DEPENDENCIES[language]
        qlpack_path.write_text(
            f"name: break/queries\nversion: 0.0.1\nlibraryPathDependencies:\n  - {lib_dep}\n",
            encoding="utf-8",
        )
        lang_queries_dir = self._queries_dir / language
        if not lang_queries_dir.is_dir():
            raise FileNotFoundError(f"CodeQLAdapter: no queries directory for language '{language}'")

        nodes_name, edges_name = self._query_files_for_language(language)
        for name in (nodes_name, edges_name):
            src = lang_queries_dir / name
            dst = workspace_dir / name
            if src.exists():
                shutil.copyfile(src, dst)
            else:
                raise FileNotFoundError(f"CodeQLAdapter: query file not found: {src}")
        return workspace_dir

    def _workspace_for_database(self, db_path: Path, language: str) -> Path:



        return db_path.parent / f"{db_path.name}_workspace_{self._normalize_language(language)}"

    def _normalize_language(self, language: str) -> str:
        normalized = (language or "").strip().lower()
        if not normalized:
            raise ValueError("CodeQLAdapter requires an explicit language")
        if normalized not in _QUERY_FILES:
            supported = ", ".join(sorted(_QUERY_FILES))
            raise ValueError(f"CodeQLAdapter unsupported language '{normalized}' (supported: {supported})")
        return normalized

    def _query_files_for_language(self, language: str) -> tuple[str, str]:
        return _QUERY_FILES[self._normalize_language(language)]
