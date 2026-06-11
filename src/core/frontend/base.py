from __future__ import annotations

from abc import ABC, abstractmethod

from core.phase1_pfg_extraction.pfg import ProgramFactGraph
from core.phase1_pfg_extraction.pfg.raw_graph import TaintSpec


class FrontendNormalizationError(ValueError):
    pass


class UnsupportedLanguageError(FrontendNormalizationError):
    pass


class UnsupportedFactError(FrontendNormalizationError):
    pass


class EngineAdapter(ABC):
    @abstractmethod
    def extract_program_graph_for_specs(
        self,
        target_path: str,
        *,
        language: str,
        source_specs: list[TaintSpec],
        sink_specs: list[TaintSpec],
    ) -> ProgramFactGraph:
        pass

    @property
    def engine_name(self) -> str:
        return self.__class__.__name__
