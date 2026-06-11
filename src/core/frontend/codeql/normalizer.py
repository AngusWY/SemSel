from __future__ import annotations

from core.frontend.common import ProgramFactGraphNormalizer


class CodeQLProgramGraphNormalizer(ProgramFactGraphNormalizer):
    frontend_name = "codeql"


__all__ = ["CodeQLProgramGraphNormalizer"]
