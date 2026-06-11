#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-"$ROOT/config.yaml"}"
TARGET="$ROOT/CVE-2024-11958"
RULES="$ROOT/default_setting/demo_llama_index_CVE-2024-11958.yaml"
RUN_OUTPUT="$ROOT/output"

if [[ ! -f "$CONFIG" ]]; then
  cp "$ROOT/config.yaml.example" "$CONFIG"
  cat >&2 <<MSG
Created config.yaml from config.yaml.example.
Set paths.codeql_bin, llm.model, and api_key in config.yaml, or use CODEQL_BIN, OPENAI_MODEL, and OPENAI_API_KEY, then rerun:

  CODEQL_BIN=/path/to/codeql OPENAI_MODEL=... OPENAI_API_KEY=... bash run.sh
MSG
  exit 1
fi

python - "$CONFIG" <<'PY'
import os
import sys
from pathlib import Path

import yaml

config_path = Path(sys.argv[1])
cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
paths = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
codeql_bin = paths.get("codeql_bin") or os.environ.get("CODEQL_BIN") or ""
api_cfg = cfg.get("api_key")
if isinstance(api_cfg, dict):
    api_key = api_cfg.get("hardcoded") or ""
    if not api_key and api_cfg.get("use_system_default", True):
        api_key = os.environ.get("OPENAI_API_KEY") or ""
else:
    api_key = api_cfg or os.environ.get("OPENAI_API_KEY") or ""

if not codeql_bin:
    raise SystemExit("Missing paths.codeql_bin in config.yaml or CODEQL_BIN in the environment.")
if not Path(str(codeql_bin)).is_file():
    raise SystemExit(f"CodeQL binary not found: {codeql_bin}")
if not api_key:
    raise SystemExit(
        "Missing API key. Set api_key.hardcoded in config.yaml or enable "
        "api_key.use_system_default with OPENAI_API_KEY in the environment."
    )
llm = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
versions = cfg.get("versions") if isinstance(cfg.get("versions"), dict) else {}
api = cfg.get("api") if isinstance(cfg.get("api"), dict) else {}
model = (
    llm.get("model")
    or api.get("model")
    or versions.get("llm_model")
    or os.environ.get("OPENAI_MODEL")
    or ""
)
if not str(model).strip():
    raise SystemExit("Missing LLM model. Set llm.model in config.yaml or OPENAI_MODEL in the environment.")
PY

rm -rf "$RUN_OUTPUT"
mkdir -p "$RUN_OUTPUT"

PYTHONPATH="$ROOT/src" python -m core.main "$TARGET" \
  --config "$CONFIG" \
  --rules "$RULES" \
  --output-dir "$RUN_OUTPUT"

if [[ ! -f "$RUN_OUTPUT/break_report.json" || ! -f "$RUN_OUTPUT/vulnerability_report.md" ]]; then
  echo "Final reports were not generated under $RUN_OUTPUT" >&2
  exit 1
fi

echo "Wrote:"
echo "  output/break_report.json"
echo "  output/vulnerability_report.md"
