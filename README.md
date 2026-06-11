# SemSel

SemSel is a repository-level vulnerability analysis prototype for source-to-sink evidence recovery. It combines CodeQL-based fact extraction, Program Fact Graph (PFG) construction, selective semantic task selection, and LLM-assisted semantic repair to produce a structured vulnerability report.

This anonymized repository contains the runnable system code and one packaged demonstration case.

## What It Does

SemSel takes:

- a target repository root,
- a combined source/sink rule file,
- a CodeQL installation,
- an OpenAI-compatible LLM API key,

and produces:

- `output/break_report.json`,
- `output/vulnerability_report.md`.

The current implementation under `src/core` follows a multi-stage flow:

1. extract raw program facts with CodeQL,
2. build the Program Fact Graph and anchor source/sink rules,
3. select semantic discontinuities that require repair,
4. query the LLM for bounded semantic repair evidence,
5. report source-to-sink vulnerability path.

## Repository Layout

```text
SemSel/
├── src/core/                  # core implementation
├── default_setting/           # demo source/sink rule file
├── CVE-2024-11958/            # example target repository
├── config.yaml.example        # runtime configuration template
├── requirements.txt
├── run.sh                     # helper script for the packaged demo
└── README.md
```

The repository does not include precomputed `output/` reports or CodeQL cache files. Running the demo creates `output/` and `.break_cache/` in the artifact root.

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install CodeQL separately. The artifact was tested with:

- CodeQL CLI `2.25.0`
- CodeQL `python-all` pack `6.0.0`

## Configuration

Copy the template and fill in local settings:

```bash
cp config.yaml.example config.yaml
```

Minimal configuration:

```yaml
paths:
  codeql_bin: "/path/to/codeql"

versions:
  codeql_cli: "2.25.0"
  codeql_python_pack: "6.0.0"

llm:
  model: "<your-model-name>"
  base_url: ""

api_key:
  use_system_default: true
  hardcoded: ""
```

SemSel supports two API-key modes:

- system default: set `api_key.use_system_default: true` and export `OPENAI_API_KEY`,
- hardcoded local config: set `api_key.use_system_default: false` and fill `api_key.hardcoded`.

The CodeQL binary can also be supplied with:

```bash
export CODEQL_BIN=/path/to/codeql
```

For OpenAI-compatible endpoints, optional environment variables are:

```bash
export OPENAI_BASE_URL=https://your-compatible-endpoint/v1
export OPENAI_MODEL=<your-model-name>
```

## Rule File Format

SemSel uses one combined YAML rule file. Paths are relative to the target repository root.

```yaml
language: python
sources:
  - name: str_or_query_bundle
    file: llama-index-core/llama_index/core/base/base_retriever.py
    line: 222
sinks:
  - function: conn.execute
    file: llama-index-integrations/retrievers/llama-index-retrievers-duckdb-retriever/llama_index/retrievers/duckdb_retriever/base.py
    line: 114
```

The packaged demo rule file is:

```text
default_setting/demo_llama_index_CVE-2024-11958.yaml
```

## Running SemSel

Run the packaged demo:

```bash
bash run.sh
```

If `config.yaml` does not exist, `run.sh` creates it from `config.yaml.example` and stops so that the CodeQL path and API key can be configured.

You can also provide local settings through the environment:

```bash
CODEQL_BIN=/path/to/codeql OPENAI_API_KEY=... bash run.sh
```

Run the CLI directly:

```bash
PYTHONPATH=src python -m core.main CVE-2024-11958 \
  --config config.yaml \
  --rules default_setting/demo_llama_index_CVE-2024-11958.yaml \
  --output-dir output
```

Common options:

- `target`: target repository directory,
- `--config`: YAML runtime configuration path,
- `--rules`: combined source/sink YAML rule file,
- `--output-dir`: output directory, default `reports`.

## Architecture Notes

- `src/core/main.py`: CLI entrypoint
- `src/core/cli/`: command-line parsing and end-to-end orchestration
- `src/core/config/`: configuration and logging
- `src/core/frontend/`: CodeQL frontend, query execution, and raw fact extraction
- `src/core/phase1_pfg_extraction/`: PFG data model, rule anchoring, and objective-specific PFG extraction
- `src/core/phase2_selection/`: semantic discontinuity candidate generation and selection
- `src/core/phase3_repair/`: LLM prompt construction, response parsing, and repair validation
- `src/core/phase4_assembly/`: repair admission, chain assembly, and final report writing

## Example Rules And Benchmark Material

The repository includes one runnable example:

```text
CVE-2024-11958/
```

The example uses LlamaIndex code and demonstrates a cross-function, cross-file chain from:

```text
CVE-2024-11958/llama-index-core/llama_index/core/base/base_retriever.py:222
```

to:

```text
CVE-2024-11958/llama-index-integrations/retrievers/llama-index-retrievers-duckdb-retriever/llama_index/retrievers/duckdb_retriever/base.py:114
```

## Output

The main outputs are:

```text
output/break_report.json
output/vulnerability_report.md
```
