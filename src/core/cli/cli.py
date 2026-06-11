from __future__ import annotations

import argparse

from core.cli.runner import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SemSel: language-agnostic vulnerability evidence analysis"
    )
    parser.add_argument("target", help="Target project directory")
    parser.add_argument("--config", help="Config YAML path")
    parser.add_argument("--rules", help="Combined rules YAML")
    parser.add_argument("--output-dir", default="reports", help="Output directory")

    args = parser.parse_args()

    run_pipeline(
        target=args.target,
        config=args.config,
        rules_file=args.rules,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
