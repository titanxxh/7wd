#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.compile_gate import (  # noqa: E402
    CompileGateError,
    qualify_compile,
    selected_precision,
    write_report_once,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--precision-report", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        report = qualify_compile(
            arguments.corpus,
            precision=selected_precision(arguments.precision_report),
        )
        if arguments.output is not None:
            write_report_once(arguments.output, report)
    except (CompileGateError, OSError, RuntimeError, ValueError) as error:
        print(f"compile gate failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
