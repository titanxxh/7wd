#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.regularized_pg import run_stage  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--stage",
        choices=("preflight", "calibration", "development"),
        required=True,
    )
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--protocol-test", type=Path, required=True)
    return result


def _build_root(runner, protocol_test) -> Path:
    runner = Path(runner)
    protocol_test = Path(protocol_test)
    if runner.is_symlink() or protocol_test.is_symlink():
        raise RuntimeError("evaluation tools must not be symlinks")
    runner = runner.resolve()
    protocol_test = protocol_test.resolve()
    if (
        not runner.is_file()
        or not protocol_test.is_file()
        or runner.name != "duel_evaluation_runner"
        or protocol_test.name != "duel_evaluation_protocol_test"
        or runner.parent != protocol_test.parent
    ):
        raise RuntimeError(
            "runner and protocol test must be canonical same-tree siblings"
        )
    return runner.parent


def main(argv=None) -> int:
    arguments = parser().parse_args(argv)
    try:
        report = run_stage(
            arguments.stage,
            ROOT,
            _build_root(arguments.runner, arguments.protocol_test),
        )
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
