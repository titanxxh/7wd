#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.orchestrator import (  # noqa: E402
    OrchestratorError,
    RapidOrchestrator,
    invalid_report,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--run-root", type=Path, required=True)
    result.add_argument("--run-manifest", type=Path, required=True)
    result.add_argument("--runner", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if status:
            raise OrchestratorError("formal rapid run requires a clean worktree")
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        orchestrator = RapidOrchestrator(
            root=arguments.run_root,
            run_manifest_path=arguments.run_manifest,
            runner=arguments.runner,
        )
        if source_commit != orchestrator.manifest["source_commit"]:
            raise OrchestratorError("rapid source commit differs from its manifest")
        result = orchestrator.run()
    except (
        OSError,
        OrchestratorError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        try:
            result = invalid_report(
                arguments.run_root, arguments.run_manifest, str(error)
            )
        except BaseException:
            print(f"rapid orchestration failed before report: {error}", file=sys.stderr)
            return 1
        print(f"rapid orchestration invalid: {error}", file=sys.stderr)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
