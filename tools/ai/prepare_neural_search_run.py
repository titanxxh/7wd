#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.rapid import write_json_once  # noqa: E402
from tools.ai.neural_search.run_manifest import (  # noqa: E402
    RunManifestError,
    create_rapid_run_manifest,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    data_base = ROOT / "artifacts/ai-training/rapid-da-is-exit-v1"
    result.add_argument("--started-at", default=datetime.now(timezone.utc).isoformat())
    result.add_argument("--preflight", type=Path, required=True)
    result.add_argument("--precision", type=Path, required=True)
    result.add_argument("--compile", type=Path, required=True)
    result.add_argument("--actor-sweep", type=Path, required=True)
    result.add_argument("--resume-smoke", type=Path, required=True)
    result.add_argument(
        "--split",
        type=Path,
        default=data_base / "demonstration-split-v1/manifest.json",
    )
    result.add_argument(
        "--corpus",
        type=Path,
        default=data_base / "demonstration-train-index-v1/manifest.json",
    )
    result.add_argument("--output", type=Path, required=True)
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
            raise RunManifestError("formal rapid run requires a clean worktree")
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        manifest = create_rapid_run_manifest(
            source_commit=source_commit,
            started_at=arguments.started_at,
            prepared_at=datetime.now(timezone.utc).isoformat(),
            preflight_path=arguments.preflight,
            precision_path=arguments.precision,
            compile_path=arguments.compile,
            actor_sweep_path=arguments.actor_sweep,
            resume_smoke_path=arguments.resume_smoke,
            split_path=arguments.split,
            corpus_path=arguments.corpus,
        )
        write_json_once(arguments.output, manifest)
    except (
        OSError,
        RunManifestError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"rapid run preparation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
