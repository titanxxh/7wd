#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.actor_sweep import (  # noqa: E402
    ActorSweepError,
    run_actor_sweep,
    write_report_once,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1/bootstrap-policy-v1/bundle"
        ),
    )
    parser.add_argument("--minimum-probe-seconds", type=float, default=300.0)
    parser.add_argument("--waves-per-probe", type=int)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    try:
        report = run_actor_sweep(
            runner=arguments.runner,
            bundle_root=arguments.bundle,
            minimum_probe_seconds=arguments.minimum_probe_seconds,
            fixed_waves_per_probe=arguments.waves_per_probe,
            progress=lambda actor, wave, completed, total: print(
                f"actor sweep actors={actor} wave={wave} "
                f"games={completed}/{total}",
                file=sys.stderr,
                flush=True,
            ),
        )
        if arguments.output is not None:
            write_report_once(arguments.output, report)
    except (ActorSweepError, OSError, RuntimeError, ValueError) as error:
        print(f"actor sweep failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
