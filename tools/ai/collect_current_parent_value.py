#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.on_policy_value_collection import (  # noqa: E402
    OnPolicyValueCollectionError,
    collect_on_policy_value_corpus,
)


PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-v1"
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    try:
        output = arguments.output.resolve()
        if output != DEFAULT_OUTPUT.resolve():
            raise OnPolicyValueCollectionError(
                "Stage A output root differs from preregistration"
            )

        def progress(completed: int, total: int, elapsed: float) -> None:
            print(
                json.dumps(
                    {
                        "progress": "rapid-v27-stage-a-collection",
                        "completed_games": completed,
                        "total_games": total,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        manifest = collect_on_policy_value_corpus(
            root=ROOT,
            runner=arguments.runner,
            bundle_root=PARENT_BUNDLE,
            output=output,
            collection="stage-a",
            progress=progress,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "output": str(output),
                    "manifest_sha256": manifest["manifest_sha256"],
                    "games": manifest["admission"]["games"],
                    "pairs": manifest["admission"]["pairs"],
                    "decisions": manifest["admission"]["decisions"],
                    "elapsed_seconds": manifest["execution"]["elapsed_seconds"],
                    "games_per_second": manifest["execution"]["games_per_second"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"current-parent value collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
