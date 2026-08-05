#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.paired_outcome_collection import (  # noqa: E402
    PairedOutcomeCollectionError,
    collect_paired_outcome_audit_corpus,
)


PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
CANDIDATE_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/seed-20260805-v1"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/audit-corpus-v1"
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    try:
        output = arguments.output.resolve()
        if output != DEFAULT_OUTPUT.resolve():
            raise PairedOutcomeCollectionError(
                "paired-outcome audit output differs from preregistration"
            )

        def progress(completed: int, total: int, elapsed: float) -> None:
            print(
                json.dumps(
                    {
                        "progress": "rapid-v28-audit-collection",
                        "completed_games": completed,
                        "total_games": total,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        manifest = collect_paired_outcome_audit_corpus(
            root=ROOT,
            runner=arguments.runner,
            bundle_root=PARENT_BUNDLE,
            candidate_lock_path=CANDIDATE_ROOT / "candidate-lock.json",
            output=output,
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
        print(f"paired-outcome audit collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
