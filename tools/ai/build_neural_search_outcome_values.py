#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.outcome_values import (  # noqa: E402
    OutcomeValueError,
    build_outcome_value_index,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--audit-manifest",
        type=Path,
        default=ROOT / "artifacts/ai-training/replay-policy-audit-v1/manifest.json",
    )
    result.add_argument(
        "--evidence-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/replay-migration-v1/private-freeze-manifest.json"
        ),
    )
    result.add_argument(
        "--demonstration-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1/manifest.json"
        ),
    )
    result.add_argument(
        "--bga-split",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-v15-one-step-preference"
            / "seed-20260803-v1/training/bga-split.json"
        ),
    )
    result.add_argument(
        "--capture-root", type=Path, default=ROOT / "training-games/bga"
    )
    result.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-v22-human-outcome-value-index-v1"
        ),
    )
    return result


def main(argv=None) -> int:
    arguments = parser().parse_args(argv)
    try:
        manifest = build_outcome_value_index(
            audit_manifest_path=arguments.audit_manifest,
            evidence_manifest_path=arguments.evidence_manifest,
            demonstration_manifest_path=arguments.demonstration_manifest,
            bga_split_path=arguments.bga_split,
            capture_root=arguments.capture_root,
            output=arguments.output,
        )
    except (OSError, OutcomeValueError, TypeError, ValueError) as error:
        print(f"outcome value index failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "counts": manifest["counts"],
                "output": str(arguments.output.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
