#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
    build_training_corpus,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Build the private train-only memmap for dense neural search."
    )
    result.add_argument(
        "--audit-manifest",
        type=Path,
        default=ROOT / "artifacts/ai-training/replay-policy-audit-v1/manifest.json",
    )
    result.add_argument(
        "--split-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-split-v1/manifest.json"
        ),
    )
    result.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1"
        ),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        manifest = build_training_corpus(
            audit_manifest_path=arguments.audit_manifest,
            split_manifest_path=arguments.split_manifest,
            output=arguments.output,
        )
    except (DemonstrationCorpusError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"demonstration preparation failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "contract_id": manifest["contract_id"],
                "groups": manifest["partition"]["groups"],
                "games": manifest["partition"]["games"],
                "samples": manifest["partition"]["samples"],
                "heldout_sample_payloads_opened": manifest["partition"][
                    "heldout_sample_payloads_opened"
                ],
                "manifest_sha256": manifest["manifest_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
