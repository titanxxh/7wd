#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.probe_anchored_structured_policy import (
    AnchoredStructuredProbeRecipe,
    run_probe,
)


PROBE_RECIPE = AnchoredStructuredProbeRecipe(
    contract_id="rapid-v18-expert-weighted-anchored-prototype-v1",
    expert_loss_weight=0.625,
    preference_loss_weight=0.375,
    preference_stream="rapid-v18-expert-weighted-anchored:teacher-update",
    verdict_subject="expert-weighted anchored structured residual",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    return run_probe(output=arguments.output, recipe=PROBE_RECIPE)


if __name__ == "__main__":
    raise SystemExit(main())
