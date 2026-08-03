#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.generation import (  # noqa: E402
    GenerationError,
    publish_warm_start_bundle,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WARM_START_STEPS,
    WarmStartError,
    load_checkpoint,
    run_warm_start,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


IMAGE_ID = "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--corpus",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1"
        ),
    )
    result.add_argument("--run-manifest", type=Path, required=True)
    result.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "warm-start-v1"
        ),
    )
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--checkpoint-every", type=int, default=64)
    result.add_argument("--stop-after-step", type=int, default=WARM_START_STEPS)
    result.add_argument("--resume", type=Path)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        rapid_manifest = json.loads(arguments.run_manifest.read_text(encoding="utf-8"))
        rapid_claimed = rapid_manifest.get("manifest_sha256")
        rapid_identity = {
            key: value
            for key, value in rapid_manifest.items()
            if key != "manifest_sha256"
        }
        if rapid_claimed != semantic_sha256(rapid_identity):
            raise WarmStartError("rapid run manifest SHA256 differs")
        result = run_warm_start(
            rapid_run_manifest_sha256=rapid_claimed,
            corpus_root=arguments.corpus,
            output=arguments.output,
            runtime_image_id=IMAGE_ID,
            device_name=arguments.device,
            use_bfloat16=(
                rapid_manifest["runtime"]["selected_precision"] == "bfloat16"
            ),
            execution_mode=rapid_manifest["runtime"]["selected_execution"],
            checkpoint_every=arguments.checkpoint_every,
            stop_after_step=arguments.stop_after_step,
            resume_checkpoint=arguments.resume,
        )
        response: dict[str, object] = {
            "complete": result["step"] == WARM_START_STEPS,
            **result,
        }
        if response["complete"]:
            checkpoint = arguments.output / f"checkpoint-{WARM_START_STEPS:06d}"
            model, _, _ = load_checkpoint(
                checkpoint,
                device=torch.device(arguments.device),
                run_manifest_sha256=result["run_manifest_sha256"],
            )
            bundle = publish_warm_start_bundle(
                output=arguments.output / "bundle",
                model=model,
                checkpoint=checkpoint,
                run_manifest_sha256=result["run_manifest_sha256"],
            )
            response["bundle_sha256"] = bundle["bundle_sha256"]
    except (GenerationError, OSError, RuntimeError, WarmStartError, ValueError) as error:
        print(f"neural-search warm-start failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
