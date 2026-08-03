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

from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.generation import (  # noqa: E402
    GenerationError,
    complete_generation,
    initial_progress,
    learner_from_completed_checkpoint,
    learner_from_warm_start,
    publish_generation_bundle,
    run_generation_updates,
)
from tools.ai.neural_search.learner import LearnerConfig, LearnerError  # noqa: E402
from tools.ai.neural_search.selfplay import (  # noqa: E402
    FULL_GENERATION_GAMES,
    MappedSelfPlayGeneration,
    MappedSelfPlayWindow,
    SelfPlayError,
    generate_self_play_generation,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartError,
    load_checkpoint as load_warm_start_checkpoint,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise GenerationError(f"checkpoint manifest is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_sha256(checkpoint: Path) -> str:
    return str(_load_json(checkpoint / "manifest.json")["checkpoint_sha256"])


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--run-manifest", type=Path, required=True)
    result.add_argument("--parent-bundle", type=Path, required=True)
    parent = result.add_mutually_exclusive_group()
    parent.add_argument("--parent-warm-start-checkpoint", type=Path)
    parent.add_argument("--parent-learner-checkpoint", type=Path)
    result.add_argument("--warm-start-run-manifest-sha256")
    result.add_argument("--resume", type=Path)
    result.add_argument(
        "--corpus",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1"
        ),
    )
    result.add_argument("--previous-self-play", type=Path, action="append", default=[])
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--actor-count", type=int, default=16)
    result.add_argument("--game-count", type=int, default=FULL_GENERATION_GAMES)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--checkpoint-every", type=int, default=64)
    result.add_argument("--stop-after-update", type=int, default=64)
    return result


def _load_parent_state(
    arguments: argparse.Namespace,
    *,
    generation: int,
    parent_manifest: dict[str, object],
    device: torch.device,
):
    if arguments.resume is not None:
        if (
            arguments.parent_warm_start_checkpoint is not None
            or arguments.parent_learner_checkpoint is not None
        ):
            raise GenerationError("resume does not also accept a parent checkpoint")
        return None, None, None
    if generation == 1:
        checkpoint = arguments.parent_warm_start_checkpoint
        if checkpoint is None or not arguments.warm_start_run_manifest_sha256:
            raise GenerationError("generation one requires the complete warm-start checkpoint")
        if arguments.parent_learner_checkpoint is not None:
            raise GenerationError("generation one cannot start from a learner checkpoint")
        model, _, warm_progress = load_warm_start_checkpoint(
            checkpoint,
            device=device,
            run_manifest_sha256=arguments.warm_start_run_manifest_sha256,
        )
        if warm_progress.step != 256:
            raise GenerationError("generation one parent warm-start is incomplete")
        progress = initial_progress(1)
        optimizer = learner_from_warm_start(model)
    else:
        checkpoint = arguments.parent_learner_checkpoint
        if checkpoint is None or arguments.parent_warm_start_checkpoint is not None:
            raise GenerationError("later generations require the previous learner checkpoint")
        model, optimizer, progress = learner_from_completed_checkpoint(
            checkpoint, device=device
        )
        if progress.generation != generation:
            raise GenerationError("parent learner checkpoint is not the previous generation")
    if _checkpoint_sha256(checkpoint) != parent_manifest["training"]["checkpoint_sha256"]:
        raise GenerationError("parent bundle does not match its training checkpoint")
    return model, optimizer, progress


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        rapid_manifest = _load_json(arguments.run_manifest)
        rapid_claimed = rapid_manifest.get("manifest_sha256")
        rapid_identity = {
            key: value
            for key, value in rapid_manifest.items()
            if key != "manifest_sha256"
        }
        if rapid_claimed != semantic_sha256(rapid_identity):
            raise GenerationError("rapid run manifest SHA256 differs")
        if (
            arguments.game_count != FULL_GENERATION_GAMES
            and arguments.stop_after_update >= LearnerConfig().steps_per_generation
        ):
            raise GenerationError("diagnostic self-play cannot publish a complete generation")
        output = arguments.output.resolve()
        parent_manifest = load_bundle(arguments.parent_bundle)
        generation = int(parent_manifest["training"]["generation"]) + 1
        self_play_root = output / "self-play"
        if self_play_root.exists():
            current = MappedSelfPlayGeneration(self_play_root, verify_hashes=True)
            if (
                current.manifest["collection_generation"] != generation
                or current.manifest["source_bundle_sha256"]
                != parent_manifest["bundle_sha256"]
            ):
                raise GenerationError("existing self-play does not belong to this generation")
        else:
            generate_self_play_generation(
                runner=arguments.runner,
                bundle_root=arguments.parent_bundle,
                output=self_play_root,
                collection_generation=generation,
                actor_count=arguments.actor_count,
                game_count=arguments.game_count,
                use_bfloat16=(
                    rapid_manifest["runtime"]["selected_precision"] == "bfloat16"
                ),
            )
        roots = [path.resolve() for path in arguments.previous_self_play] + [self_play_root]
        if len(roots) > 4:
            raise GenerationError("self-play window cannot exceed four generations")
        if len(roots) != min(4, generation):
            raise GenerationError("self-play window must contain every available recent generation")
        self_play = MappedSelfPlayWindow(roots, verify_hashes=True)
        expected_generations = tuple(
            range(max(1, generation - len(roots) + 1), generation + 1)
        )
        if tuple(sorted(self_play.generations)) != expected_generations:
            raise GenerationError("self-play window is not the contiguous latest window")
        corpus = MappedDemonstrationCorpus(arguments.corpus, verify_hashes=True)
        split_sha256 = corpus.manifest["source"]["split_manifest_sha256"]
        device = torch.device(arguments.device)
        model, optimizer, progress = _load_parent_state(
            arguments,
            generation=generation,
            parent_manifest=parent_manifest,
            device=device,
        )
        result = run_generation_updates(
            run_manifest_sha256=rapid_claimed,
            corpus=corpus,
            self_play=self_play,
            split_manifest_sha256=split_sha256,
            output=output / "learner",
            device=device,
            progress=progress,
            model=model,
            optimizer=optimizer,
            resume_checkpoint=arguments.resume,
            stop_after_update=arguments.stop_after_update,
            checkpoint_every=arguments.checkpoint_every,
            use_bfloat16=(
                rapid_manifest["runtime"]["selected_precision"] == "bfloat16"
            ),
            execution_mode=rapid_manifest["runtime"]["selected_execution"],
        )
        response: dict[str, object] = {
            "generation": generation,
            "complete": result["complete"],
            "checkpoint": str(result["checkpoint"]),
            "training_mix_sha256": result["training_mix"]["manifest_sha256"],
            "last_metric": result["metrics"][-1] if result["metrics"] else None,
        }
        if result["complete"]:
            bundle = publish_generation_bundle(
                output=output / "bundle",
                model=result["model"],
                checkpoint=result["checkpoint"],
                training_mix_sha256=result["training_mix"]["manifest_sha256"],
                generation=generation,
            )
            report = complete_generation(
                output=output / "learner", result=result, bundle_manifest=bundle
            )
            response.update(
                {
                    "bundle_sha256": bundle["bundle_sha256"],
                    "generation_manifest_sha256": report["manifest_sha256"],
                }
            )
    except (
        BundleError,
        DemonstrationCorpusError,
        GenerationError,
        LearnerError,
        OSError,
        RuntimeError,
        SelfPlayError,
        ValueError,
        WarmStartError,
    ) as error:
        print(f"neural-search generation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
