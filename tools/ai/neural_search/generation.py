from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .bundle import create_manifest, load_bundle, write_manifest
from .demonstrations import MappedDemonstrationCorpus
from .learner import (
    LearnerConfig,
    LearnerError,
    LearnerProgress,
    build_learner_optimizer,
    create_training_mix_manifest,
    learner_step,
    load_learner_checkpoint,
    save_learner_checkpoint,
)
from .model import DenseResMlp, export_torchscript
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import learner_batch_composition
from .selfplay import MappedSelfPlayWindow
from .split import RUN_SEED, semantic_sha256
from .warmstart import WarmStartConfig, WarmStartProgress, semantic_state_sha256


GENERATION_CONTRACT_ID = "neural-search-learner-generation-v1"


class GenerationError(RuntimeError):
    pass


def _write_json_once(path: Path, value: object, *, mode: int = 0o600) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise GenerationError(f"generation input is missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise GenerationError(f"generation input is not valid JSON: {path}") from error


def initial_progress(
    generation: int, config: LearnerConfig = LearnerConfig()
) -> LearnerProgress:
    config.validate()
    if generation < 1:
        raise GenerationError("learner generation must be positive")
    total_updates = (generation - 1) * config.steps_per_generation
    demonstration_batch, self_play_batch = learner_batch_composition(config.batch_size)
    return LearnerProgress(
        generation=generation,
        update_in_generation=0,
        total_updates=total_updates,
        demonstration_counter=total_updates * demonstration_batch,
        self_play_counter=total_updates * self_play_batch,
    )


def advance_to_next_generation(
    progress: LearnerProgress, config: LearnerConfig = LearnerConfig()
) -> LearnerProgress:
    progress.validate(config)
    if progress.update_in_generation != config.steps_per_generation:
        raise GenerationError("cannot advance an incomplete learner generation")
    expected = initial_progress(progress.generation + 1, config)
    if progress.total_updates != expected.total_updates:
        raise GenerationError("completed learner progress is not contiguous")
    return expected


def training_mix_for_window(
    *,
    run_manifest_sha256: str,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    split_manifest_sha256: str,
    config: LearnerConfig = LearnerConfig(),
) -> dict[str, object]:
    generations = sorted(self_play.generations.items())
    return create_training_mix_manifest(
        run_manifest_sha256=run_manifest_sha256,
        demonstration_corpus_sha256=corpus.manifest["manifest_sha256"],
        split_manifest_sha256=split_manifest_sha256,
        active_generation_manifests=[
            (generation, mapped.manifest["manifest_sha256"])
            for generation, mapped in generations
        ],
        config=config,
    )


def _bind_training_mix(root: Path, mix: dict[str, object]) -> None:
    path = root / "training-mix.json"
    if path.exists():
        if _load_json(path) != mix:
            raise GenerationError("training mix changed while resuming a generation")
        return
    _write_json_once(path, mix)


def run_generation_updates(
    *,
    run_manifest_sha256: str,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    split_manifest_sha256: str,
    output: Path,
    device: torch.device,
    progress: LearnerProgress | None = None,
    model: DenseResMlp | None = None,
    optimizer: torch.optim.AdamW | None = None,
    resume_checkpoint: Path | None = None,
    stop_after_update: int | None = None,
    checkpoint_every: int = 64,
    use_bfloat16: bool = False,
    execution_mode: str = "eager",
    config: LearnerConfig = LearnerConfig(),
) -> dict[str, object]:
    config.validate()
    if checkpoint_every < 1 or checkpoint_every > config.steps_per_generation:
        raise GenerationError("learner checkpoint cadence is invalid")
    output = Path(output).resolve()
    mix = training_mix_for_window(
        run_manifest_sha256=run_manifest_sha256,
        corpus=corpus,
        self_play=self_play,
        split_manifest_sha256=split_manifest_sha256,
        config=config,
    )
    generation = max(self_play.generations)
    if output.exists():
        if not output.is_dir() or output.is_symlink():
            raise GenerationError("learner generation output is not a regular directory")
    else:
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
    _bind_training_mix(output, mix)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(mode=0o700, exist_ok=True)
    checkpoints.chmod(0o700)

    if resume_checkpoint is not None:
        if progress is not None or model is not None or optimizer is not None:
            raise GenerationError("resume cannot also receive in-memory learner state")
        model, optimizer, progress = load_learner_checkpoint(
            resume_checkpoint,
            device=device,
            expected_training_mix_sha256=mix["manifest_sha256"],
            config=config,
        )
    elif progress is None or model is None or optimizer is None:
        raise GenerationError("fresh learner generation requires model, optimizer, and progress")
    progress.validate(config)
    if progress.generation != generation:
        raise GenerationError("learner progress does not match the newest self-play generation")
    if stop_after_update is None:
        stop_after_update = config.steps_per_generation
    if (
        stop_after_update < progress.update_in_generation
        or stop_after_update > config.steps_per_generation
        or (
            stop_after_update == progress.update_in_generation
            and progress.update_in_generation != config.steps_per_generation
        )
    ):
        raise GenerationError("learner stop update does not advance valid progress")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise GenerationError("CUDA learner requested but CUDA is unavailable")
    if use_bfloat16 and device.type != "cuda":
        raise GenerationError("BF16 learner requires CUDA")
    if execution_mode not in ("eager", "compiled"):
        raise GenerationError("learner execution mode is invalid")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        configure_fp32_tf32()
    model.to(device)
    forward_model = (
        torch.compile(model, mode="reduce-overhead", dynamic=False)
        if execution_mode == "compiled"
        else model
    )
    demonstration_sampler = (
        corpus.sampler()
        if progress.update_in_generation < stop_after_update
        else None
    )
    demonstration_count, self_play_count = learner_batch_composition(config.batch_size)
    metrics = []
    learner_started = time.monotonic()
    last_checkpoint = (
        Path(resume_checkpoint).resolve()
        if resume_checkpoint is not None
        and progress.update_in_generation == config.steps_per_generation
        else None
    )
    while progress.update_in_generation < stop_after_update:
        if demonstration_sampler is None:
            raise GenerationError("learner sampler was not initialized")
        demonstration_references = demonstration_sampler.sample_batch(
            progress.demonstration_counter, demonstration_count
        )
        self_play_references = self_play.sampler.sample_batch(
            progress.self_play_counter, self_play_count
        )
        demonstration = corpus.batch(demonstration_references)
        search = self_play.batch(self_play_references)
        metric = learner_step(
            model,
            optimizer,
            torch.from_numpy(demonstration.information_state).to(device),
            torch.from_numpy(demonstration.legal_mask).to(device),
            torch.from_numpy(demonstration.expert_action).to(device),
            torch.from_numpy(search[0]).to(device),
            torch.from_numpy(search[1]).to(device),
            torch.from_numpy(search[2]).to(device),
            torch.from_numpy(search[3]).to(device),
            config=config,
            use_bfloat16=use_bfloat16,
            forward_model=forward_model,
        )
        progress = LearnerProgress(
            generation=progress.generation,
            update_in_generation=progress.update_in_generation + 1,
            total_updates=progress.total_updates + 1,
            demonstration_counter=progress.demonstration_counter
            + demonstration_count,
            self_play_counter=progress.self_play_counter + self_play_count,
        )
        progress.validate(config)
        metrics.append({"update": progress.update_in_generation, **asdict(metric)})
        if (
            progress.update_in_generation % checkpoint_every == 0
            or progress.update_in_generation == stop_after_update
        ):
            last_checkpoint = save_learner_checkpoint(
                checkpoints,
                model=model,
                optimizer=optimizer,
                progress=progress,
                training_mix_sha256=mix["manifest_sha256"],
                config=config,
            )
    if last_checkpoint is None:
        raise GenerationError("learner generation produced no checkpoint")
    learner_elapsed = time.monotonic() - learner_started
    updates_completed = len(metrics)
    return {
        "generation": generation,
        "complete": progress.update_in_generation == config.steps_per_generation,
        "progress": progress,
        "model": model,
        "optimizer": optimizer,
        "training_mix": mix,
        "metrics": metrics,
        "runtime": {
            "elapsed_seconds": learner_elapsed,
            "updates_completed": updates_completed,
            "samples": updates_completed * config.batch_size,
            "samples_per_second": (
                updates_completed * config.batch_size / learner_elapsed
                if updates_completed
                else None
            ),
            "snapshot": runtime_snapshot(),
        },
        "checkpoint": last_checkpoint,
    }


def _publish_model_bundle(
    *,
    output: Path,
    model: DenseResMlp,
    checkpoint_sha256: str,
    training_mix_sha256: str,
    generation: int,
) -> dict[str, object]:
    output = Path(output).resolve()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise GenerationError("generation bundle output already exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    export_torchscript(model, building / "policy.ts")
    manifest = create_manifest(
        building / "policy.ts",
        generation=generation,
        run_seed=RUN_SEED,
        checkpoint_sha256=checkpoint_sha256,
        training_mix_sha256=training_mix_sha256,
    )
    write_manifest(building, manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.rename(building, output)
    return load_bundle(output)


def publish_generation_bundle(
    *,
    output: Path,
    model: DenseResMlp,
    checkpoint: Path,
    training_mix_sha256: str,
    generation: int,
) -> dict[str, object]:
    checkpoint_manifest = _load_json(Path(checkpoint) / "manifest.json")
    if checkpoint_manifest.get("training_mix_sha256") != training_mix_sha256:
        raise GenerationError("bundle checkpoint and training mix differ")
    progress = LearnerProgress(**checkpoint_manifest["progress"])
    progress.validate()
    if (
        progress.generation != generation
        or progress.update_in_generation != LearnerConfig().steps_per_generation
    ):
        raise GenerationError("only a complete generation checkpoint can be published")
    model_state_sha256 = semantic_state_sha256(model.state_dict())
    if checkpoint_manifest["files"]["model"]["state_sha256"] != model_state_sha256:
        raise GenerationError("bundle model does not match its learner checkpoint")
    return _publish_model_bundle(
        output=output,
        model=model,
        checkpoint_sha256=checkpoint_manifest["checkpoint_sha256"],
        training_mix_sha256=training_mix_sha256,
        generation=generation,
    )


def publish_warm_start_bundle(
    *,
    output: Path,
    model: DenseResMlp,
    checkpoint: Path,
    run_manifest_sha256: str,
) -> dict[str, object]:
    checkpoint_manifest = _load_json(Path(checkpoint) / "manifest.json")
    if checkpoint_manifest.get("run_manifest_sha256") != run_manifest_sha256:
        raise GenerationError("warm-start checkpoint and run manifest differ")
    progress = WarmStartProgress(**checkpoint_manifest["progress"])
    progress.validate(WarmStartConfig())
    if progress.step != WarmStartConfig().steps:
        raise GenerationError("only the complete warm-start can be published")
    if (
        checkpoint_manifest["files"]["model"]["state_sha256"]
        != semantic_state_sha256(model.state_dict())
    ):
        raise GenerationError("warm-start bundle model differs from its checkpoint")
    return _publish_model_bundle(
        output=output,
        model=model,
        checkpoint_sha256=checkpoint_manifest["checkpoint_sha256"],
        training_mix_sha256=run_manifest_sha256,
        generation=0,
    )


def complete_generation(
    *,
    output: Path,
    result: dict[str, object],
    bundle_manifest: dict[str, object],
) -> dict[str, object]:
    if not result["complete"]:
        raise GenerationError("cannot complete a partial learner generation")
    checkpoint_manifest = _load_json(result["checkpoint"] / "manifest.json")
    report: dict[str, object] = {
        "contract_id": GENERATION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "generation": result["generation"],
        "training_mix_sha256": result["training_mix"]["manifest_sha256"],
        "checkpoint_sha256": checkpoint_manifest["checkpoint_sha256"],
        "bundle_sha256": bundle_manifest["bundle_sha256"],
        "progress": asdict(result["progress"]),
        "metrics": result["metrics"],
        "learner_runtime": result["runtime"],
    }
    report["manifest_sha256"] = semantic_sha256(report)
    _write_json_once(Path(output) / "manifest.json", report)
    return report


def learner_from_completed_checkpoint(
    checkpoint: Path, *, device: torch.device
) -> tuple[DenseResMlp, torch.optim.AdamW, LearnerProgress]:
    manifest = _load_json(Path(checkpoint) / "manifest.json")
    model, optimizer, progress = load_learner_checkpoint(
        checkpoint,
        device=device,
        expected_training_mix_sha256=manifest["training_mix_sha256"],
    )
    return model, optimizer, advance_to_next_generation(progress)


def learner_from_warm_start(model: DenseResMlp) -> torch.optim.AdamW:
    return build_learner_optimizer(model)
