from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from .model import DenseResMlp, expert_policy_loss, self_play_losses
from .sampling import learner_batch_composition
from .split import RUN_SEED, semantic_sha256
from .warmstart import (
    ADAM_BETAS,
    GRADIENT_CLIP,
    WEIGHT_DECAY,
    initialize_model,
    semantic_state_sha256,
)


LEARNER_CONTRACT_ID = "neural-search-self-play-learner-v1"
LEARNER_CHECKPOINT_CONTRACT_ID = "neural-search-learner-checkpoint-v1"
LEARNER_STEPS_PER_GENERATION = 64
LEARNER_BATCH_SIZE = 2048
LEARNER_LEARNING_RATE = 1.0e-4
DEMONSTRATION_FRACTION = 0.25
SELF_PLAY_FRACTION = 0.75


class LearnerError(RuntimeError):
    pass


@dataclass(frozen=True)
class LearnerConfig:
    steps_per_generation: int = LEARNER_STEPS_PER_GENERATION
    batch_size: int = LEARNER_BATCH_SIZE
    learning_rate: float = LEARNER_LEARNING_RATE
    beta1: float = ADAM_BETAS[0]
    beta2: float = ADAM_BETAS[1]
    weight_decay: float = WEIGHT_DECAY
    gradient_clip: float = GRADIENT_CLIP
    demonstration_policy_fraction: float = DEMONSTRATION_FRACTION
    self_play_policy_fraction: float = SELF_PLAY_FRACTION
    value_source: str = "complete_self_play_terminal_return_only"
    belief_target: str = "absent"

    def validate(self) -> None:
        if self != LearnerConfig():
            raise LearnerError("learner configuration differs from the frozen contract")


@dataclass(frozen=True)
class LearnerProgress:
    generation: int
    update_in_generation: int
    total_updates: int
    demonstration_counter: int
    self_play_counter: int

    def validate(self, config: LearnerConfig = LearnerConfig()) -> None:
        config.validate()
        demonstration_batch, self_play_batch = learner_batch_composition(
            config.batch_size
        )
        if (
            self.generation < 1
            or self.update_in_generation < 0
            or self.update_in_generation > config.steps_per_generation
            or self.total_updates
            != (self.generation - 1) * config.steps_per_generation
            + self.update_in_generation
            or self.demonstration_counter != self.total_updates * demonstration_batch
            or self.self_play_counter != self.total_updates * self_play_batch
        ):
            raise LearnerError("learner progress counters are inconsistent")


@dataclass(frozen=True)
class LearnerMetric:
    total_loss: float
    demonstration_policy_loss: float
    self_play_policy_loss: float
    value_loss: float
    gradient_norm: float


def build_learner_optimizer(
    model: DenseResMlp, config: LearnerConfig = LearnerConfig()
) -> torch.optim.AdamW:
    config.validate()
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )


def learner_step(
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    demonstration_information: Tensor,
    demonstration_legal_mask: Tensor,
    expert_action: Tensor,
    self_play_information: Tensor,
    self_play_legal_mask: Tensor,
    visit_distribution: Tensor,
    terminal_return: Tensor,
    *,
    config: LearnerConfig = LearnerConfig(),
    use_bfloat16: bool = False,
    forward_model=None,
) -> LearnerMetric:
    config.validate()
    demonstration_count = demonstration_information.shape[0]
    self_play_count = self_play_information.shape[0]
    if demonstration_count < 1 or self_play_count != demonstration_count * 3:
        raise LearnerError("learner batch does not have the frozen 25/75 mix")
    if use_bfloat16 and demonstration_information.device.type != "cuda":
        raise LearnerError("BF16 learner is only valid on the gated CUDA path")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    information = torch.cat(
        (demonstration_information, self_play_information), dim=0
    )
    legal_mask = torch.cat(
        (demonstration_legal_mask, self_play_legal_mask), dim=0
    )
    with torch.autocast(
        device_type=information.device.type,
        dtype=torch.bfloat16,
        enabled=use_bfloat16,
    ):
        logits, actor_value = (forward_model or model)(information, legal_mask)
        demonstration_policy = expert_policy_loss(
            logits[:demonstration_count],
            demonstration_legal_mask,
            expert_action,
        )
        self_play = self_play_losses(
            logits[demonstration_count:],
            self_play_legal_mask,
            actor_value[demonstration_count:],
            visit_distribution,
            terminal_return,
        )
        total = (
            config.demonstration_policy_fraction * demonstration_policy
            + config.self_play_policy_fraction * self_play.policy
            + self_play.value
        )
    total.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.gradient_clip
    )
    if not bool(torch.isfinite(total).item()) or not bool(
        torch.isfinite(gradient_norm).item()
    ):
        raise LearnerError("learner produced a non-finite loss or gradient")
    if not any(parameter.grad is not None for parameter in model.value.parameters()):
        raise LearnerError("self-play value target did not reach the value head")
    optimizer.step()
    return LearnerMetric(
        total_loss=float(total.detach().cpu()),
        demonstration_policy_loss=float(demonstration_policy.detach().cpu()),
        self_play_policy_loss=float(self_play.policy.detach().cpu()),
        value_loss=float(self_play.value.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def create_training_mix_manifest(
    *,
    run_manifest_sha256: str,
    demonstration_corpus_sha256: str,
    split_manifest_sha256: str,
    active_generation_manifests: list[tuple[int, str]],
    config: LearnerConfig = LearnerConfig(),
) -> dict[str, object]:
    config.validate()
    for digest in [
        run_manifest_sha256,
        demonstration_corpus_sha256,
        split_manifest_sha256,
        *(digest for _, digest in active_generation_manifests),
    ]:
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise LearnerError("training mix contains an invalid SHA256")
    generations = [generation for generation, _ in active_generation_manifests]
    if generations != sorted(set(generations)) or len(generations) > 4:
        raise LearnerError("training mix generations are not a unique recent window")
    from .sampling import active_generation_weights

    weights = dict(active_generation_weights(generations))
    manifest: dict[str, object] = {
        "contract_id": LEARNER_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "rapid_run_manifest_sha256": run_manifest_sha256,
        "configuration": asdict(config),
        "demonstration": {
            "corpus_manifest_sha256": demonstration_corpus_sha256,
            "split_manifest_sha256": split_manifest_sha256,
            "sampler": "uniform-group-then-game-then-decision",
            "policy_fraction": DEMONSTRATION_FRACTION,
            "value_target": "absent",
        },
        "self_play": {
            "policy_fraction": SELF_PLAY_FRACTION,
            "policy_target": "full_root_visit_distribution",
            "value_target": "complete_terminal_return_actor_perspective",
            "belief_target": "absent",
            "generations": [
                {
                    "generation": generation,
                    "manifest_sha256": digest,
                    "weight": weights[generation],
                }
                for generation, digest in active_generation_manifests
                if generation in weights
            ],
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save_learner_checkpoint(
    root: Path,
    *,
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    progress: LearnerProgress,
    training_mix_sha256: str,
    config: LearnerConfig = LearnerConfig(),
) -> Path:
    progress.validate(config)
    if len(training_mix_sha256) != 64:
        raise LearnerError("training mix SHA256 is invalid")
    root = Path(root).resolve()
    checkpoint = root / (
        f"generation-{progress.generation:06d}-update-{progress.update_in_generation:03d}"
    )
    building = checkpoint.with_name(f"{checkpoint.name}.building-{os.getpid()}")
    if checkpoint.exists() or building.exists():
        raise LearnerError("learner checkpoint already exists")
    building.mkdir(parents=True, mode=0o700)
    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict()
    model_path = building / "model.pt"
    optimizer_path = building / "optimizer.pt"
    torch.save(model_state, model_path)
    torch.save(optimizer_state, optimizer_path)
    model_path.chmod(0o600)
    optimizer_path.chmod(0o600)
    manifest: dict[str, object] = {
        "contract_id": LEARNER_CHECKPOINT_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "training_mix_sha256": training_mix_sha256,
        "progress": asdict(progress),
        "files": {
            "model": {
                "file": "model.pt",
                "bytes": model_path.stat().st_size,
                "sha256": _sha256_file(model_path),
                "state_sha256": semantic_state_sha256(model_state),
            },
            "optimizer": {
                "file": "optimizer.pt",
                "bytes": optimizer_path.stat().st_size,
                "sha256": _sha256_file(optimizer_path),
                "state_sha256": semantic_state_sha256(optimizer_state),
            },
        },
    }
    manifest["checkpoint_sha256"] = semantic_sha256(manifest)
    manifest_path = building / "manifest.json"
    descriptor = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(manifest, indent=2, sort_keys=True))
        target.write("\n")
    os.rename(building, checkpoint)
    return checkpoint


def load_learner_checkpoint(
    checkpoint: Path,
    *,
    device: torch.device,
    expected_training_mix_sha256: str,
    config: LearnerConfig = LearnerConfig(),
) -> tuple[DenseResMlp, torch.optim.AdamW, LearnerProgress]:
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    claimed = manifest.pop("checkpoint_sha256", None)
    if claimed != semantic_sha256(manifest):
        raise LearnerError("learner checkpoint semantic SHA256 differs")
    if (
        manifest.get("contract_id") != LEARNER_CHECKPOINT_CONTRACT_ID
        or manifest.get("training_mix_sha256") != expected_training_mix_sha256
    ):
        raise LearnerError("learner checkpoint belongs to another training mix")
    progress = LearnerProgress(**manifest["progress"])
    progress.validate(config)
    states = {}
    for name, payload in manifest["files"].items():
        path = checkpoint / payload["file"]
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != payload["bytes"]
            or _sha256_file(path) != payload["sha256"]
        ):
            raise LearnerError("learner checkpoint payload differs")
        state = torch.load(path, map_location=device)
        if semantic_state_sha256(state) != payload["state_sha256"]:
            raise LearnerError("learner checkpoint tensor state differs")
        states[name] = state
    model = initialize_model().to(device)
    optimizer = build_learner_optimizer(model, config)
    model.load_state_dict(states["model"])
    optimizer.load_state_dict(states["optimizer"])
    return model, optimizer, progress
