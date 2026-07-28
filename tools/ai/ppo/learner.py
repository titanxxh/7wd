import copy
import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import torch

from tools.ai.ppo.contract import STREAM_TAGS, derive_seed
from tools.ai.ppo.model import (
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
    masked_distribution,
)


LEARNING_RATE = 3e-4
PPO_CLIP = 0.2
VALUE_COEFFICIENT = 0.5
ENTROPY_COEFFICIENT = 0.01
OPTIMIZER_EPOCHS = 4
MINIBATCH_SIZE = 1024
MAX_GRADIENT_NORM = 0.5
MASTER_SEED = 20260714


class LearnerError(RuntimeError):
    pass


class PpoLoss(NamedTuple):
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    approximate_kl: torch.Tensor
    clip_fraction: torch.Tensor


@dataclass(frozen=True)
class TrainingBatch:
    decisions: tuple
    game_count: int
    terminal_counts: dict


def standardize_advantages(advantages):
    if advantages.ndim != 1 or advantages.numel() == 0:
        raise LearnerError("advantages must be a non-empty vector")
    standard_deviation = advantages.std(unbiased=False)
    if advantages.numel() == 1 or standard_deviation.item() == 0.0:
        return torch.zeros_like(advantages)
    return (advantages - advantages.mean()) / standard_deviation


def ppo_loss(
    new_log_probabilities,
    old_log_probabilities,
    advantages,
    values,
    target_returns,
    entropy,
):
    log_ratio = new_log_probabilities - old_log_probabilities
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * advantages
    policy = -torch.minimum(unclipped, clipped).mean()
    value = torch.square(values - target_returns).mean()
    mean_entropy = entropy.mean()
    total = policy + VALUE_COEFFICIENT * value - ENTROPY_COEFFICIENT * mean_entropy
    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = (torch.abs(ratio - 1.0) > PPO_CLIP).to(torch.float32).mean()
    return PpoLoss(total, policy, value, mean_entropy, approximate_kl, clip_fraction)


def minibatch_indices(sample_count, minibatch_size, seed):
    if sample_count <= 0 or minibatch_size <= 0:
        raise LearnerError("sample and minibatch sizes must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(sample_count, generator=generator).tolist()
    return tuple(
        tuple(permutation[offset : offset + minibatch_size])
        for offset in range(0, sample_count, minibatch_size)
    )


def _validate_decision(decision, expected_return, observed_masks):
    if (
        decision.information_state.shape != (INFORMATION_STATE_SIZE,)
        or decision.information_state.dtype != torch.int16
    ):
        raise LearnerError("information state violates the int16 tensor contract")
    if (
        not decision.legal_actions
        or tuple(sorted(set(decision.legal_actions))) != decision.legal_actions
        or decision.legal_actions[0] < 0
        or decision.legal_actions[-1] >= ACTION_COUNT
    ):
        raise LearnerError("decision legal actions violate the global registry")
    if decision.action not in decision.legal_actions:
        raise LearnerError("decision action is not legal")
    scalars = (
        decision.old_log_probability,
        decision.old_value,
        decision.target_return,
        expected_return,
    )
    if any(not math.isfinite(value) for value in scalars):
        raise LearnerError("decision probabilities, values, and returns must be finite")
    if not -1.0 <= decision.old_value <= 1.0:
        raise LearnerError("old value is outside [-1, 1]")
    if not -1.0 <= decision.target_return <= 1.0:
        raise LearnerError("target return is outside [-1, 1]")
    if decision.target_return != expected_return:
        raise LearnerError("target return does not match the acting player return")
    state_digest = hashlib.blake2b(
        decision.information_state.numpy().tobytes(), digest_size=16
    ).digest()
    previous = observed_masks.setdefault(state_digest, decision.legal_actions)
    if previous != decision.legal_actions:
        raise LearnerError("same information state has different legal masks")


def build_training_batch(trajectories):
    ordered = tuple(sorted(trajectories, key=lambda trajectory: trajectory.task_id))
    if not ordered or len({trajectory.task_id for trajectory in ordered}) != len(ordered):
        raise LearnerError("training batch requires unique complete games")
    decisions = []
    observed_masks = {}
    for trajectory in ordered:
        if trajectory.terminal_reason not in {
            "military",
            "science",
            "political",
            "civilian",
            "draw",
        }:
            raise LearnerError("training trajectory has no valid terminal reason")
        if len(trajectory.returns) != 2 or any(
            not math.isfinite(value) or not -1.0 <= value <= 1.0
            for value in trajectory.returns
        ):
            raise LearnerError("training trajectory returns must be finite")
        for decision in trajectory.decisions:
            _validate_decision(
                decision, trajectory.returns[decision.acting_player], observed_masks
            )
            decisions.append(decision)
    if not decisions:
        raise LearnerError("training batch has no current-policy decisions")
    return TrainingBatch(
        decisions=tuple(decisions),
        game_count=len(ordered),
        terminal_counts=dict(
            Counter(trajectory.terminal_reason for trajectory in ordered)
        ),
    )


class PpoLearner:
    def __init__(
        self,
        model,
        master_seed=MASTER_SEED,
        torch_threads=1,
        parent_bc_checkpoint_id=None,
    ):
        if torch_threads <= 0:
            raise LearnerError("Torch thread count must be positive")
        if parent_bc_checkpoint_id is not None and (
            not isinstance(parent_bc_checkpoint_id, str)
            or len(parent_bc_checkpoint_id) != 64
            or any(
                value not in "0123456789abcdef"
                for value in parent_bc_checkpoint_id
            )
        ):
            raise LearnerError("parent BC checkpoint ID must be a SHA-256 digest")
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(torch_threads)
        self.model = model.cpu().train()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.master_seed = master_seed
        self.torch_threads = torch_threads
        self.parent_bc_checkpoint_id = parent_bc_checkpoint_id
        self.update_index = 0
        self.complete_games = 0
        self.current_policy_decisions = 0

    def _minibatch(self, decisions, advantages, indices):
        selected = [decisions[index] for index in indices]
        information_states = torch.stack(
            [decision.information_state for decision in selected]
        ).to(torch.float32)
        legal_masks = torch.zeros((len(selected), ACTION_COUNT), dtype=torch.bool)
        for row, decision in enumerate(selected):
            legal_masks[row, list(decision.legal_actions)] = True
        return (
            information_states,
            legal_masks,
            torch.tensor([decision.action for decision in selected], dtype=torch.int64),
            torch.tensor(
                [decision.old_log_probability for decision in selected],
                dtype=torch.float32,
            ),
            torch.tensor(
                [decision.target_return for decision in selected], dtype=torch.float32
            ),
            advantages[list(indices)],
        )

    def update(self, trajectories, value_only=False, optimizer_epochs=None):
        if not isinstance(value_only, bool):
            raise LearnerError("value-only flag must be boolean")
        if optimizer_epochs is None:
            optimizer_epochs = OPTIMIZER_EPOCHS
        if not isinstance(optimizer_epochs, int) or isinstance(
            optimizer_epochs, bool
        ) or optimizer_epochs <= 0:
            raise LearnerError("optimizer epochs must be a positive integer")
        torch.set_num_threads(self.torch_threads)
        batch = build_training_batch(trajectories)
        decisions = batch.decisions
        advantages = standardize_advantages(
            torch.tensor(
                [
                    decision.target_return - decision.old_value
                    for decision in decisions
                ],
                dtype=torch.float32,
            )
        )
        model_before = copy.deepcopy(self.model.state_dict())
        optimizer_before = copy.deepcopy(self.optimizer.state_dict())
        counters_before = (
            self.update_index,
            self.complete_games,
            self.current_policy_decisions,
        )
        policy_before = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
            if value_only and not name.startswith("value_head.")
        }
        if value_only:
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad_(name.startswith("value_head."))
        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        expected_value_parameters = sum(
            parameter.numel()
            for parameter in self.model.value_head.parameters()
        )
        if value_only and (
            expected_value_parameters <= 0
            or trainable_parameters != expected_value_parameters
        ):
            self.model.requires_grad_(True)
            raise LearnerError("value-only trainable parameter contract failed")
        totals = Counter()
        optimizer_steps = 0
        maximum_gradient_norm = 0.0
        try:
            for epoch in range(optimizer_epochs):
                seed = derive_seed(
                    self.master_seed,
                    STREAM_TAGS["minibatch"],
                    self.update_index,
                    epoch,
                )
                for indices in minibatch_indices(
                    len(decisions), MINIBATCH_SIZE, seed
                ):
                    (
                        information_states,
                        legal_masks,
                        actions,
                        old_log_probabilities,
                        target_returns,
                        minibatch_advantages,
                    ) = self._minibatch(decisions, advantages, indices)
                    logits, values = self.model(information_states)
                    distribution = masked_distribution(logits, legal_masks)
                    new_log_probabilities = distribution.log_probabilities.gather(
                        1, actions.unsqueeze(1)
                    ).squeeze(1)
                    losses = ppo_loss(
                        new_log_probabilities,
                        old_log_probabilities,
                        minibatch_advantages,
                        values,
                        target_returns,
                        distribution.entropy,
                    )
                    if not all(
                        torch.isfinite(value).item() for value in losses
                    ):
                        raise LearnerError("PPO loss must remain finite")
                    illegal_mass = distribution.probabilities[~legal_masks].sum()
                    if illegal_mass.item() != 0.0:
                        raise LearnerError("illegal action probability mass is non-zero")
                    self.optimizer.zero_grad(set_to_none=True)
                    losses.total.backward()
                    if any(
                        parameter.grad is not None
                        and not torch.all(torch.isfinite(parameter.grad)).item()
                        for parameter in self.model.parameters()
                    ):
                        raise LearnerError("PPO gradients must remain finite")
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), MAX_GRADIENT_NORM
                    )
                    if not torch.isfinite(gradient_norm).item():
                        raise LearnerError("PPO gradient norm must remain finite")
                    maximum_gradient_norm = max(
                        maximum_gradient_norm, float(gradient_norm.item())
                    )
                    self.optimizer.step()
                    if any(
                        not torch.all(torch.isfinite(parameter)).item()
                        for parameter in self.model.parameters()
                    ):
                        raise LearnerError("PPO parameters must remain finite")
                    weight = len(indices)
                    totals["weight"] += weight
                    totals["policy"] += float(losses.policy.item()) * weight
                    totals["value"] += float(losses.value.item()) * weight
                    totals["entropy"] += float(losses.entropy.item()) * weight
                    totals["approximate_kl"] += (
                        float(losses.approximate_kl.item()) * weight
                    )
                    totals["clip_fraction"] += (
                        float(losses.clip_fraction.item()) * weight
                    )
                    optimizer_steps += 1
            if value_only and any(
                not torch.equal(value, self.model.state_dict()[name])
                for name, value in policy_before.items()
            ):
                raise LearnerError("value-only update changed frozen policy weights")
        except Exception as error:
            self.model.load_state_dict(model_before)
            self.optimizer.load_state_dict(optimizer_before)
            (
                self.update_index,
                self.complete_games,
                self.current_policy_decisions,
            ) = counters_before
            if isinstance(error, LearnerError):
                raise
            raise LearnerError(f"PPO update failed atomically: {error}") from error
        finally:
            if value_only:
                self.model.requires_grad_(True)

        self.update_index += 1
        self.complete_games += batch.game_count
        self.current_policy_decisions += len(decisions)
        denominator = totals["weight"]
        metric = {
            "update": self.update_index,
            "complete_games": self.complete_games,
            "current_policy_decisions": self.current_policy_decisions,
            "batch_complete_games": batch.game_count,
            "batch_current_policy_decisions": len(decisions),
            "optimizer_steps": optimizer_steps,
            "losses": {
                name: totals[name] / denominator
                for name in (
                    "policy",
                    "value",
                    "entropy",
                    "approximate_kl",
                    "clip_fraction",
                )
            },
            "maximum_gradient_norm_before_clip": maximum_gradient_norm,
            "illegal_probability_mass": 0.0,
            "value_return_mse": math.fsum(
                (decision.old_value - decision.target_return) ** 2
                for decision in decisions
            )
            / len(decisions),
            "terminal_counts": batch.terminal_counts,
            "phase_counts": dict(Counter(decision.phase for decision in decisions)),
            "age_counts": dict(Counter(decision.age for decision in decisions)),
            "seat_counts": dict(
                Counter(decision.acting_player for decision in decisions)
            ),
        }
        if value_only:
            metric.update(
                {
                    "objective": "value_only",
                    "policy_weights_unchanged": True,
                    "trainable_parameters": trainable_parameters,
                }
            )
        return metric
