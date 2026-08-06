from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import torch

from tools.ai.neural_search.model import DenseResMlp
from tools.ai.ppo.contract import STREAM_TAGS, derive_seed
from tools.ai.ppo.learner import minibatch_indices, standardize_advantages
from tools.ai.ppo.model import ACTION_COUNT, INFORMATION_STATE_SIZE

from .contract import frozen_contract


PPO_CLIP = 0.2
VALUE_COEFFICIENT = 0.5
MINIBATCH_SIZE = 1024
OPTIMIZER_EPOCHS = 4


class RegularizedPgError(RuntimeError):
    pass


class RegularizedPpoLoss(NamedTuple):
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    normalized_entropy: torch.Tensor
    reverse_kl: torch.Tensor
    forward_kl: torch.Tensor
    approximate_kl: torch.Tensor
    clip_fraction: torch.Tensor


@dataclass(frozen=True)
class RegularizedTrainingBatch:
    decisions: tuple
    game_count: int
    terminal_counts: dict


def regularized_ppo_loss(
    *,
    legal_logits,
    legal_mask,
    behavior_log_probabilities,
    selected_offsets,
    advantages,
    values,
    target_returns,
    entropy_coefficient,
    reverse_kl_coefficient,
):
    if (
        not isinstance(legal_logits, torch.Tensor)
        or legal_logits.ndim != 2
        or legal_logits.shape[0] == 0
        or legal_logits.shape[1] == 0
        or legal_mask.dtype != torch.bool
        or legal_mask.shape != legal_logits.shape
        or behavior_log_probabilities.shape != legal_logits.shape
        or selected_offsets.dtype != torch.int64
        or selected_offsets.shape != (legal_logits.shape[0],)
        or advantages.shape != (legal_logits.shape[0],)
        or values.shape != (legal_logits.shape[0],)
        or target_returns.shape != (legal_logits.shape[0],)
    ):
        raise RegularizedPgError("regularized PPO tensor shapes differ")
    if (
        not bool(torch.all(torch.any(legal_mask, dim=1)).item())
        or not bool(torch.all(selected_offsets >= 0).item())
        or not bool(torch.all(selected_offsets < legal_logits.shape[1]).item())
    ):
        raise RegularizedPgError("regularized PPO legal support is empty or invalid")
    if (
        not bool(torch.all(torch.isfinite(legal_logits)).item())
        or not bool(torch.all(torch.isfinite(behavior_log_probabilities)).item())
        or not bool(torch.all(torch.isfinite(advantages)).item())
        or not bool(torch.all(torch.isfinite(values)).item())
        or not bool(torch.all(torch.isfinite(target_returns)).item())
        or not math.isfinite(entropy_coefficient)
        or not math.isfinite(reverse_kl_coefficient)
        or entropy_coefficient < 0.0
        or reverse_kl_coefficient < 0.0
    ):
        raise RegularizedPgError("regularized PPO inputs must be finite")
    masked_logits = legal_logits.masked_fill(~legal_mask, -torch.inf)
    new_log_probabilities = torch.log_softmax(masked_logits, dim=-1)
    new_probabilities = torch.exp(new_log_probabilities)
    safe_new_logs = new_log_probabilities.masked_fill(~legal_mask, 0.0)
    safe_behavior_logs = behavior_log_probabilities.masked_fill(~legal_mask, 0.0)
    behavior_probabilities = torch.exp(safe_behavior_logs) * legal_mask
    behavior_mass = behavior_probabilities.sum(dim=-1)
    if not torch.allclose(
        behavior_mass,
        torch.ones_like(behavior_mass),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise RegularizedPgError("behavior legal probability mass must equal one")
    selected_is_legal = legal_mask.gather(1, selected_offsets.unsqueeze(1)).squeeze(1)
    if not bool(torch.all(selected_is_legal).item()):
        raise RegularizedPgError("selected offset is not legal")

    selected_new_logs = new_log_probabilities.gather(
        1, selected_offsets.unsqueeze(1)
    ).squeeze(1)
    selected_behavior_logs = behavior_log_probabilities.gather(
        1, selected_offsets.unsqueeze(1)
    ).squeeze(1)
    log_ratio = selected_new_logs - selected_behavior_logs
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * advantages
    policy = -torch.minimum(unclipped, clipped).mean()
    value = torch.square(values - target_returns).mean()

    decision_entropy = -(new_probabilities * safe_new_logs).sum(dim=-1)
    entropy = decision_entropy.mean()
    legal_counts = legal_mask.sum(dim=-1).to(legal_logits.dtype)
    normalized = decision_entropy / torch.log(legal_counts.clamp_min(2.0))
    normalized = torch.where(
        legal_counts > 1.0, normalized, torch.zeros_like(normalized)
    )
    normalized_entropy = normalized.mean()

    reverse_kl = (
        (new_probabilities * (safe_new_logs - safe_behavior_logs)).sum(dim=-1).mean()
    )
    forward_kl = (
        (behavior_probabilities * (safe_behavior_logs - safe_new_logs))
        .sum(dim=-1)
        .mean()
    )
    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = (torch.abs(ratio - 1.0) > PPO_CLIP).to(legal_logits.dtype).mean()
    total = (
        policy
        + VALUE_COEFFICIENT * value
        - entropy_coefficient * entropy
        + reverse_kl_coefficient * reverse_kl
    )
    return RegularizedPpoLoss(
        total=total,
        policy=policy,
        value=value,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        reverse_kl=reverse_kl,
        forward_kl=forward_kl,
        approximate_kl=approximate_kl,
        clip_fraction=clip_fraction,
    )


def _validate_decision(decision, expected_return, observed_masks):
    if (
        decision.information_state.shape != (INFORMATION_STATE_SIZE,)
        or decision.information_state.dtype != torch.int16
    ):
        raise RegularizedPgError("information state violates the int16 contract")
    if (
        not decision.legal_actions
        or tuple(sorted(set(decision.legal_actions))) != decision.legal_actions
        or decision.legal_actions[0] < 0
        or decision.legal_actions[-1] >= ACTION_COUNT
    ):
        raise RegularizedPgError("legal actions violate the global registry")
    if decision.action not in decision.legal_actions:
        raise RegularizedPgError("selected action is not legal")
    if len(decision.old_legal_log_probabilities) != len(decision.legal_actions):
        raise RegularizedPgError("complete behavior legal distribution is required")
    if any(
        not math.isfinite(value)
        for value in (
            *decision.old_legal_log_probabilities,
            decision.old_log_probability,
            decision.old_value,
            decision.target_return,
            expected_return,
        )
    ):
        raise RegularizedPgError("decision values must be finite")
    selected_offset = decision.legal_actions.index(decision.action)
    if (
        decision.old_log_probability
        != decision.old_legal_log_probabilities[selected_offset]
    ):
        raise RegularizedPgError("selected behavior log probability differs")
    if (
        abs(
            math.fsum(math.exp(value) for value in decision.old_legal_log_probabilities)
            - 1.0
        )
        > 1.0e-6
    ):
        raise RegularizedPgError("behavior legal probability mass must equal one")
    if (
        not -1.0 <= decision.old_value <= 1.0
        or not -1.0 <= decision.target_return <= 1.0
        or decision.target_return != expected_return
    ):
        raise RegularizedPgError("value or terminal return contract differs")
    state_digest = hashlib.blake2b(
        decision.information_state.numpy().tobytes(), digest_size=16
    ).digest()
    previous = observed_masks.setdefault(state_digest, decision.legal_actions)
    if previous != decision.legal_actions:
        raise RegularizedPgError("same information state has different legal actions")


def build_regularized_training_batch(trajectories):
    ordered = tuple(sorted(trajectories, key=lambda trajectory: trajectory.task_id))
    if not ordered or len({trajectory.task_id for trajectory in ordered}) != len(
        ordered
    ):
        raise RegularizedPgError("training batch requires unique complete games")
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
            raise RegularizedPgError("trajectory has no valid terminal reason")
        if len(trajectory.returns) != 2 or any(
            not math.isfinite(value) or not -1.0 <= value <= 1.0
            for value in trajectory.returns
        ):
            raise RegularizedPgError("trajectory returns are invalid")
        for decision in trajectory.decisions:
            _validate_decision(
                decision,
                trajectory.returns[decision.acting_player],
                observed_masks,
            )
            decisions.append(decision)
    if not decisions:
        raise RegularizedPgError("training batch has no policy decisions")
    return RegularizedTrainingBatch(
        decisions=tuple(decisions),
        game_count=len(ordered),
        terminal_counts=dict(
            Counter(trajectory.terminal_reason for trajectory in ordered)
        ),
    )


class DenseRegularizedPpoLearner:
    def __init__(self, model, *, arm_id, master_seed, device):
        if not isinstance(model, DenseResMlp):
            raise RegularizedPgError("learner requires dense-resmlp-v1")
        arm = next(
            (value for value in frozen_contract()["arms"] if value["id"] == arm_id),
            None,
        )
        if arm is None:
            raise RegularizedPgError("unknown regularized PG arm")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RegularizedPgError("CUDA learner device is unavailable")
        torch.use_deterministic_algorithms(True)
        self.model = (
            copy.deepcopy(model).to(device=self.device, dtype=torch.float32).train()
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=arm["learning_rate"],
            betas=(0.9, 0.999),
            eps=1.0e-8,
            weight_decay=0.0,
        )
        self.arm = arm
        self.master_seed = master_seed
        self.update_index = 0
        self.complete_games = 0
        self.current_policy_decisions = 0

    def _minibatch(self, decisions, advantages, indices):
        selected = [decisions[index] for index in indices]
        batch_size = len(selected)
        information_states = torch.stack(
            [decision.information_state for decision in selected]
        ).to(device=self.device, dtype=torch.float32)
        global_legal_mask = torch.zeros(
            (batch_size, ACTION_COUNT), dtype=torch.bool, device=self.device
        )
        maximum_legal = max(len(decision.legal_actions) for decision in selected)
        legal_ids = torch.zeros(
            (batch_size, maximum_legal), dtype=torch.int64, device=self.device
        )
        ragged_mask = torch.zeros(
            (batch_size, maximum_legal), dtype=torch.bool, device=self.device
        )
        behavior_logs = torch.zeros(
            (batch_size, maximum_legal), dtype=torch.float32, device=self.device
        )
        selected_offsets = []
        for row, decision in enumerate(selected):
            count = len(decision.legal_actions)
            ids = torch.tensor(
                decision.legal_actions, dtype=torch.int64, device=self.device
            )
            global_legal_mask[row, ids] = True
            legal_ids[row, :count] = ids
            ragged_mask[row, :count] = True
            behavior_logs[row, :count] = torch.tensor(
                decision.old_legal_log_probabilities,
                dtype=torch.float32,
                device=self.device,
            )
            selected_offsets.append(decision.legal_actions.index(decision.action))
        logits, values = self.model(information_states, global_legal_mask)
        legal_logits = logits.gather(1, legal_ids)
        losses = regularized_ppo_loss(
            legal_logits=legal_logits,
            legal_mask=ragged_mask,
            behavior_log_probabilities=behavior_logs,
            selected_offsets=torch.tensor(
                selected_offsets, dtype=torch.int64, device=self.device
            ),
            advantages=advantages[list(indices)].to(self.device),
            values=values,
            target_returns=torch.tensor(
                [decision.target_return for decision in selected],
                dtype=torch.float32,
                device=self.device,
            ),
            entropy_coefficient=self.arm["entropy_coefficient"],
            reverse_kl_coefficient=self.arm["reverse_kl_coefficient"],
        )
        return losses

    def update(self, trajectories):
        batch = build_regularized_training_batch(trajectories)
        decisions = batch.decisions
        advantages = standardize_advantages(
            torch.tensor(
                [decision.target_return - decision.old_value for decision in decisions],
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
        totals = Counter()
        optimizer_steps = 0
        maximum_gradient_norm = 0.0
        try:
            for epoch in range(OPTIMIZER_EPOCHS):
                seed = derive_seed(
                    self.master_seed,
                    STREAM_TAGS["minibatch"],
                    self.update_index,
                    epoch,
                )
                for indices in minibatch_indices(len(decisions), MINIBATCH_SIZE, seed):
                    losses = self._minibatch(decisions, advantages, indices)
                    if not all(torch.isfinite(value).item() for value in losses):
                        raise RegularizedPgError("regularized PPO loss is non-finite")
                    self.optimizer.zero_grad(set_to_none=True)
                    losses.total.backward()
                    if any(
                        parameter.grad is not None
                        and not torch.all(torch.isfinite(parameter.grad)).item()
                        for parameter in self.model.parameters()
                    ):
                        raise RegularizedPgError(
                            "regularized PPO gradient is non-finite"
                        )
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.arm["max_gradient_norm"]
                    )
                    if not torch.isfinite(gradient_norm).item():
                        raise RegularizedPgError("gradient norm is non-finite")
                    maximum_gradient_norm = max(
                        maximum_gradient_norm, float(gradient_norm.item())
                    )
                    self.optimizer.step()
                    if any(
                        not torch.all(torch.isfinite(parameter)).item()
                        for parameter in self.model.parameters()
                    ):
                        raise RegularizedPgError("model parameter is non-finite")
                    weight = len(indices)
                    totals["weight"] += weight
                    for name in RegularizedPpoLoss._fields:
                        totals[name] += float(getattr(losses, name).detach()) * weight
                    optimizer_steps += 1
        except Exception as error:
            self.model.load_state_dict(model_before)
            self.optimizer.load_state_dict(optimizer_before)
            self.optimizer.zero_grad(set_to_none=True)
            (
                self.update_index,
                self.complete_games,
                self.current_policy_decisions,
            ) = counters_before
            if isinstance(error, RegularizedPgError):
                raise
            raise RegularizedPgError(
                f"regularized PPO update failed atomically: {error}"
            ) from error

        self.update_index += 1
        self.complete_games += batch.game_count
        self.current_policy_decisions += len(decisions)
        denominator = totals["weight"]
        return {
            "update": self.update_index,
            "complete_games": self.complete_games,
            "current_policy_decisions": self.current_policy_decisions,
            "batch_complete_games": batch.game_count,
            "batch_current_policy_decisions": len(decisions),
            "optimizer_steps": optimizer_steps,
            "losses": {
                name: totals[name] / denominator for name in RegularizedPpoLoss._fields
            },
            "maximum_gradient_norm_before_clip": maximum_gradient_norm,
            "illegal_probability_mass": 0.0,
            "terminal_counts": batch.terminal_counts,
        }
