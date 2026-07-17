from typing import NamedTuple

import torch
from torch import nn


INFORMATION_STATE_SIZE = 18134
ACTION_COUNT = 4512
INPUT_PREPROCESSING_VERSION = "signed_log1p_v1"


class ModelContractError(RuntimeError):
    pass


class PolicyDistribution(NamedTuple):
    probabilities: torch.Tensor
    log_probabilities: torch.Tensor
    entropy: torch.Tensor


def preprocess_information_state(information_states):
    return torch.sign(information_states) * torch.log1p(torch.abs(information_states))


class SharedActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList(
            [
                nn.Linear(INFORMATION_STATE_SIZE, 256),
                nn.Linear(256, 256),
            ]
        )
        self.policy_head = nn.Linear(256, ACTION_COUNT)
        self.value_head = nn.Linear(256, 1)

    def forward(self, information_states):
        features = preprocess_information_state(information_states)
        for layer in self.hidden:
            features = torch.relu(layer(features))
        return self.policy_head(features), torch.tanh(self.value_head(features)).squeeze(-1)


def masked_distribution(logits, legal_mask):
    if logits.ndim != 2 or legal_mask.shape != logits.shape:
        raise ModelContractError("logits and legal mask must have the same two-dimensional shape")
    if legal_mask.dtype != torch.bool:
        raise ModelContractError("legal mask must use bool dtype")
    if not torch.all(torch.isfinite(logits)):
        raise ModelContractError("policy logits must be finite")
    if not torch.all(torch.any(legal_mask, dim=-1)):
        raise ModelContractError("each decision must have at least one legal action")
    masked_logits = logits.masked_fill(~legal_mask, -torch.inf)
    log_probabilities = torch.log_softmax(masked_logits, dim=-1)
    probabilities = torch.exp(log_probabilities)
    safe_log_probabilities = log_probabilities.masked_fill(~legal_mask, 0.0)
    entropy = -(probabilities * safe_log_probabilities).sum(dim=-1)
    error = torch.max(torch.abs(probabilities.sum(dim=-1) - 1.0)).item()
    if error > 1e-6:
        raise ModelContractError(f"legal action probability sum error is {error}")
    return PolicyDistribution(probabilities, log_probabilities, entropy)


def assert_information_mask_consistency(information_states, legal_masks):
    if information_states.ndim != 2 or legal_masks.ndim != 2:
        raise ModelContractError("information states and legal masks must be batched")
    if information_states.shape[0] != legal_masks.shape[0]:
        raise ModelContractError("information states and legal masks must have equal batch size")
    observed = {}
    for state, mask in zip(information_states, legal_masks):
        state_key = state.detach().cpu().contiguous().numpy().tobytes()
        mask_key = mask.detach().cpu().contiguous().numpy().tobytes()
        previous = observed.setdefault(state_key, mask_key)
        if previous != mask_key:
            raise ModelContractError("same information state has different legal masks")


class MaskedPolicy(nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.actor_critic = actor_critic

    def forward(self, information_states, legal_masks):
        logits, values = self.actor_critic(information_states)
        masked_logits = logits.masked_fill(~legal_masks, -torch.inf)
        return torch.softmax(masked_logits, dim=-1), values
