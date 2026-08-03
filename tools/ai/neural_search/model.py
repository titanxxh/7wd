from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE


MODEL_ARCHITECTURE = "dense-resmlp-v1"
HIDDEN_SIZE = 512
RESIDUAL_BLOCKS = 4
MASKED_LOGIT = -1.0e9


class ResidualBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.normalization = nn.LayerNorm(HIDDEN_SIZE)
        self.input = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.output = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)

    def forward(self, value: Tensor) -> Tensor:
        residual = self.normalization(value)
        residual = F.silu(self.input(residual))
        return value + self.output(residual)


class DenseResMlp(nn.Module):
    __constants__ = ["information_state_size", "action_count", "masked_logit"]

    def __init__(self) -> None:
        super().__init__()
        self.information_state_size = INFORMATION_STATE_SIZE
        self.action_count = ACTION_COUNT
        self.masked_logit = MASKED_LOGIT
        self.encoder = nn.Linear(INFORMATION_STATE_SIZE, HIDDEN_SIZE)
        self.blocks = nn.ModuleList(
            ResidualBlock() for _ in range(RESIDUAL_BLOCKS)
        )
        self.final_normalization = nn.LayerNorm(HIDDEN_SIZE)
        self.policy = nn.Linear(HIDDEN_SIZE, ACTION_COUNT)
        self.value = nn.Linear(HIDDEN_SIZE, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if (
            information_state.ndim != 2
            or information_state.shape[1] != self.information_state_size
        ):
            raise ValueError("information state shape does not match dense-resmlp-v1")
        if (
            legal_mask.dtype != torch.bool
            or legal_mask.ndim != 2
            or legal_mask.shape[0] != information_state.shape[0]
            or legal_mask.shape[1] != self.action_count
        ):
            raise ValueError("legal mask shape does not match dense-resmlp-v1")
        hidden = F.silu(self.encoder(information_state))
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_normalization(hidden)
        logits = self.policy(hidden)
        logits = torch.where(
            legal_mask,
            logits,
            torch.full_like(logits, self.masked_logit),
        )
        actor_value = torch.tanh(self.value(hidden)).squeeze(-1)
        return logits, actor_value


@dataclass(frozen=True)
class Losses:
    total: Tensor
    policy: Tensor
    value: Tensor


def expert_policy_loss(
    logits: Tensor, legal_mask: Tensor, expert_action: Tensor
) -> Tensor:
    if expert_action.dtype != torch.long or expert_action.ndim != 1:
        raise ValueError("expert actions must be a one-dimensional int64 tensor")
    if logits.ndim != 2 or legal_mask.shape != logits.shape:
        raise ValueError("expert policy tensors have incompatible shapes")
    selected_is_legal = legal_mask.gather(1, expert_action[:, None]).squeeze(1)
    if not bool(torch.all(selected_is_legal).item()):
        raise ValueError("expert action is not legal")
    return F.cross_entropy(logits, expert_action)


def self_play_losses(
    logits: Tensor,
    legal_mask: Tensor,
    actor_value: Tensor,
    visit_distribution: Tensor,
    terminal_return: Tensor,
) -> Losses:
    if logits.shape != legal_mask.shape or logits.shape != visit_distribution.shape:
        raise ValueError("self-play policy tensors have incompatible shapes")
    if actor_value.shape != terminal_return.shape or actor_value.ndim != 1:
        raise ValueError("self-play value tensors have incompatible shapes")
    if not bool(torch.all(visit_distribution[~legal_mask] == 0).item()):
        raise ValueError("self-play visits include an illegal action")
    mass = visit_distribution.sum(dim=1)
    if not bool(torch.allclose(mass, torch.ones_like(mass), atol=1e-6, rtol=0)):
        raise ValueError("self-play visit distributions must sum to one")
    if not bool(torch.all(torch.isfinite(terminal_return)).item()) or not bool(
        torch.all((terminal_return >= -1) & (terminal_return <= 1)).item()
    ):
        raise ValueError("terminal returns must be finite and bounded")
    log_probabilities = F.log_softmax(logits, dim=1)
    policy = -(visit_distribution * log_probabilities).sum(dim=1).mean()
    value = F.mse_loss(actor_value, terminal_return)
    return Losses(total=policy + value, policy=policy, value=value)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def export_torchscript(model: DenseResMlp, output: Path) -> Path:
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    scripted = torch.jit.script(export_model)
    torch.jit.save(scripted, output)
    return output
