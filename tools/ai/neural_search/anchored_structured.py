from __future__ import annotations

import torch
from torch import Tensor, nn

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .model import MASKED_LOGIT
from .structured_model import StructuredActionPolicy


MODEL_ARCHITECTURE = "anchored-structured-residual-v1"
MAX_RESIDUAL_SCALE = 0.25


class AnchoredStructuredPolicy(nn.Module):
    """Keep a frozen parent exact while learning one structured logit residual."""

    __constants__ = [
        "information_state_size",
        "action_count",
        "masked_logit",
        "maximum_residual_scale",
    ]

    def __init__(
        self,
        parent: nn.Module,
        residual: StructuredActionPolicy,
    ) -> None:
        super().__init__()
        self.information_state_size = INFORMATION_STATE_SIZE
        self.action_count = ACTION_COUNT
        self.masked_logit = MASKED_LOGIT
        self.maximum_residual_scale = MAX_RESIDUAL_SCALE
        self.parent = parent
        self.residual = residual
        for parameter in self.parent.parameters():
            parameter.requires_grad_(False)
        self.raw_residual_scale = nn.Parameter(torch.zeros(1))

    def residual_scale(self) -> Tensor:
        return self.maximum_residual_scale * self.raw_residual_scale.tanh()

    def compose(
        self,
        parent_logits: Tensor,
        residual_logits: Tensor,
        legal_mask: Tensor,
    ) -> Tensor:
        residual = residual_logits.masked_fill(~legal_mask, 0.0)
        logits = parent_logits + self.residual_scale() * residual
        return logits.masked_fill(~legal_mask, self.masked_logit)

    def forward(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        if (
            information_state.ndim != 2
            or information_state.shape[1] != self.information_state_size
            or legal_mask.dtype != torch.bool
            or legal_mask.ndim != 2
            or legal_mask.shape[0] != information_state.shape[0]
            or legal_mask.shape[1] != self.action_count
        ):
            raise ValueError(
                "input shape does not match anchored-structured-residual-v1"
            )
        parent_logits, parent_value = self.parent(information_state, legal_mask)
        residual_logits, residual_value = self.residual(
            information_state, legal_mask
        )
        logits = self.compose(parent_logits, residual_logits, legal_mask)
        actor_value = parent_value + residual_value * 0.0
        return logits, actor_value
