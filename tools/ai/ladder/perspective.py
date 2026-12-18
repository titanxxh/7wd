"""Seat-relative scaling of the existing 1,236-value observation prefix."""

from typing import Optional

import torch
from torch import nn

from .model import ActorCritic
from .terminal_heads import TerminalHeads


class Perspective(nn.Module):
    """Keep hidden placements anonymous and put known material in stable slots."""

    def __init__(self):
        super().__init__()
        order = torch.arange(138)
        reverse = order.clone()
        for left, right, size in ((14, 15, 1), (16, 17, 1), (22, 28, 6), (34, 35, 1)):
            reverse[left:left + size] += right - left
            reverse[right:right + size] -= right - left
        self.register_buffer("columns", torch.stack([order, reverse]))
        scales = torch.ones(138)
        scales[:14] = torch.tensor([1, 11, 2, 48, 6, 187, 3, 5, 5, 4, 1, 4, 6, 5])
        scales[14:18] = 10
        scales[18:22] = 3
        scales[34:36] = 12
        scales[37] = 5
        scales[39] = 10
        scales[41] = 8
        scales[42:] = torch.tensor([48, 6, 187] * 32)
        self.register_buffer("scale", scales)
        self.register_buffer("slots", torch.arange(1, 184))

    def forward(self, information, order: Optional[torch.Tensor] = None):
        # Each row describes the acting player's prefix. No history, hidden
        # identity, terminal label or referee data is needed to order the rows.
        side = (information[:, 2].long() - 1).clamp(0, 1)
        sign = (1 - 2 * side).float().unsqueeze(1)
        header = information.gather(1, self.columns.index_select(0, side)) / self.scale
        ours, theirs = header[:, 22:28], header[:, 28:34]
        header = torch.cat((
            header[:, :9], header[:, 9:10] * sign, header[:, 10:11],
            header[:, 11:12] * sign, header[:, 12:22],
            (ours - theirs).tanh(), (ours + theirs) / 4.0, header[:, 34:],
        ), dim=1)

        cards = information[:, 138:1236].reshape(-1, 183, 6)
        ids = cards[:, :, 1].long()
        owner = cards[:, :, 4]
        relative = torch.where(owner > 1, (5 - 2 * owner) * sign, 0.0)
        position = cards[:, :, 3]
        # Draft positions can be above 3000, influence is normally 0-3.
        # The two constant/redundant fields carry visibility and the face bit.
        features = torch.stack((
            (ids != 0).float() * 0.25,
            cards[:, :, 5].remainder(2) * 0.25,
            (cards[:, :, 2] - 2) / 10.0,
            torch.asinh(position / 20.0) / 10.0,
            relative,
            torch.log1p(cards[:, :, 5]) * 0.4,
        ), dim=2)
        if order is None:
            # Assign anonymous rows to unused slots in public projection order.
            # The slot itself conveys no identity when the known bit is zero.
            occupied = ids.new_zeros((ids.size(0), 184)).scatter_(1, ids, 1)[:, 1:]
            free = (self.slots + 183 * occupied).sort(1).values
            hidden_rank = (ids == 0).long().cumsum(1) - 1
            index = torch.where(ids == 0, free.gather(1, hidden_rank.clamp_min(0)), ids)
            ordered = torch.zeros_like(features).scatter_(
                1, (index - 1).unsqueeze(2).expand_as(features), features
            )
        else:
            # Native rollout batches already know the inverse permutation.
            ordered = features.gather(1, order.unsqueeze(2).expand_as(features))
        return torch.cat((header, ordered.flatten(1)), dim=1)


class Learner(nn.Module):
    def __init__(self, heads=TerminalHeads()):
        super().__init__()
        self.inputs = Perspective()
        self.policy = ActorCritic(heads)

    def forward(self, information, legal):
        return self.policy(self.inputs(information), legal)

    @torch.jit.export
    def ladder_cpu_logits(self, information, legal):
        # The paired runner evaluates one acting seat. Keep the full masked
        # output contract, including the original value head.
        hidden = self.policy.trunk(self.inputs(information))
        actions = torch.nonzero(legal[0]).flatten()
        selected = self.policy.project_rows(hidden, actions)
        logits = torch.full_like(legal, self.policy.masked_logit, dtype=hidden.dtype)
        logits.index_copy_(1, actions, selected)
        return logits, self.policy.value(hidden).squeeze(-1).tanh()
