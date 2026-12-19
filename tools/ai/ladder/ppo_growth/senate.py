"""The only experimental change is an additive public Senate projection."""

import torch
from torch import nn
from torch.nn import functional as F

from ..model import WIDTH
from ..s3a import check

KEY = "policy.trunk.0.senate"
FEATURES = 26


def control_features(encoded: torch.Tensor) -> torch.Tensor:
    # Perspective has already made the six influence differences seat-relative.
    # tanh preserves sign. Ties belong to neither player.
    margin = encoded[:, 22:28]
    ours, theirs = margin > 0, margin < 0
    bins = torch.arange(7, device=encoded.device)
    return torch.cat((ours, theirs, ours.sum(1, keepdim=True) == bins,
                      theirs.sum(1, keepdim=True) == bins), 1).to(encoded.dtype)


class SenateInput(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.weight = first.weight
        self.bias = first.bias
        self.senate = nn.Parameter(first.weight.new_zeros((WIDTH, FEATURES)))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(control_features(x), self.senate)


def extend(model, optimizer=None):
    first = model.policy.trunk[0]
    check(isinstance(first, nn.Linear), "Senate input already installed")
    layer = SenateInput(first)
    model.policy.trunk[0] = layer
    if optimizer is not None:
        # Keep all legacy parameter identities, order and moments. The new
        # projection gets its own clock, including after checkpoint restore.
        optimizer.add_param_group({"params": [layer.senate]})


def lift(weights):
    check(KEY not in weights, "cannot replace a learned Senate projection")
    return {**weights, KEY: weights["policy.trunk.0.weight"].new_zeros((WIDTH, FEATURES))}


def check_clocks(optimizer, steps, base):
    check(steps >= base and len(optimizer.param_groups) == 2, "wrong Senate clock origin")
    main, added = (g["params"] for g in optimizer.param_groups)
    check(len(main) == 38 and len(added) == 1 and added[0].shape == (WIDTH, FEATURES)
          and len(optimizer.state) == 38 + int(steps > base)
          and all(p in optimizer.state and float(optimizer.state[p]["step"]) == steps
                  for p in main), "incorrect inherited Adam state")
    if steps == base:
        check(added[0] not in optimizer.state, "expected a fresh projection")
    else:
        check(added[0] in optimizer.state and
              float(optimizer.state[added[0]]["step"]) == steps - base,
              "incorrect projection step")
