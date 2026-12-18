"""Masked actor, critic and training-only targets for the ladder."""

import platform
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .terminal_heads import TerminalHeads, split_rows


OBSERVATION = 1236
INFORMATION = 18134
ACTIONS = 4512
MASKED_LOGIT = -1e9
WIDTH = 512
MARGIN_BINS = 45
DGX_TORCH = "2.10.0a0+b558c986e8.nv25.11"


def compact_cpu_policy():
    # The reduction order depends on the BLAS implementation. Only use the
    # path verified on the pinned, single-threaded DGX runtime.
    return (platform.machine() == "aarch64" and torch.get_num_threads() == 1
            and torch.__version__ == DGX_TORCH)


def gb10_runtime(device):
    return (device.type == "cuda" and torch.__version__ == DGX_TORCH
            and torch.version.cuda == "13.0" and not torch.is_autocast_enabled("cuda")
            and torch.backends.cuda.matmul.fp32_precision == "ieee"
            and torch.cuda.get_device_name(device) == "NVIDIA GB10")


@lru_cache(maxsize=None)
def capture_stream(device):
    # CUDA caches allocations per stream. Reusing the side stream across
    # actors and PPO updates prevents a new pool of scratch buffers each time.
    return torch.cuda.Stream(device=device)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH)
        )

    def forward(self, x):
        return x + self.layers(x)


class ActorCritic(nn.Module):
    def __init__(self, heads=TerminalHeads()):
        super().__init__()
        self.terminal_heads = heads
        self.observation_size = OBSERVATION
        self.masked_logit = MASKED_LOGIT
        self.trunk = nn.Sequential(
            nn.Linear(OBSERVATION, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.ReLU(),
            *[Block() for _ in range(4)],
            nn.LayerNorm(WIDTH),
        )
        self.policy = nn.Linear(WIDTH, ACTIONS)
        self.value = nn.Linear(WIDTH, 1)
        self.outcome = nn.Linear(WIDTH, 5)
        self.margin = nn.Linear(WIDTH, MARGIN_BINS)
        if heads.seat_outcomes:
            # Preserve the legacy initialization and RNG stream for every other head.
            expanded = nn.Linear(WIDTH, 9, device="meta")
            expanded.load_state_dict({
                "weight": split_rows(self.outcome.weight.detach()),
                "bias": split_rows(self.outcome.bias.detach(), bias=True),
            }, assign=True)
            self.outcome = expanded

    def _heads(self, hidden, legal):
        logits = self.policy(hidden).masked_fill(~legal, self.masked_logit)
        return logits, self.value(hidden).squeeze(-1).tanh()

    def forward(self, information, legal):
        # Accept the complete runner input and its identical observation prefix.
        hidden = self.trunk(information[:, : self.observation_size])
        return self._heads(hidden, legal)

    def training_heads(self, observation, legal):
        hidden = self.trunk(observation)
        logits, value = self._heads(hidden, legal)
        return logits, value, self.outcome(hidden), self.margin(hidden)

    def project_rows(self, hidden, actions):
        # A one-column linear switches to GEMV with a different reduction.
        # Duplicate that column and discard it to keep GEMM's FP32 order.
        selected = actions.expand(2) if actions.numel() == 1 else actions
        weight = self.policy.weight.index_select(0, selected)
        bias = self.policy.bias.index_select(0, selected)
        return F.linear(hidden, weight, bias)[:, :actions.numel()]

    def legal_heads(self, hidden, ids, compact=False):
        # Materialize a softmax over legal actions only. A padding entry of
        # -1 is never sampled and never contributes a gradient.
        indices = ids.clamp_min(0)
        if compact:
            actions, columns = torch.unique(indices, return_inverse=True)
            logits = self.project_rows(hidden, actions).gather(1, columns)
        else:
            logits = self.policy(hidden).gather(1, indices)
        logits = logits.float()
        values = self.value(hidden).float().squeeze(-1).tanh()
        return logits.masked_fill(ids < 0, self.masked_logit), values


def advantages(decisions, returns, lam=0.95):
    """GAE at each seat's own decision times, gamma=1, terminal rewards only."""
    next_value = list(returns)
    running = [0.0, 0.0]
    result = [0.0] * len(decisions)
    for i in reversed(range(len(decisions))):
        step = decisions[i]
        seat = step.seat
        delta = next_value[seat] - step.value
        running[seat] = delta + lam * running[seat]
        result[i] = running[seat]
        next_value[seat] = step.value
    return result


def ppo_loss(model, obs, mask, actions, old_logp, old_values, adv, outcome, margin,
             margin_valid=None):
    if model.terminal_heads.scoring_margin != (margin_valid is not None):
        raise ValueError("margin mask differs from the terminal configuration")
    if not mask.gather(1, actions[:, None]).all():
        raise ValueError("illegal PPO action")
    return objective(*model.training_heads(obs, mask), actions, old_logp, old_values,
                     adv, outcome, margin, margin_valid)


def objective(logits, values, outcome_logits, margin_logits, actions, old_logp,
              old_values, adv, outcome, margin, margin_valid=None):
    logp = logits.log_softmax(1)
    log_ratio = logp.gather(1, actions[:, None]).squeeze(1) - old_logp
    ratio = log_ratio.exp()
    normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    policy = -torch.minimum(ratio * normalized, ratio.clamp(0.8, 1.2) * normalized).mean()
    value = F.mse_loss(values, old_values + adv)
    entropy = -(logp.exp() * logp).sum(1).mean()
    reason = F.cross_entropy(outcome_logits, outcome)
    # One bucket per point with the two tails clipped at +/-22.
    middle = MARGIN_BINS // 2
    buckets = margin.clamp(-middle, middle) + middle
    if margin_valid is None:
        difference = F.cross_entropy(margin_logits, buckets)
    else:
        # Keep the PPO row denominator, including in an all-immediate minibatch.
        if margin_valid.shape != margin.shape or margin_valid.dtype != torch.bool:
            raise ValueError("expected one boolean margin mask per decision")
        per_row = F.cross_entropy(margin_logits, buckets, reduction="none")
        difference = per_row.masked_fill(~margin_valid, 0.0).mean()
    total = policy + 0.5 * value - 0.03 * entropy + 0.1 * (reason + difference)
    return {
        "total": total,
        "policy": policy,
        "value": value,
        "entropy": entropy,
        "outcome": reason,
        "margin": difference,
        "ratio_error": (ratio - 1).abs().max(),
        "approx_kl": ((ratio - 1) - log_ratio).mean(),
        "clip_fraction": ((ratio - 1).abs() > 0.2).float().mean(),
    }
