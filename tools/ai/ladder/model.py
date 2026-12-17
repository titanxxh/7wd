"""Masked actor, critic and training-only targets for the ladder."""

import torch
from torch import nn
from torch.nn import functional as F


OBSERVATION = 1236
INFORMATION = 18134
ACTIONS = 4512
MASKED_LOGIT = -1e9
WIDTH = 512
MARGIN_BINS = 45


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH)
        )

    def forward(self, x):
        return x + self.layers(x)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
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

    def legal_heads(self, hidden, ids):
        # Materialize a softmax over legal actions only. A padding entry of
        # -1 is never sampled and never contributes a gradient.
        logits = self.policy(hidden).gather(1, ids.clamp_min(0)).float()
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


def ppo_loss(model, obs, mask, actions, old_logp, old_values, adv, outcome, margin):
    if not mask.gather(1, actions[:, None]).all():
        raise ValueError("illegal PPO action")
    return objective(*model.training_heads(obs, mask), actions, old_logp, old_values,
                     adv, outcome, margin)


def objective(logits, values, outcome_logits, margin_logits, actions, old_logp,
              old_values, adv, outcome, margin):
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
    difference = F.cross_entropy(margin_logits, margin.clamp(-middle, middle) + middle)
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
