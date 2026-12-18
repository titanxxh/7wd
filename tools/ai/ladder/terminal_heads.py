"""Training targets derived from finished games only, never policy inputs."""

import math
from typing import NamedTuple

import torch


# DuelState::TerminalReason values in state format 11.
REASONS = (None, "military", "science", "political", "civilian", "draw")
SCORING_REASONS = (4, 5)


class TerminalHeads(NamedTuple):
    seat_outcomes: bool = False
    scoring_margin: bool = False

    @property
    def labels(self):
        if not self.seat_outcomes:
            return REASONS[1:]
        return tuple(f"{r}_{result}" for r in REASONS[1:5] for result in ("win", "loss")) + ("draw",)


def terminal_labels(episode, heads, learner=None):
    """Return outcome and signed score by seat, plus eligibility for the margin loss."""
    reason, returns, score = episode.reason, tuple(episode.returns), episode.difference
    if type(reason) is not int or reason not in range(1, 6):
        raise ValueError("unknown terminal reason")
    if type(score) is not int:
        raise ValueError("expected an integer score difference")
    if reason == 5:
        if returns != (0, 0) or score != 0:
            raise ValueError("inconsistent scoring draw")
    elif returns not in ((-1, 1), (1, -1)) or (reason == 4 and score * returns[0] < 0):
        raise ValueError("inconsistent terminal returns")
    if learner is not None and (type(learner) is not int or learner not in (0, 1)):
        raise ValueError("invalid learner seat")
    if not episode.decisions or any(
        type(d.seat) is not int or d.seat not in (0, 1) or (learner is not None and d.seat != learner)
        for d in episode.decisions
    ):
        raise ValueError("opponent decision in training data or no learning seat")
    if heads.seat_outcomes:
        outcomes = tuple(2 * (reason - 1) + int(r < 0) for r in returns)
    else:
        outcomes = (reason - 1, reason - 1)
    return outcomes, (score, -score), reason in SCORING_REASONS


def reason_probabilities(logits):
    """Compare predictions in the original five engine categories."""
    if logits.shape[-1] == 5:
        return logits.softmax(-1)
    if logits.shape[-1] != 9:
        raise ValueError("expected five or nine outcome logits")
    probs = logits.softmax(-1)
    paired = probs[..., :8].unflatten(-1, (4, 2)).sum(-1)
    return torch.cat((paired, probs[..., 8:]), dim=-1)


def margin_metrics(loss, valid, count):
    """Report per-decision support independently of the number of PPO epochs."""
    return {
        "margin_valid_rows": valid,
        "margin_valid_fraction": valid / count,
        "margin_valid_ce": loss * count / valid if valid else None,
    }


def split_rows(tensor, *, bias=False, scale=1.0):
    """Split four decisive types, leaving the draw row untouched."""
    if tensor.ndim not in (1, 2) or tensor.size(0) != 5:
        raise ValueError("expected five original outcome rows")
    decisive = tensor[:4].repeat_interleave(2, dim=0)
    if bias:
        decisive.sub_(math.log(2))
    if scale != 1.0:
        decisive.mul_(scale)
    return torch.cat((decisive, tensor[4:]))
