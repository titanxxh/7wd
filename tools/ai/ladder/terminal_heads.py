"""Training targets derived from finished games only, never policy inputs."""

import json
import math
import random
from typing import NamedTuple

import torch


# DuelState::TerminalReason values in state format 11.
REASONS = (None, "military", "science", "political", "civilian", "draw")


class TerminalHeads(NamedTuple):
    seat_outcomes: bool = False
    scoring_margin: bool = False

    @property
    def labels(self):
        if not self.seat_outcomes:
            return REASONS[1:]
        return tuple(f"{r}_{result}" for r in REASONS[1:5] for result in ("win", "loss")) + ("draw",)


def _scoring_draw(episode):
    # A swap can give both players their sixth symbol simultaneously. The
    # engine also calls this a draw, but the displayed scores need not tie.
    if not episode.history:
        if episode.difference:
            raise ValueError("inconsistent scoring draw")
        return True
    import pyspiel
    from .rollouts import _ladder

    state = pyspiel.load_game("seven_wonders_duel").new_initial_state()
    _ladder.replay(state, episode.history, random.Random(episode.seed)._randbelow)
    if not state.is_terminal() or state.returns() != [0, 0]:
        raise ValueError("inconsistent draw history")
    view = json.loads(state.observation_string(0))
    left, right = players = view["referee_players"]
    if view["terminal"][0] != 5 or left["score_total"] - right["score_total"] != episode.difference:
        raise ValueError("inconsistent draw labels")
    if all(p["science_symbols"] >= 6 for p in players):
        return False
    if episode.difference:
        raise ValueError("inconsistent scoring draw")
    return True


def terminal_labels(episode, heads, learner=None):
    """Return outcome and signed score by seat, plus eligibility for the margin loss."""
    reason, returns, score = episode.reason, tuple(episode.returns), episode.difference
    if type(reason) is not int or reason not in range(1, 6):
        raise ValueError("unknown terminal reason")
    if type(score) is not int:
        raise ValueError("expected an integer score difference")
    scoring = reason == 4
    if reason == 5:
        if returns != (0, 0):
            raise ValueError("inconsistent draw returns")
        scoring = _scoring_draw(episode)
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
    return outcomes, (score, -score), scoring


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
