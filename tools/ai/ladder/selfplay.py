"""One process advances independent games and batches one decision per live seat."""

import json
import math
import random
from dataclasses import dataclass

import numpy as np
import pyspiel
import torch

from .model import ACTIONS, INFORMATION, OBSERVATION, advantages, ppo_loss
from .terminal_heads import REASONS, margin_metrics, terminal_labels


@dataclass
class Decision:
    seat: int
    observation: np.ndarray
    legal: list[int]
    action: int
    logp: float
    value: float


@dataclass
class Episode:
    seed: int
    history: list[int]
    decisions: list[Decision]
    returns: list[float]
    reason: int
    difference: int

    def transcript(self):
        return (
            json.dumps(
                [self.seed, self.history, self.returns, self.reason, self.difference],
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            + b"\n"
        )


def terminal(state):
    if not state.is_terminal():
        raise ValueError("premature terminal labels")
    # Scoring is read only after play. No terminal data enters the policy.
    view = json.loads(state.observation_string(0))
    reason, winner = view["terminal"]
    returns = state.returns()
    if reason not in range(1, 6) or (reason != 5 and winner not in (0, 1)):
        raise ValueError("unknown terminal")
    if returns != ([0, 0] if reason == 5 else [1 - 2 * winner, 2 * winner - 1]):
        raise ValueError("terminal return sign mismatch")
    left, right = view["referee_players"]
    return returns, reason, left["score_total"] - right["score_total"]


def inputs(observations, legal, device):
    masks = np.zeros((len(legal), ACTIONS), dtype=np.bool_)
    for index, actions in enumerate(legal):
        if not actions:
            raise ValueError("decision without legal moves")
        masks[index, actions] = True
    obs = np.asarray(observations, dtype=np.float32)
    return torch.from_numpy(obs).to(device), torch.from_numpy(masks).to(device)


class Lane:
    def __init__(self, game, seed):
        self.seed = seed
        self.state = game.new_initial_state()
        self.chance = random.Random(seed)
        self.policy = [random.Random(f"{seed}/{seat}") for seat in range(2)]
        self.decisions = []

    def advance(self):
        # All Duel chance nodes are uniform shuffles over the remaining slots.
        while self.state.is_chance_node():
            self.state.apply_action(self.chance.choice(self.state.chance_outcomes())[0])
        return not self.state.is_terminal()

    def episode(self):
        return Episode(self.seed, self.state.history(), self.decisions, *terminal(self.state))


@torch.inference_mode()
def play(seeds, model=None):
    game = pyspiel.load_game("seven_wonders_duel")
    if (
        game.num_distinct_actions(),
        game.observation_tensor_size(),
        game.information_state_tensor_size(),
    ) != (ACTIONS, OBSERVATION, INFORMATION):
        raise ValueError("incompatible game tensor contract")
    lanes = [Lane(game, seed) for seed in seeds]
    active = lanes
    while active := [lane for lane in active if lane.advance()]:
        seats = [lane.state.current_player() for lane in active]
        legal = [lane.state.legal_actions() for lane in active]
        if model is None:
            for lane, seat, actions in zip(active, seats, legal):
                lane.state.apply_action(lane.policy[seat].choice(actions))
            continue

        # The engine writes ObservationTensor verbatim at offset 0 of the
        # information tensor. Avoid boxing the unused 16,898 history entries.
        obs = np.asarray(
            [lane.state.observation_tensor(seat) for lane, seat in zip(active, seats)],
            dtype=np.float32,
        )
        x, mask = inputs(obs, legal, next(model.parameters()).device)
        logits, values = model(x, mask)
        logp = logits.log_softmax(1).cpu().numpy()
        values = values.cpu().tolist()
        for i, lane in enumerate(active):
            seat, actions = seats[i], legal[i]
            weights = np.exp(logp[i, actions]).tolist()
            action = lane.policy[seat].choices(actions, weights=weights)[0]
            lane.decisions.append(
                Decision(
                    seat,
                    obs[i],
                    actions,
                    action,
                    float(logp[i, action]),
                    values[i],
                )
            )
            lane.state.apply_action(action)
    return [lane.episode() for lane in lanes]


def verify(episode, learner=None):
    """Independently replay the full chance and player history with pyspiel."""
    game = pyspiel.load_game("seven_wonders_duel")
    state = game.new_initial_state()
    # Use the full perfect-recall information state as an independent
    # reference. Keep it in a buffer instead of boxing 18,134 Python floats
    # on every decision just to check the observation prefix.
    observer = game.make_observer(pyspiel.IIGObservationType(perfect_recall=True), {})
    buffer = pyspiel._Observation(game, observer)
    information = np.frombuffer(buffer, np.float32)
    if information.shape != (INFORMATION,):
        raise ValueError("unexpected information state size")
    index = 0
    if len(episode.history) > game.max_history_length():
        raise ValueError("oversize trajectory")
    for action in episode.history:
        if state.is_terminal() or action not in state.legal_actions():
            raise ValueError("illegal replay action")
        if not state.is_chance_node() and (
            learner is None or state.current_player() == learner
        ):
            if index >= len(episode.decisions):
                raise ValueError(f"missing decision {index}")
            step = episode.decisions[index]
            seat = state.current_player()
            buffer.set_from(state, seat)
            if (
                step.seat != seat
                or step.action != action
                or step.legal != state.legal_actions()
                or not math.isfinite(step.logp)
                or step.logp > 0
                or not -1 <= step.value <= 1
                or not np.array_equal(step.observation, information[:OBSERVATION])
            ):
                raise ValueError(f"invalid decision {index}")
            index += 1
        state.apply_action(action)
    if index != len(episode.decisions) or terminal(state) != (
        episode.returns,
        episode.reason,
        episode.difference,
    ):
        raise ValueError("invalid trajectory labels")


def dry_loss(model, episodes, batch_size=4096):
    """Compute all PPO minibatches and gradients without constructing an optimizer."""
    rows = []
    heads = model.terminal_heads
    for episode in episodes:
        verify(episode)
        labels, scores, scored = terminal_labels(episode, heads)
        adv = advantages(episode.decisions, episode.returns)
        for step, estimate in zip(episode.decisions, adv):
            rows.append((step, estimate, labels[step.seat], scores[step.seat], scored))
    if not rows:
        raise ValueError("no policy decisions")
    device = next(model.parameters()).device
    totals = {}
    for start in range(0, len(rows), batch_size):
        steps, estimates, outcomes, margins, valid = zip(*rows[start : start + batch_size])
        obs, mask = inputs([s.observation for s in steps], [s.legal for s in steps], device)
        losses = ppo_loss(
            model,
            obs,
            mask,
            torch.tensor([s.action for s in steps], device=device),
            torch.tensor([s.logp for s in steps], device=device),
            torch.tensor([s.value for s in steps], device=device),
            torch.tensor(estimates, device=device),
            torch.tensor(outcomes, device=device),
            torch.tensor(margins, device=device),
            torch.tensor(valid, device=device) if heads.scoring_margin else None,
        )
        model.zero_grad(set_to_none=True)
        losses["total"].backward()
        if any(p.grad is None or not p.grad.isfinite().all() for p in model.parameters()):
            raise ValueError("missing or non-finite gradient")
        for key, loss in losses.items():
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"non-finite {key}")
            if key == "ratio_error":
                totals[key] = max(totals.get(key, 0), value)
            else:
                totals[key] = totals.get(key, 0) + value * len(steps) / len(rows)
    model.zero_grad(set_to_none=True)
    if heads.scoring_margin:
        totals.update(margin_metrics(totals["margin"], sum(row[-1] for row in rows), len(rows)))
    return totals
