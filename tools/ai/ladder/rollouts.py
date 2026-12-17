"""On-policy games against the current network, past versions and rule bots."""

import multiprocessing as mp
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyspiel
import torch

from .model import ACTIONS, OBSERVATION
from .opponents import TunedGreedy, rule_groups
from .selfplay import Decision, Episode, Lane


FEATURE_BLOCK_ROWS = 8192


@dataclass
class Match:
    episode: Episode
    opponent: str
    learner: int | None  # Both seats supply on-policy decisions in a mirror game.
    snapshot: int | None = None


class Observer:
    def __init__(self, game):
        observer = game.make_observer(pyspiel.IIGObservationType(perfect_recall=False), {})
        self.buffer = pyspiel._Observation(game, observer)
        self.view = np.frombuffer(self.buffer, np.float32)
        if self.view.shape != (OBSERVATION,) or game.num_distinct_actions() != ACTIONS:
            raise ValueError("unexpected observation or registry size")

    def write(self, state, seat, target):
        self.buffer.set_from(state, seat)
        target[:] = self.view


def reorder_features(blocks, order):
    rows = len(order)
    if rows != sum(block.size(0) for block in blocks):
        raise ValueError("unused rollout features")
    if not order.is_cuda or rows < FEATURE_BLOCK_ROWS:
        return torch.cat(blocks).index_select(0, order)

    # Each copy is about 1 GB. Slightly longer games would otherwise leave
    # behind pairs of cached CUDA blocks too small for the next update.
    capacity = rows + (-rows % FEATURE_BLOCK_ROWS)

    def buffer():
        return blocks[0].new_empty((capacity, blocks[0].size(1)))[:rows]

    # Only storage capacity is rounded. PPO sees exactly the sampled rows.
    data = torch.cat(blocks, out=buffer())
    return torch.index_select(data, 0, order, out=buffer())


class Features:
    """Retain fixed perspective inputs on the GPU until this update is packed."""

    def __init__(self):
        self.rows = defaultdict(list)
        self.blocks = []
        self.size = 0

    def record(self, lanes, encoded):
        self.blocks.append(encoded)
        for index, lane in enumerate(lanes):
            self.rows[lane.seed].append(self.size + index)
        self.size += len(lanes)

    def pack(self, matches, model):
        # Games finish at different times. Restore game/decision order for GAE.
        device = next(model.parameters()).device
        order, uncached = [], []
        for match in matches:
            ep = match.episode
            if ep.seed in self.rows:
                indices = self.rows[ep.seed]
                if len(indices) != len(ep.decisions):
                    raise ValueError("missing cached decision")
                order.extend(indices)
            else:
                start = self.size + len(uncached)
                order.extend(range(start, start + len(ep.decisions)))
                uncached.extend(ep.decisions)
        blocks = self.blocks.copy()
        for i in range(0, len(uncached), FEATURE_BLOCK_ROWS):
            obs = np.stack([s.observation for s in uncached[i:i + FEATURE_BLOCK_ROWS]])
            blocks.append(model.inputs(torch.from_numpy(obs).to(device)))
        return reorder_features(blocks, torch.tensor(order, device=device))


def padded_actions(legal):
    ids = np.full((len(legal), max(map(len, legal))), -1, dtype=np.int64)
    for i, actions in enumerate(legal):
        ids[i, :len(actions)] = actions
    return ids


def _choose(model, lanes, observer, save, cache=None):
    device = next(model.parameters()).device
    obs = np.empty((len(lanes), OBSERVATION), dtype=np.float32)
    legal = []
    seats = []
    for i, lane in enumerate(lanes):
        state = lane.state
        seat = state.current_player()
        seats.append(seat)
        observer.write(state, seat, obs[i])
        legal.append(state.legal_actions())
    ids = torch.from_numpy(padded_actions(legal)).to(device)
    encoded = model.inputs(torch.from_numpy(obs).to(device))
    if cache is not None:
        cache.record(lanes, encoded)
    logits, values = model.policy.legal_heads(model.policy.trunk(encoded), ids)
    logp = logits.log_softmax(1).cpu().numpy()
    weights = np.exp(logp)
    values = values.cpu().tolist()
    for i, lane in enumerate(lanes):
        seat, actions = seats[i], legal[i]
        column = lane.policy[seat].choices(range(len(actions)), weights=weights[i, :len(actions)].tolist())[0]
        action = actions[column]
        if save:
            lane.decisions.append(
                Decision(seat, obs[i], actions, action, float(logp[i, column]), values[i])
            )
        lane.state.apply_action(action)


@torch.inference_mode()
def play_matches(model, seeds, opponent="self", history=None, snapshot=None, cache=None):
    """All seeds are independent. Even and odd seeds alternate the learning seat."""
    game = pyspiel.load_game("seven_wonders_duel")
    observer = Observer(game)
    bots = None
    if isinstance(opponent, TunedGreedy):
        bots = [pyspiel.load_bot("duel_tuned_greedy", game, p, {"token": opponent.token})
                for p in (0, 1)]
        opponent = "tuned_greedy"
    elif opponent in ("greedy", "one_step"):
        bots = [pyspiel.load_bot("duel_" + opponent, game, p) for p in (0, 1)]
    elif opponent == "history":
        if history is None or snapshot is None:
            raise ValueError("a historical opponent must be frozen and identified")
    elif opponent != "self":
        raise ValueError("unknown opponent")

    lanes = [Lane(game, seed) for seed in seeds]
    active = lanes
    while active := [lane for lane in active if lane.advance()]:
        if opponent == "self":
            _choose(model, active, observer, True, cache)
            continue
        current, others = [], []
        for lane in active:
            seat = lane.state.current_player()
            if seat == lane.seed % 2:
                current.append(lane)
            elif bots is None:
                others.append(lane)
            else:
                lane.state.apply_action(bots[seat].step(lane.state))
        if current:
            _choose(model, current, observer, True, cache)
        if others:
            _choose(history, others, observer, False)
    return [
        Match(l.episode(), opponent, None if opponent == "self" else l.seed % 2, snapshot)
        for l in lanes
    ]


def _init_worker(shared):
    global _actor
    os.environ["DUEL_BOT_SERIAL"] = "1"
    torch.set_num_threads(1)
    _actor = shared.eval()


def _rule_batch(opponent, seeds):
    return play_matches(_actor, seeds, opponent)


def batches(start, count, size):
    for first in range(start, start + count, size):
        yield range(first, min(first + size, start + count))


class Pool:
    """Run independent CPU games while the GPU samples both neural matchups."""

    def __init__(self, model, jobs):
        from copy import deepcopy

        self.actor = deepcopy(model).cpu().requires_grad_(False).share_memory()
        self.history = deepcopy(model).requires_grad_(False).eval()
        self.workers = ProcessPoolExecutor(
            max_workers=jobs, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(self.actor,),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.workers.shutdown(wait=True, cancel_futures=True)

    def collect(self, model, first_seed, games, one_step, snapshots, batch=384, cache=None,
                tuned=None):
        if first_seed % 2:
            raise ValueError("start with an even seed")
        groups = rule_groups(games, one_step, tuned)
        start = time.monotonic()
        # Previous futures must all have completed before publishing new weights.
        self.actor.load_state_dict(model.state_dict())
        nrules = games // 4
        tasks = []
        offset = 0
        for name, count in groups:
            size = 1 if name == "one_step" else 8
            for seeds in batches(first_seed + offset, count, size):
                tasks.append(self.workers.submit(_rule_batch, name, seeds))
            offset += count

        matches = []
        for seeds in batches(first_seed + nrules, games // 2, batch):
            matches.extend(play_matches(model, seeds, cache=cache))

        rng = random.Random(f"snapshot/{first_seed}")
        for seeds in batches(first_seed + games - nrules, nrules, min(batch, 128)):
            index = rng.choice(sorted(snapshots))
            self.history.load_state_dict(snapshots[index])
            matches.extend(play_matches(model, seeds, "history", self.history, index, cache))
        neural_seconds = time.monotonic() - start
        for task in tasks:
            matches.extend(task.result())
        matches.sort(key=lambda m: m.episode.seed)
        if [m.episode.seed for m in matches] != list(range(first_seed, first_seed + games)):
            raise RuntimeError("missing, duplicate or out-of-domain match")
        return matches, {"neural_seconds": neural_seconds, "rollout_seconds": time.monotonic() - start}
