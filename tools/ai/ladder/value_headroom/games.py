"""Frozen action sampling and exact state restoration, separate from training."""

from dataclasses import dataclass
import gzip
import json
import random

import numpy as np
import pyspiel
import torch

from ..model import OBSERVATION
from ..rollouts import _ladder
from ..s3a import check, sha256
from ..selfplay import terminal
from . import COUNTS, FIRST, ROOT, RESOLUTION, stream


@dataclass
class Lane:
    state: object
    seed: int
    chance: random.Random
    policy: list


def new_lane(state, root, seat, decision=0, mode=0, k=0):
    # Native Batch reads the low bit to assign a rule bot to the other seat.
    # Swap the two policy streams with the actors on matching deals.
    def key(channel):
        return stream(root, seat if mode else 0, decision, mode, k, channel)
    chance = random.Random(key(0)) if mode else random.Random(root)
    policy = [random.Random(key(1 + (p ^ seat))) for p in (0, 1)]
    return Lane(state, seat, chance, policy)


@torch.inference_mode()
def play(net, lanes, bots=None, device="cuda"):
    batch = _ladder.Batch(lanes, bots is None, bots)
    while batch.advance():
        row = batch.observe(True)
        if row is None:
            continue
        _, obs, ids, order = row
        check(obs.shape[1] == OBSERVATION, "unexpected observation size")
        x, a, index = [torch.from_numpy(r).to(device) for r in (obs, ids, order)]
        hidden = net.policy.trunk(net.inputs(x, index))
        logits, values = net.policy.legal_heads(hidden, a, compact=device == "cpu")
        logp = logits.log_softmax(1).cpu().numpy()
        batch.apply(np.exp(logp), logp, values.cpu().numpy(), None)
    check(all(l.state.is_terminal() for l in lanes), "unfinished continuation")


def batch_games(game, net, deals, bots=None, device="cuda"):
    lanes = [new_lane(game.new_initial_state(), root, p) for root,p in deals]
    play(net, lanes, bots, device)
    for (root, p), lane in zip(deals, lanes, strict=True):
        z, reason, margin = terminal(lane.state)
        yield dict(seed=root, seat=p, reason=RESOLUTION[reason], z=z, margin=margin,
                   history=lane.state.history())


def deals(group):
    seats = (0,) if group in ("extra", "pilot") else (0,1)
    return [(root,seat) for root in range(FIRST[group], FIRST[group]+COUNTS[group]) for seat in seats]


def replay(game, row):
    """Yield before applying the action. Callers clone a retained state explicitly."""
    state = game.new_initial_state()
    rng = random.Random(row["seed"])
    index = 0
    for turn, action in enumerate(row["history"]):
        if state.is_chance_node():
            choices = state.chance_outcomes()
            check(choices[rng.randrange(len(choices))][0] == action, "changed chance stream")
        else:
            check(not state.is_terminal() and action in state.legal_actions(), "invalid move")
            yield index, turn, state, action
            index += 1
        state.apply_action(action)
    z, reason, diff = terminal(state)
    check(row["z"] == z and row["margin"] == diff and RESOLUTION[reason] == row["reason"],
          "terminal score or reason mismatch")


def restore(game, row, turn):
    s = game.new_initial_state()
    for a in row["history"][:turn]:
        s.apply_action(a)
    check(s.current_player() in (0,1) and len(s.legal_actions()) > 1, "invalid selected state")
    return s


def write(file, entries):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as dst, gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0,
                                              compresslevel=2) as out:
        for row in entries:
            out.write(json.dumps(row, separators=(",",":"), allow_nan=False).encode()+b"\n")
    tmp.replace(file)


def read_games(group):
    file = ROOT/"games"/(group+".jsonl.gz")
    yield from read_chunk(file, deals(group))


def read_chunk(file, expected_pairs):
    with gzip.open(file,"rb") as f:
        for row, expected in zip(f, expected_pairs, strict=True):
            data = json.loads(row)
            check((data["seed"], data["seat"]) == expected, "unpaired deal or wrong split")
            yield data


def collect(net, group, target, width=384):
    """Self-play only. No gradients, rewards, examples or optimizer in the loop."""
    game = pyspiel.load_game("seven_wonders_duel")
    pairs = deals(group)
    def records():
        for j in range(0,len(pairs),width):
            yield from batch_games(game, net, pairs[j:j+width])
    write(target, records())
    return sha256(target)
