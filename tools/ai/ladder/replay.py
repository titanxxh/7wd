"""Locate a saved match by seed and verify its full action and chance history."""

import argparse
import json
import random
from pathlib import Path

import pyspiel

from . import DEFAULT_RUN
from .selfplay import REASONS, terminal


def replay(record, actions=False, *, native=False):
    seed, history, rewards, reason, margin, learner, opponent, snapshot = record
    if opponent not in ("greedy", "one_step", "strategist", "tuned_greedy", "history",
                        "self") or (
        learner != (None if opponent == "self" else seed % 2)
        or (snapshot is not None) != (opponent == "history")
    ):
        raise ValueError("invalid match roles")
    chance = random.Random(seed)
    state = pyspiel.load_game("seven_wonders_duel").new_initial_state()
    if native and not actions:
        from .rollouts import _ladder
        counts = _ladder.replay(state, history, chance._randbelow)
    else:
        counts = [0, 0]
        for index, action in enumerate(history):
            if state.is_terminal() or action not in state.legal_actions():
                raise ValueError(f"illegal action at index {index}")
            if state.is_chance_node():
                if chance.choice(state.chance_outcomes())[0] != action:
                    raise ValueError(f"wrong chance outcome at index {index}")
            else:
                seat = state.current_player()
                counts[seat] += 1
                if actions:
                    print(index, seat, state.action_to_string(seat, action))
            state.apply_action(action)
    if terminal(state) != (rewards, reason, margin):
        raise ValueError("terminal labels do not match")
    return {
        "seed": seed, "opponent": opponent, "learner": learner, "snapshot": snapshot,
        "chance": len(history) - sum(counts),
        "decisions": counts, "rewards": rewards,
        "terminal": REASONS[reason], "margin_seat_0": margin,
    }


def lookup(directory, seed):
    with (directory / "updates.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            offset = seed - row["first_seed"]
            if 0 <= offset < row["games"]:
                path = directory / "episodes" / f'{row["update"]:05}.jsonl'
                with path.open() as data:
                    for i, line in enumerate(data):
                        if i == offset:
                            record = json.loads(line)
                            if record[0] != seed:
                                raise ValueError("trajectory out of order")
                            return record
                raise ValueError("missing trajectory in update")
    raise ValueError("seed not in a completed update")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--directory", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--actions", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(lookup(args.directory, args.seed), args.actions)))
