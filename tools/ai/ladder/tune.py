"""CPU-only CMA-ES for Greedy's eleven heuristic multipliers."""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .__main__ import emit
from .evaluation import evaluate
from .opponents import BOTS, MODULES, TunedGreedy


# Independent of S1 games (2026121700000 + offsets), pilots and Development.
FIRST_DEAL = 2027121700000
SELECTION_DEAL = FIRST_DEAL + 1_000_000


class CMA:
    """Positive rank-mu CMA-ES, maximizing scores, in log multiplier space.

    Adaptation follows Hansen, The CMA Evolution Strategy: A Tutorial, App. A.
    Only the map to a playable policy clips and quantizes the samples.
    """

    def __init__(self, dimension, population, sigma=1.25):
        n = dimension
        self.population = population
        self.sigma = sigma
        self.mean = np.zeros(n)
        self.cov = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.t = 0
        weights = np.log((population + 1) / 2) - np.log(np.arange(1, population // 2 + 1))
        self.weights = weights / weights.sum()
        eff = self.eff = 1 / (self.weights @ self.weights)
        self.cs = (eff + 2) / (n + eff + 5)
        self.ds = 1 + 2 * max(0, math.sqrt((eff - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + eff / n) / (n + 4 + 2 * eff / n)
        self.c1 = 2 / ((n + 1.3) ** 2 + eff)
        self.cm = min(1 - self.c1, 2 * (eff + 1 / eff - 1.75) / ((n + 2) ** 2 + eff))
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

    def ask(self, rng):
        values, basis = np.linalg.eigh(self.cov)
        if values.min() <= 0:
            raise ValueError("CMA covariance is not positive definite")
        axes = np.sqrt(values)
        self.whiten = (basis / axes) @ basis.T
        z = rng.standard_normal((self.population, len(self.mean)))
        return self.mean + self.sigma * ((z * axes) @ basis.T)

    def tell(self, samples, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (self.population,) or not np.isfinite(scores).all():
            raise ValueError("one finite fitness per candidate is required")
        ranked = np.argsort(-scores, kind="stable")[:len(self.weights)]
        steps = (samples[ranked] - self.mean) / self.sigma
        move = self.weights @ steps
        self.mean += self.sigma * move
        self.t += 1
        cs, cc = self.cs, self.cc
        self.ps = ((1 - cs) * self.ps
                   + math.sqrt(cs * (2 - cs) * self.eff) * (self.whiten @ move))
        length = np.linalg.norm(self.ps)
        threshold = (1.4 + 2 / (len(move) + 1)) * self.chi
        h = length / math.sqrt(1 - (1 - cs) ** (2 * self.t)) < threshold
        self.pc = (1 - cc) * self.pc + h * math.sqrt(cc * (2 - cc) * self.eff) * move
        decay = 1 - self.c1 - self.cm + (not h) * self.c1 * cc * (2 - cc)
        self.cov = (decay * self.cov + self.c1 * np.outer(self.pc, self.pc)
                    + self.cm * (steps.T * self.weights) @ steps)
        self.cov = (self.cov + self.cov.T) / 2
        self.sigma *= math.exp((cs / self.ds) * (length / self.chi - 1))
        return int(ranked[0])


def policy(vector):
    units = np.rint(1000 * np.exp(np.clip(vector, math.log(0.001), math.log(8))))
    return TunedGreedy(tuple(map(int, units)))


@lru_cache(maxsize=1)
def _game():
    import pyspiel

    return pyspiel.load_game("seven_wonders_duel")


@lru_cache(maxsize=64)
def _bots(player):
    import pyspiel

    return tuple(pyspiel.load_bot("duel_tuned_greedy", _game(), seat, {"token": player.token})
                 for seat in range(2))


def play_pair(task):
    """Replay the same initial deal and RNG in both directions."""
    seed, candidate, opponent = task
    results = []
    for seat in (0, 1):
        state = _game().new_initial_state()
        chance = random.Random(seed)
        bots = [_bots(candidate if p == seat else opponent)[p] for p in (0, 1)]
        while not state.is_terminal():
            if state.is_chance_node():
                action = chance.choice(state.chance_outcomes())[0]  # uniform shuffle slots
            else:
                action = bots[state.current_player()].step(state)
                if action not in state.legal_actions():
                    raise ValueError(f"illegal tuning action for deal {seed}")
            state.apply_action(action)
        results.append(int(state.returns()[seat]))
    return results


def opponents(pool, count, first):
    # Balance the whole archive and use the same draw for every candidate.
    rng = random.Random(first)
    result = []
    while len(result) < count:
        result.extend(rng.sample(pool, len(pool)))
    return result[:count]


def tournament(workers, candidates, pool, count, first):
    rivals = opponents(pool, count, first)
    tasks = ((first + i, player, rival) for player in candidates for i, rival in enumerate(rivals))
    results = list(workers.map(play_pair, tasks, chunksize=2))
    return np.asarray(results).reshape(len(candidates), count, 2)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def contest(workers, path, players, archive, pairs, first):
    # Each complete generation is replayable without pickled optimizer state.
    config = {
        "first_deal": first, "pairs": pairs,
        "candidates": [p.as_record() for p in players],
        "opponents": [p.policy_hash for p in opponents(archive, pairs, first)],
    }
    if path.exists():
        saved = json.loads(path.read_text())
        returns = np.asarray(saved.pop("returns"))
        if (saved != config or returns.shape != (len(players), pairs, 2)
                or not np.isin(returns, (-1, 0, 1)).all()):
            raise ValueError(f"tuning record mismatch in {path.name}")
    else:
        returns = tournament(workers, players, archive, pairs, first)
        save(path, {**config, "returns": returns.tolist()})
    return (returns.mean(axis=(1, 2)) + 1) / 2


def search(workers, directory, generations=20, population=12, pairs=64, selection=256):
    if min(generations, pairs, selection) < 1 or population < 4 or (
        FIRST_DEAL + generations * pairs > SELECTION_DEAL
    ):
        raise ValueError("invalid tuning schedule")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261217)
    cma = CMA(len(MODULES), population)
    archive = [TunedGreedy()]
    for g in range(generations):
        x = cma.ask(rng)
        players = [policy(vector) for vector in x]
        path = directory / f"generation-{g + 1:03}.json"
        scores = contest(workers, path, players, archive, pairs, FIRST_DEAL + g * pairs)
        best = cma.tell(x, scores)
        archive.append(players[best])
        print(json.dumps({"generation": g + 1, "sigma": cma.sigma,
                          "best": archive[-1].policy_hash, "score": scores[best]}), flush=True)

    # Select only on fresh deals. Keep the unit weights in the comparison.
    finalists = list(dict.fromkeys([*archive, policy(cma.mean)]))
    scores = contest(workers, directory / "selection.json", finalists, archive,
                     selection, SELECTION_DEAL)
    winner = finalists[1 + int(np.argmax(scores[1:]))]
    save(directory / "champion.json", winner.as_record())
    print(json.dumps({"policy": winner.as_record(), "selection": float(scores[finalists.index(winner)]),
                      "original": float(scores[0]), "finalists": len(finalists)}), flush=True)
    return winner


def score_champion(winner, actor, runner, board, jobs):
    """Append all final paired Development matches once, outside optimization."""
    run = "tune-" + winner.policy_hash
    rows = [] if not board.exists() else [json.loads(line) for line in board.read_text().splitlines()]
    for candidate, opponent in [*((winner, name) for name in BOTS), (actor, winner)]:
        if any(r.get("run") == run and r["candidate"] == str(candidate)
               and r["opponent"] == str(opponent) for r in rows):
            continue
        row = evaluate(runner, candidate, opponent, jobs)
        emit(board, dict(row, stage="S1", run=run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("/s1/tuning"))
    parser.add_argument("--actor", type=Path, required=True, help="S1 milestone TorchScript")
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    if not args.actor.is_file() or args.jobs < 1:
        parser.error("an existing S1 actor and positive job count are required")
    os.environ.update(DUEL_BOT_SERIAL="1", CUDA_VISIBLE_DEVICES="")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as workers:
        champion = search(workers, args.directory)
    score_champion(champion, args.actor, Path(os.environ["DUEL_AI_RUNNER"]),
                   Path(os.environ["DUEL_LADDER_OUTPUT"]) / "scoreboard.jsonl", args.jobs)


if __name__ == "__main__":
    main()
