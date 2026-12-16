"""Paired evaluation on the fixed ladder Development domain only."""

import json
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


FIRST_ROOT = 202612160000
ROOTS = 764
DOMAIN = "ladder-development"
BOTS = {"Random": "uniform", "Greedy": "greedy:v1", "OneStep": "one_step:v1"}
BOT_HASHES = {
    "Random": "554e49464f524d01",
    "Greedy": "a35b785804e78525",
    "OneStep": "770259415840d80e",
}
BASELINES = {("Greedy", "Random"): 0.9902, ("OneStep", "Greedy"): 0.5703}
TERMINALS = ("civilian", "military", "science", "political", "draw")


def paired_interval(pairs):
    # Sample whole deals, never individual seats. The score counts a draw as 1/2.
    scores = np.asarray(pairs, dtype=np.float64).mean(axis=1)
    samples = np.random.default_rng(20261216).choice(scores, size=(10000, len(scores)))
    return np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()


def summarize(games, root_count):
    if not 0 < root_count <= ROOTS or len(games) != 2 * root_count:
        raise ValueError("incomplete evaluation")
    for index, game in enumerate(games):
        seat = index % 2
        if (
            game["root_seed"] != FIRST_ROOT + index // 2
            or game["candidate_seat"] != seat
            or game["terminal_reason"] not in TERMINALS
        ):
            raise ValueError("unexpected root, seat or terminal")
        reward = game["returns"][seat]
        if (
            reward not in (-1, 0, 1)
            or reward != -game["returns"][1 - seat]
            or (reward == 0) != (game["terminal_reason"] == "draw")
            or (reward + 1) / 2 != game["candidate_score"]
        ):
            raise ValueError("inconsistent terminal score")

    scores = np.array([g["candidate_score"] for g in games]).reshape(-1, 2)
    reasons = Counter(g["terminal_reason"] for g in games)
    lower, upper = paired_interval(scores)
    stats = {
        "domain": DOMAIN,
        "first_root": FIRST_ROOT,
        "roots": root_count,
        "games": len(games),
        "wdl": [int((scores == x).sum()) for x in (1, 0.5, 0)],
        "score": scores.mean().item(),
        "ci95": [lower, upper],
        "seat_scores": scores.mean(axis=0).tolist(),
        "comparison": "stronger" if lower > 0.5 else "weaker" if upper < 0.5 else "inconclusive",
        "terminals": {name: reasons[name] for name in TERMINALS},
        "terminal_rates": {name: reasons[name] / len(games) for name in TERMINALS},
        "mean_difference": sum(g["candidate_score_difference"] for g in games) / len(games),
        "mean_game_ms": sum(g["game_ns"] for g in games) / len(games) / 1e6,
    }
    for side, field in (("candidate", "decision_ns"), ("opponent", "opponent_decision_ns")):
        ms = np.array([dt for g in games for dt in g[field]]) / 1e6
        stats[side + "_decision_ms"] = {
            "count": len(ms),
            "mean": ms.mean().item(),
            "p95": np.quantile(ms, 0.95).item(),
        }
    return stats


def _policy_args(side, name):
    if name in BOTS:
        return [f"--{side}", BOTS[name]]
    # Reserve stable sampling streams for current and previous TorchScript policies.
    policy_id = 2026121601 if side == "candidate" else 2026121602
    return [f"--{side}-logits", str(Path(name).resolve()), f"--{side}-id", str(policy_id)]


def evaluate(runner, candidate, opponent, jobs, *, roots=ROOTS):
    if jobs < 1 or not 0 < roots <= ROOTS or candidate == opponent:
        raise ValueError("invalid ladder matchup")
    command = [
        str(runner),
        "--evaluation-set",
        DOMAIN,
        *_policy_args("candidate", candidate),
        *_policy_args("opponent", opponent),
    ]

    def batch(offset):
        count = min(batch_size, roots - offset)
        result = subprocess.run(
            [*command, "--root-start", str(FIRST_ROOT + offset), "--root-count", str(count)],
            check=True,
            stdout=subprocess.PIPE,
            env={**os.environ, "DUEL_BOT_SERIAL": "1"} if jobs > 1 else None,
        )
        report = json.loads(result.stdout)
        if (
            report["evaluation_set"] != DOMAIN
            or report["root_count"] != count
            or report["root_start"] != FIRST_ROOT + offset
        ):
            raise ValueError("runner returned the wrong Development batch")
        for side, policy in (("candidate", candidate), ("opponent", opponent)):
            if policy in BOTS and report[f"{side}_policy_hash"] != BOT_HASHES[policy]:
                raise ValueError(f"unexpected {policy} policy hash")
        return report["games"]

    start = time.perf_counter()
    batch_size = max(1, (roots + jobs * 2 - 1) // (jobs * 2))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        batches = pool.map(batch, range(0, roots, batch_size))
        games = [game for group in batches for game in group]
    result = summarize(games, roots)
    result.update(
        candidate=str(candidate),
        opponent=str(opponent),
        jobs=jobs,
        wall_seconds=time.perf_counter() - start,
        candidate_bot_hash=BOT_HASHES.get(candidate),
        opponent_bot_hash=BOT_HASHES.get(opponent),
    )
    reference = BASELINES.get((candidate, opponent))
    if reference is not None:
        low, high = result["ci95"]
        result.update(reference=reference, covers_reference=low <= reference <= high)
    return result
