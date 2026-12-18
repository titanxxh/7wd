"""Independently replay completed updates and count how each opponent won or lost."""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import DEFAULT_RUN, S2_RUN
from .opponents import TunedGreedy, rule_groups, tuned_opponent
from .replay import replay
from .train import Schedule


def audit(directory, first, last, schedule, jobs=1):
    with (directory / "updates.jsonl").open() as log:
        rows = [json.loads(line) for line in log]
    base = schedule.s1
    offset = base.update if base else 0
    if not offset < first <= last <= offset + len(rows):
        raise ValueError("audit needs a completed update range")
    if jobs < 1:
        raise ValueError("audit needs at least one worker")
    jobs = min(jobs, last - first + 1)
    if jobs == 1:
        return _audit_range(directory, first, last, schedule, rows, offset)

    # Schedule whole updates independently so a slower core does not hold
    # up a static partition. Include the preceding row at every boundary.
    counts = Counter()
    results = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as pool:
        parts = []
        for update in range(first, last + 1):
            index = update - offset - 1
            start = max(0, index - 1)
            parts.append(pool.submit(_audit_range, directory, update, update, schedule,
                                     rows[start:index + 1], offset + start, True))
        for part in parts:
            report = part.result()
            counts.update(report["counts"])
            for opponent, outcomes in report["by_result"].items():
                for result, terminals in outcomes.items():
                    results[opponent][result].update(terminals)
    return {"first": first, "last": last, "counts": counts, "by_result": results}


def _audit_range(directory, first, last, schedule, rows, offset, native=False):
    base = schedule.s1
    counts = Counter()
    results = defaultdict(lambda: defaultdict(Counter))
    for update in range(first, last + 1):
        index = update - offset - 1
        row = rows[index]
        prior = rows[index - 1] if index else {
            "train_games": base.train_games if base else 0,
            "train_decisions": base.train_decisions if base else 0,
        }
        done = prior["train_games"]
        size, one = schedule.next_batch(done)
        if (row["update"] != update or row["first_seed"] != schedule.first_game + done
                or row["games"] != size or row["train_games"] != done + size):
            raise ValueError(f"incorrect seed or update range at {update}")
        if row.get("tuned_bot_hash") != (schedule.tuned.policy_hash if schedule.tuned else None):
            raise ValueError(f"incorrect tuned policy at {update}")
        roster = []
        for name, n in rule_groups(size, one, schedule.tuned):
            roster.extend(["tuned_greedy" if isinstance(name, TunedGreedy) else name] * n)
        roster.extend(["self"] * (size // 2) + ["history"] * (size // 4))
        groups = defaultdict(Counter)
        snapshots = set()
        with (directory / "episodes" / f"{update:05}.jsonl").open() as games:
            for i, (opponent, line) in enumerate(zip(roster, games, strict=True)):
                game = replay(json.loads(line), native=native)
                if game["seed"] != row["first_seed"] + i or game["opponent"] != opponent:
                    raise ValueError(f"incorrect seed or opponent at {update}/{i}")
                if opponent == "history":
                    version = game["snapshot"]
                    if not 0 <= version < update or version % schedule.snapshot_every:
                        raise ValueError(f"invalid historical version at {update}/{i}")
                    snapshots.add(version)
                group = groups[opponent]
                group["games"] += 1
                group[game["terminal"]] += 1
                for seat, n in enumerate(game["decisions"]):
                    if game["learner"] in (None, seat):
                        group[seat] += n
                if game["learner"] is not None:
                    reward = int(game["rewards"][game["learner"]])
                    group["return"] += reward
                    result = ("loss", "draw", "win")[reward + 1]
                    results[opponent][result][game["terminal"]] += 1
                counts["games"] += 1
                counts["actions"] += sum(game["decisions"])
                counts["chance"] += game["chance"]
        if sorted(snapshots) != row["history"] or set(groups) != set(row["pool"]):
            raise ValueError(f"incorrect opponent pool at {update}")
        decisions = 0
        for name, group in groups.items():
            stats = row["pool"][name]
            score = None if name == "self" else (1 + group["return"] / group["games"]) / 2
            if (stats["games"] != group["games"] or stats["decisions"] != [group[0], group[1]]
                    or stats["score"] != score or sum(stats["terminals"].values()) != group["games"]
                    or any(group[k] != n for k, n in stats["terminals"].items())):
                raise ValueError(f"incorrect {name} result at {update}")
            decisions += group[0] + group[1]
        if (row["ppo"]["decisions"] != decisions
                or row["train_decisions"] != prior["train_decisions"] + decisions):
            raise ValueError(f"incorrect learning decision count at {update}")
        counts["learner"] += decisions
    return {"first": first, "last": last, "counts": counts, "by_result": dict(results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--stage", choices=("S1", "S2"), default="S1")
    parser.add_argument("--board", type=Path, default=Path(
        os.environ.get("DUEL_LADDER_OUTPUT", "/out")) / "scoreboard.jsonl")
    parser.add_argument("--tuned", type=tuned_opponent, metavar="s1|PATH")
    args = parser.parse_args()
    if args.stage == "S2":
        if args.tuned:
            parser.error("S2 already includes the S1 tuned opponent")
        config = Schedule.for_s2(args.board)
        directory = args.directory or S2_RUN
    else:
        config = Schedule(tuned=args.tuned)
        directory = args.directory or DEFAULT_RUN
    print(json.dumps(audit(directory, args.first, args.last, config, args.jobs), sort_keys=True))
