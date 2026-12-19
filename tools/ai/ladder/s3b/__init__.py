"""S3b. Two independent training arms, one read-only starting checkpoint."""

import random
from pathlib import Path
from typing import NamedTuple

from ..opponents import TunedGreedy, rule_groups
from ..s3a import check

ROOT = Path("/out/s3b")
VERSION = "s3b-gumbel16-v1"
BASE = 704
END = 768
GAMES = 2560
CAP = 2048
LIMIT_NS = 4 * 3600 * 10**9
SPEED = 2026421800000
HOLDOUT = 2026421900000
PILOT = 2026422000000


class Block(NamedTuple):
    name: str
    seeds: range
    snapshot: int | None = None


def plan(first, snapshots, tuned, games=GAMES, one_step=10):
    """Mirror S2's seed offsets and its five independent snapshot draws."""
    check(first % 2 == 0 and snapshots, "unbalanced start or empty history")
    blocks = []
    offset = first
    for name, count in rule_groups(games, one_step, tuned):
        if isinstance(name, TunedGreedy):
            name = "tuned_greedy"
        blocks.append(Block(name, range(offset, offset + count)))
        offset += count
    blocks.append(Block("self", range(offset, offset + games // 2)))
    offset += games // 2
    rng = random.Random(f"snapshot/{first}")
    while offset < first + games:
        end = min(offset + 128, first + games)
        blocks.append(Block("history", range(offset, end), rng.choice(sorted(snapshots))))
        offset = end
    return blocks


def expected(blocks):
    for name, seeds, version in blocks:
        for seed in seeds:
            yield seed, None if name == "self" else seed % 2, name, version


def path(arm, update):
    check(arm in ("search", "ppo") and update > BASE, "invalid S3b checkpoint")
    return ROOT / arm / f"{update:05}"


def stop(arm, row, target=None):
    if row["elapsed_ns"] >= LIMIT_NS:
        return True
    if arm == "search":
        return row["update"] >= END
    check(arm == "ppo" and target and target > 0, "need completed search time")
    return (row["update"] >= BASE + CAP or
            row["update"] >= END and row["elapsed_ns"] > target)
