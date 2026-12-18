"""Experiment C strata, random streams, and an independent protocol.h replay."""

import math
from dataclasses import dataclass

from .rules import POLITICS, SCIENCE

FIRST = 2026321700000
ROLLOUT = 2026321800000
BLOCK = 1024
QUOTA = 32
REPEATS = 8
MASK = (1 << 64) - 1
TOPICS = (POLITICS, SCIENCE)
OPPONENTS = ("OneStep", "602")


@dataclass(frozen=True)
class Stratum:
    group: int

    def __post_init__(self):
        if not 0 <= self.group < 16:
            raise ValueError("invalid stratum")

    @property
    def seat(self):
        return self.group % 2

    @property
    def age(self):
        return 1 + (self.group // 2) % 2

    @property
    def opponent(self):
        return OPPONENTS[self.group // 4 % 2]

    @property
    def topic(self):
        return TOPICS[self.group // 8]

    def root(self, index):
        if not 0 <= index < BLOCK:
            raise ValueError("screening block exhausted")
        return FIRST + BLOCK * self.group + index

    def fields(self):
        return dict(group=self.group, topic=self.topic, opponent=self.opponent,
                    age=self.age, seat=self.seat)


def continuation(root, repeat):
    if not FIRST <= root < FIRST + 16 * BLOCK or not 0 <= repeat < REPEATS:
        raise ValueError("invalid continuation")
    return ROLLOUT + REPEATS * (root - FIRST) + repeat


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def sample(word, probabilities):
    u = (word >> 11) / (1 << 53)
    total = 0.0
    for p in probabilities:
        if p < 0 or not math.isfinite(p):
            raise ValueError("invalid probability")
        total += p
    if not total > 0:
        raise ValueError("empty distribution")
    cumulative = 0.0
    for i, p in enumerate(probabilities):
        cumulative += p / total
        if cumulative > u:
            return i
    return len(probabilities) - 1


def normalize(logits):
    maximum = max(logits)
    weights = [math.exp(float(v) - maximum) for v in logits]
    total = 0.0
    for w in weights:
        total += w
    return [w / total for w in weights]


class Replay:
    @staticmethod
    def policy(root, seat, stream, index, logits):
        word = mix(root ^ 0x504F4C4943590001)
        for key in (seat, stream, index):
            word = mix(word ^ key)
        probabilities = normalize(logits)
        return word, sample(word, probabilities), probabilities

    @staticmethod
    def chance(root, scope, invocation, ids, probabilities):
        word = mix(root ^ 0x4348414E43450001)
        for key in (scope, invocation, len(ids), *ids):
            word = mix(word ^ key)
        return word, sample(word, probabilities)


def coupled(protocol, seed, seat, legal, logits, candidates):
    """Stream 3 is independent; an original candidate is always retained."""
    if (not candidates or len(candidates) >= len(legal) or
            sorted(set(legal)) != legal or sorted(set(candidates)) != candidates):
        raise ValueError("invalid candidate partition")
    indices = [legal.index(a) for a in candidates]
    key, column, probs = protocol.policy(seed, seat, 2, 0, logits)
    raw = legal[column]
    mass = sum(probs[i] for i in indices)
    second, assigned = None, raw
    if raw not in candidates:
        second, j, _ = protocol.policy(seed, seat, 3, 0, [logits[i] for i in indices])
        assigned = candidates[j]
    return dict(raw=raw, assigned=assigned, mass=mass, draw=key, redraw=second)
