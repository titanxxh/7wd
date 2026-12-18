"""Shared identities for the fixed rule bots and separately tuned Greedy."""

import json
from dataclasses import dataclass
from pathlib import Path


BOTS = {"Random": "uniform", "Greedy": "greedy:v1", "OneStep": "one_step:v1"}
BOT_HASHES = {
    "Random": "554e49464f524d01",
    "Greedy": "a35b785804e78525",
    "OneStep": "770259415840d80e",
}
# Stronger opt-in references. They are never part of BOTS, the archived
# baselines or any stage gate; select them by name where a caller asks.
REFERENCE_BOTS = {"Strategist": "strategist:v1"}
REFERENCE_HASHES = {"Strategist": "e9431cdb2b4dbcca"}
MODULES = (
    "immediate_threat", "economy", "military", "science", "politics", "pantheon",
    "conspiracy", "wonders", "tempo", "card_access", "victory_points",
)


@dataclass(frozen=True)
class TunedGreedy:
    # Thousandths in the order of DuelHeuristic::Multipliers.
    units: tuple[int, ...] = (1000,) * len(MODULES)

    def __post_init__(self):
        if (not isinstance(self.units, tuple) or len(self.units) != len(MODULES)
                or any(type(n) is not int or not 1 <= n <= 8000 for n in self.units)):
            raise ValueError("expected 11 positive integer multipliers in [1, 8000]")

    def __str__(self):
        return "TunedGreedy"

    @property
    def token(self):
        return "greedy-tuned:v1:" + ",".join(map(str, self.units))

    @property
    def policy_hash(self):
        # Match protocol::StableBytesHash in the runner, including the base ID.
        value = 0xCBF29CE484222325
        for byte in (BOT_HASHES["Greedy"] + "\n" + self.token).encode("ascii"):
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return f"{value:016x}"

    def as_record(self):
        return {
            "policy_hash": self.policy_hash,
            "base_hash": BOT_HASHES["Greedy"],
            "token": self.token,
            "thousandths": dict(zip(MODULES, self.units, strict=True)),
        }

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        policy = cls(tuple(data["thousandths"][name] for name in MODULES))
        if policy.as_record() != data:
            raise ValueError("inconsistent tuned policy file")
        return policy


def tuned_opponent(source):
    # The S1 selection winner (generation 18), in MODULES order. Keep the
    # opponent reproducible without the machine-local CMA-ES records.
    if source == "s1":
        return TunedGreedy((67, 8000, 6873, 4, 370, 408, 2022, 2060, 233, 1, 8000))
    return TunedGreedy.load(source)


def rule_groups(games, one_step, tuned=None):
    if games % 8 or one_step % 2 or not 0 < one_step < games // 4:
        raise ValueError("provide balanced seats for each opponent")
    greedy = games // 4 - one_step
    if tuned is None:
        return (("one_step", one_step), ("greedy", greedy))
    # Keep balanced pairs and the same combined budget for rule opponents.
    if not isinstance(tuned, TunedGreedy) or greedy < 4:
        raise ValueError("both Greedy policies need a seat pair")
    n = 2 * (greedy // 4)
    return (("one_step", one_step), ("greedy", greedy - n), (tuned, n))
