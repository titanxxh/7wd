from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


CONTRACT_ID = "rapid-v34-information-set-terminal-reanalysis-v1"
REPORT_CONTRACT_ID = (
    "rapid-v34-information-set-terminal-reanalysis-report-v1"
)
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
GENERATIONS = (1, 2, 3, 4)
BELIEF_QUANTILES = (0.125, 0.375, 0.625, 0.875)
TERMINAL_Q_LATTICE = tuple(
    numerator / len(BELIEF_QUANTILES)
    for numerator in range(-len(BELIEF_QUANTILES), len(BELIEF_QUANTILES) + 1)
)
TARGET_KL = 0.002
SCALE_UPPER = 64.0
BISECTION_STEPS = 64
BOOTSTRAP_REPETITIONS = 10_000
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 1_200
INFERENCE_BATCH_SIZE = 256
SOURCE_CHANCE_SPLIT_ID = 0x4348414E43450001
TERMINAL_CHANCE_DOMAIN = "rapid-v34-terminal-chance-v1"
MASK64 = (1 << 64) - 1

EXPECTED_PARTITION_ROOTS = {"update": 320, "control": 96, "audit": 96}
EXPECTED_DISCORDANT_ROOTS = {"update": 165, "control": 39, "audit": 49}
_DEFAULT_EXPECTED_DISCORDANT = object()


class TerminalReanalysisError(RuntimeError):
    pass


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_array(value: object) -> str:
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array)).hexdigest()


def splitmix64(value: int) -> int:
    mixed = (int(value) + 0x9E3779B97F4A7C15) & MASK64
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & MASK64
    return (mixed ^ (mixed >> 31)) & MASK64


def stable_bytes_hash(value: str) -> int:
    result = 0xCBF29CE484222325
    for byte in value.encode("utf-8"):
        result ^= byte
        result = (result * 0x100000001B3) & MASK64
    return result


def unit_interval(word: int) -> float:
    return float((int(word) & MASK64) >> 11) / 9_007_199_254_740_992.0


def sample_index(probabilities: Sequence[float], unit: float) -> int:
    values = np.asarray(probabilities, dtype=np.float64)
    if (
        values.ndim != 1
        or not len(values)
        or not math.isfinite(unit)
        or unit < 0.0
        or unit >= 1.0
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or float(values.sum()) <= 0.0
    ):
        raise TerminalReanalysisError("terminal categorical input is invalid")
    normalized = values / values.sum()
    for index, cumulative in enumerate(np.cumsum(normalized)):
        if float(cumulative) > unit:
            return index
    return len(values) - 1


def source_chance_word(
    root_seed: int,
    semantic_scope_id: int,
    invocation_index: int,
    sorted_candidate_ids: Sequence[int],
) -> int:
    candidates = tuple(int(value) for value in sorted_candidate_ids)
    if candidates != tuple(sorted(candidates)):
        raise TerminalReanalysisError("source chance candidates are not sorted")
    word = splitmix64(int(root_seed) ^ SOURCE_CHANCE_SPLIT_ID)
    word = splitmix64(word ^ int(semantic_scope_id))
    word = splitmix64(word ^ int(invocation_index))
    word = splitmix64(word ^ len(candidates))
    for candidate in candidates:
        if candidate < 0 or candidate > 0xFFFF:
            raise TerminalReanalysisError("source chance candidate is invalid")
        word = splitmix64(word ^ candidate)
    return word


def terminal_chance_word(
    *,
    generation: int,
    pair_index: int,
    quantile_index: int,
    chance_ordinal: int,
    semantic_scope_id: int,
    invocation_index: int,
    sorted_candidate_ids: Sequence[int],
) -> int:
    candidates = tuple(int(value) for value in sorted_candidate_ids)
    if (
        generation not in GENERATIONS
        or pair_index < 0
        or quantile_index < 0
        or quantile_index >= len(BELIEF_QUANTILES)
        or chance_ordinal < 0
        or semantic_scope_id < 0
        or invocation_index < 0
        or candidates != tuple(sorted(candidates))
        or any(value < 0 or value > 0xFFFF for value in candidates)
    ):
        raise TerminalReanalysisError("terminal chance identity is invalid")
    word = splitmix64(stable_bytes_hash(TERMINAL_CHANCE_DOMAIN) ^ RUN_SEED)
    for value in (
        generation,
        pair_index,
        quantile_index,
        chance_ordinal,
        semantic_scope_id,
        invocation_index,
        len(candidates),
        *candidates,
    ):
        word = splitmix64(word ^ int(value))
    return word


def root_row_digest(
    generation: int, pair_index: int, seat_swap: int, decision_index: int
) -> bytes:
    if (
        generation not in GENERATIONS
        or pair_index < 0
        or seat_swap not in (0, 1)
        or decision_index < 0
    ):
        raise TerminalReanalysisError("terminal root-row identity is invalid")
    key = (
        f"rapid-v34-root-row-v1:{generation}:{pair_index}:"
        f"{seat_swap}:{decision_index}"
    )
    return hashlib.sha256(key.encode("ascii")).digest()


def select_root_decision(
    generation: int,
    pair_index: int,
    seat_swap: int,
    branching_decisions: Sequence[int],
) -> int:
    decisions = tuple(int(value) for value in branching_decisions)
    if (
        not decisions
        or any(value < 0 for value in decisions)
        or len(set(decisions)) != len(decisions)
    ):
        raise TerminalReanalysisError("terminal branching decisions are invalid")
    return min(
        decisions,
        key=lambda decision: (
            root_row_digest(generation, pair_index, seat_swap, decision),
            decision,
        ),
    )


def behavior_probability(visits: Sequence[int], branching_index: int) -> np.ndarray:
    counts = np.asarray(visits, dtype=np.float64)
    if (
        counts.ndim != 1
        or len(counts) < 2
        or branching_index < 0
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0.0)
        or int(counts.sum()) != 256
    ):
        raise TerminalReanalysisError("terminal behavior visits are invalid")
    powered = counts if branching_index < 24 else np.power(counts, 4.0)
    probability = powered / powered.sum()
    if (
        not np.all(np.isfinite(probability))
        or np.any(probability < 0.0)
        or not math.isclose(float(probability.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise TerminalReanalysisError("terminal behavior probability differs")
    return probability.astype("<f8", copy=False)


@dataclass(frozen=True)
class ReanalyzedRoot:
    partition: str
    generation: int
    pair_index: int
    seat_swap: int
    decision_index: int
    branching_index: int
    actor: int
    age: int
    chosen_action: int
    actions: tuple[int, ...]
    visits: tuple[int, ...]
    terminal_returns: tuple[tuple[int, int, int, int], ...]
    terminal_reasons: tuple[tuple[str, str, str, str], ...]
    action_families: tuple[int, ...]
    advantage: float
    source_terminal_reason: str
    v33_score: tuple[float, ...]
    unique_worlds: int
    repeated_quantiles: int


@dataclass(frozen=True)
class ReanalysisPartition:
    name: str
    outcomes_bound: bool
    roots: tuple[ReanalyzedRoot, ...]
    offsets: np.ndarray
    actions: np.ndarray
    behavior: np.ndarray
    q_value: np.ndarray
    v33_score: np.ndarray
    action_family: np.ndarray
    chosen_entry: np.ndarray
    advantage: np.ndarray
    actor: np.ndarray
    age: np.ndarray
    early: np.ndarray
    generation: np.ndarray
    pair_key: np.ndarray
    seat_swap: np.ndarray
    expected_roots: int
    expected_discordant_roots: int | None
    identity_sha256: str


def build_partition(
    name: str,
    roots: Sequence[ReanalyzedRoot],
    *,
    outcomes_bound: bool = True,
    expected_roots: int | None = None,
    expected_discordant_roots: int | None | object = _DEFAULT_EXPECTED_DISCORDANT,
) -> ReanalysisPartition:
    values = tuple(roots)
    expected = (
        EXPECTED_PARTITION_ROOTS.get(name)
        if expected_roots is None
        else int(expected_roots)
    )
    if expected is None or len(values) != expected:
        raise TerminalReanalysisError(
            f"terminal {name} root count differs: {len(values)}/{expected}"
        )
    ordered = tuple(sorted(values, key=lambda item: (item.generation, item.pair_index)))
    if ordered != values:
        raise TerminalReanalysisError("terminal roots are not canonical")
    offsets = [0]
    action_chunks: list[np.ndarray] = []
    behavior_chunks: list[np.ndarray] = []
    q_chunks: list[np.ndarray] = []
    baseline_chunks: list[np.ndarray] = []
    family_chunks: list[np.ndarray] = []
    chosen_entries: list[int] = []
    advantages: list[float] = []
    actors: list[int] = []
    ages: list[int] = []
    early: list[bool] = []
    generations: list[int] = []
    pair_keys: list[int] = []
    seats: list[int] = []
    identities: list[dict[str, object]] = []
    for root in values:
        actions = np.asarray(root.actions, dtype="<i4")
        returns = np.asarray(root.terminal_returns, dtype=np.int8)
        reasons = root.terminal_reasons
        behavior = behavior_probability(root.visits, root.branching_index)
        baseline = np.asarray(root.v33_score, dtype="<f8")
        families = np.asarray(root.action_families, dtype="<i4")
        if (
            root.partition != name
            or root.generation not in GENERATIONS
            or root.seat_swap != (root.generation + root.pair_index) % 2
            or root.actor not in (0, 1)
            or root.age not in (0, 1, 2, 3)
            or root.decision_index < 0
            or root.branching_index < 0
            or len(actions) < 2
            or not np.all(np.diff(actions.astype(np.int64)) > 0)
            or returns.shape != (len(actions), len(BELIEF_QUANTILES))
            or not np.all(np.isin(returns, (-1, 0, 1)))
            or len(reasons) != len(actions)
            or any(len(item) != len(BELIEF_QUANTILES) for item in reasons)
            or any(not reason for item in reasons for reason in item)
            or baseline.shape != (len(actions),)
            or not np.all(np.isfinite(baseline))
            or families.shape != (len(actions),)
            or np.any(families < 0)
            or root.chosen_action not in root.actions
            or root.advantage not in (-1.0, 0.0, 1.0)
            or root.unique_worlds < 1
            or root.unique_worlds > len(BELIEF_QUANTILES)
            or root.repeated_quantiles != len(BELIEF_QUANTILES) - root.unique_worlds
        ):
            raise TerminalReanalysisError("terminal root contract differs")
        chosen_local = int(np.where(actions == root.chosen_action)[0][0])
        if behavior[chosen_local] <= 0.0:
            raise TerminalReanalysisError("terminal chosen action has no support")
        q_value = returns.mean(axis=1, dtype=np.float64)
        if not np.all(np.isin(q_value, TERMINAL_Q_LATTICE)):
            raise TerminalReanalysisError("terminal Q lattice differs")
        action_chunks.append(actions)
        behavior_chunks.append(behavior)
        q_chunks.append(q_value.astype("<f8", copy=False))
        baseline_chunks.append(baseline)
        family_chunks.append(families)
        chosen_entries.append(offsets[-1] + chosen_local)
        offsets.append(offsets[-1] + len(actions))
        advantages.append(root.advantage)
        actors.append(root.actor)
        ages.append(root.age)
        early.append(root.branching_index < 24)
        generations.append(root.generation)
        pair_keys.append((root.generation - 1) * 128 + root.pair_index)
        seats.append(root.seat_swap)
        identities.append(
            {
                "generation": root.generation,
                "pair_index": root.pair_index,
                "seat_swap": root.seat_swap,
                "decision_index": root.decision_index,
                "branching_index": root.branching_index,
                "actor": root.actor,
                "age": root.age,
                "actions": list(root.actions),
                "visits": list(root.visits),
                "chosen_action": root.chosen_action,
                "terminal_returns": [list(item) for item in root.terminal_returns],
                "terminal_reasons": [list(item) for item in root.terminal_reasons],
                "unique_worlds": root.unique_worlds,
            }
        )
    if expected_discordant_roots is _DEFAULT_EXPECTED_DISCORDANT:
        expected_discordant = EXPECTED_DISCORDANT_ROOTS.get(name)
    elif expected_discordant_roots is None:
        expected_discordant = None
    else:
        expected_discordant = int(expected_discordant_roots)
        if expected_discordant < 0 or expected_discordant > expected:
            raise TerminalReanalysisError(
                "terminal expected discordant root count differs"
            )
    result = ReanalysisPartition(
        name=name,
        outcomes_bound=outcomes_bound,
        roots=values,
        offsets=np.asarray(offsets, dtype="<i8"),
        actions=np.concatenate(action_chunks).astype("<i4", copy=False),
        behavior=np.concatenate(behavior_chunks).astype("<f8", copy=False),
        q_value=np.concatenate(q_chunks).astype("<f8", copy=False),
        v33_score=np.concatenate(baseline_chunks).astype("<f8", copy=False),
        action_family=np.concatenate(family_chunks).astype("<i4", copy=False),
        chosen_entry=np.asarray(chosen_entries, dtype="<i8"),
        advantage=np.asarray(advantages, dtype="<f8"),
        actor=np.asarray(actors, dtype=np.int64),
        age=np.asarray(ages, dtype=np.int64),
        early=np.asarray(early, dtype=np.bool_),
        generation=np.asarray(generations, dtype=np.int64),
        pair_key=np.asarray(pair_keys, dtype="<i8"),
        seat_swap=np.asarray(seats, dtype=np.int8),
        expected_roots=expected,
        expected_discordant_roots=expected_discordant,
        identity_sha256=canonical_sha256({"partition": name, "roots": identities}),
    )
    validate_partition(result)
    return result


def validate_partition(data: ReanalysisPartition) -> None:
    rows = len(data.roots)
    entries = len(data.actions)
    expected = data.expected_roots
    arrays = (
        data.chosen_entry,
        data.advantage,
        data.actor,
        data.age,
        data.early,
        data.generation,
        data.pair_key,
        data.seat_swap,
    )
    if (
        expected is None
        or rows != expected
        or data.offsets.shape != (rows + 1,)
        or any(np.asarray(value).shape != (rows,) for value in arrays)
        or any(
            np.asarray(value).shape != (entries,)
            for value in (
                data.behavior,
                data.q_value,
                data.v33_score,
                data.action_family,
            )
        )
        or data.offsets[0] != 0
        or data.offsets[-1] != entries
        or np.any(np.diff(data.offsets) < 2)
        or np.any(data.chosen_entry < data.offsets[:-1])
        or np.any(data.chosen_entry >= data.offsets[1:])
        or not np.all(np.isfinite(data.behavior))
        or np.any(data.behavior < 0.0)
        or not np.all(np.isfinite(data.q_value))
        or not np.all(np.isfinite(data.v33_score))
        or not np.all(np.isin(data.advantage, (-1.0, 0.0, 1.0)))
        or not np.all(np.isin(data.actor, (0, 1)))
        or not np.all(np.isin(data.age, (0, 1, 2, 3)))
        or not np.all(np.isin(data.generation, GENERATIONS))
        or not np.all(np.isin(data.seat_swap, (0, 1)))
        or len(np.unique(data.pair_key)) != rows
    ):
        raise TerminalReanalysisError("terminal partition arrays differ")
    probability_sum = np.add.reduceat(data.behavior, data.offsets[:-1])
    if not np.allclose(probability_sum, 1.0, rtol=0.0, atol=1e-12):
        raise TerminalReanalysisError("terminal behavior rows do not sum to one")
    discordant = int(np.count_nonzero(data.advantage))
    if (
        data.outcomes_bound
        and data.expected_discordant_roots is not None
        and discordant != data.expected_discordant_roots
    ):
        raise TerminalReanalysisError(
            f"terminal discordant roots differ: {discordant}/"
            f"{data.expected_discordant_roots}"
        )


def _entry_rows(offsets: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))


def tilt_probabilities(
    data: ReanalysisPartition, score: object, scale: float
) -> dict[str, np.ndarray]:
    validate_partition(data)
    values = np.asarray(score, dtype=np.float64)
    if (
        values.shape != data.behavior.shape
        or not np.all(np.isfinite(values))
        or not math.isfinite(scale)
        or scale < 0.0
        or scale > SCALE_UPPER
    ):
        raise TerminalReanalysisError("terminal tilt input differs")
    candidate = np.zeros_like(data.behavior)
    row_kl = np.empty(len(data.roots), dtype=np.float64)
    behavior_argmax = np.empty(len(data.roots), dtype=np.int64)
    candidate_argmax = np.empty(len(data.roots), dtype=np.int64)
    supported_range = np.empty(len(data.roots), dtype=np.float64)
    missed_better = np.empty(len(data.roots), dtype=np.bool_)
    for row, (start, stop) in enumerate(zip(data.offsets[:-1], data.offsets[1:])):
        start = int(start)
        stop = int(stop)
        behavior = data.behavior[start:stop]
        support = behavior > 0.0
        supported_score = values[start:stop][support]
        centered = supported_score - float(np.dot(behavior[support], supported_score))
        raw = np.log(behavior[support]) + scale * centered
        raw -= float(raw.max())
        probability = np.exp(raw)
        probability /= probability.sum()
        candidate[start:stop][support] = probability
        row_kl[row] = float(
            np.dot(
                behavior[support],
                np.log(behavior[support]) - np.log(probability),
            )
        )
        local_actions = data.actions[start:stop]
        behavior_max = float(behavior.max())
        candidate_max = float(candidate[start:stop].max())
        behavior_argmax[row] = start + int(
            np.flatnonzero(behavior == behavior_max)[
                np.argmin(local_actions[behavior == behavior_max])
            ]
        )
        candidate_argmax[row] = start + int(
            np.flatnonzero(candidate[start:stop] == candidate_max)[
                np.argmin(local_actions[candidate[start:stop] == candidate_max])
            ]
        )
        supported_q = data.q_value[start:stop][support]
        supported_range[row] = float(supported_q.max() - supported_q.min())
        missed_better[row] = float(data.q_value[start:stop].max()) > float(
            supported_q.max()
        )
    chosen = data.chosen_entry
    delta_logp = np.log(candidate[chosen]) - np.log(data.behavior[chosen])
    gain = data.advantage * delta_logp
    if (
        not np.all(np.isfinite(candidate))
        or np.any(candidate < 0.0)
        or not np.all(np.isfinite(row_kl))
        or not np.all(np.isfinite(delta_logp))
        or not np.all(np.isfinite(gain))
    ):
        raise TerminalReanalysisError("terminal tilt output differs")
    return {
        "candidate_probability": candidate,
        "row_kl": row_kl,
        "argmax_changed": behavior_argmax != candidate_argmax,
        "delta_logp": delta_logp,
        "gain": gain,
        "supported_q_range": supported_range,
        "missed_better_action": missed_better,
    }


def fit_tilt_scale(data: ReanalysisPartition) -> tuple[float, dict[str, object]]:
    validate_partition(data)
    if not np.any(data.q_value != np.repeat(
        np.add.reduceat(data.behavior * data.q_value, data.offsets[:-1]),
        np.diff(data.offsets),
    )):
        raise TerminalReanalysisError("terminal update Q is entirely tied")
    upper_view = tilt_probabilities(data, data.q_value, SCALE_UPPER)
    upper_kl = float(np.mean(upper_view["row_kl"], dtype=np.float64))
    if upper_kl < TARGET_KL:
        raise TerminalReanalysisError("terminal scale upper bound is insufficient")
    lower = 0.0
    upper = SCALE_UPPER
    for _ in range(BISECTION_STEPS):
        midpoint = (lower + upper) * 0.5
        view = tilt_probabilities(data, data.q_value, midpoint)
        macro_kl = float(np.mean(view["row_kl"], dtype=np.float64))
        if macro_kl <= TARGET_KL:
            lower = midpoint
        else:
            upper = midpoint
    final = tilt_probabilities(data, data.q_value, lower)
    final_kl = float(np.mean(final["row_kl"], dtype=np.float64))
    if abs(final_kl - TARGET_KL) > 1.0e-8:
        raise TerminalReanalysisError("terminal target KL differs")
    return lower, {
        "scale": lower,
        "target_kl": TARGET_KL,
        "update_macro_kl": final_kl,
        "upper_kl": upper_kl,
        "bisection_steps": BISECTION_STEPS,
    }


def _gain_view(gain: np.ndarray, selected: np.ndarray) -> dict[str, object]:
    values = gain[selected]
    return {
        "roots": int(len(values)),
        "macro_gain": float(np.mean(values, dtype=np.float64)) if len(values) else None,
        "positive_fraction": float(np.mean(values > 0.0)) if len(values) else None,
    }


def evaluate_partition(
    data: ReanalysisPartition, *, scale: float, v33_scale: float
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    if not data.outcomes_bound:
        raise TerminalReanalysisError("terminal evaluation requires bound outcomes")
    candidate = tilt_probabilities(data, data.q_value, scale)
    baseline = tilt_probabilities(data, data.v33_score, v33_scale)
    rows = len(data.roots)
    all_rows = np.ones(rows, dtype=np.bool_)
    gain = candidate["gain"]
    baseline_gain = baseline["gain"]
    teacher_argmax_family = np.empty(rows, dtype=np.int64)
    teacher_argmax_matches_behavior = np.empty(rows, dtype=np.bool_)
    for row, (start, stop) in enumerate(zip(data.offsets[:-1], data.offsets[1:])):
        start = int(start)
        stop = int(stop)
        q = data.q_value[start:stop]
        actions = data.actions[start:stop]
        tied = np.flatnonzero(q == q.max())
        local = int(tied[np.argmin(actions[tied])])
        teacher_argmax_family[row] = int(data.action_family[start + local])
        behavior = data.behavior[start:stop]
        behavior_tied = np.flatnonzero(behavior == behavior.max())
        behavior_local = int(
            behavior_tied[np.argmin(actions[behavior_tied])]
        )
        teacher_argmax_matches_behavior[row] = local == behavior_local
    family_counts = {
        str(value): int(np.count_nonzero(teacher_argmax_family == value))
        for value in sorted(np.unique(teacher_argmax_family))
    }
    report = {
        "roots": rows,
        "entries": len(data.actions),
        "discordant_roots": int(np.count_nonzero(data.advantage)),
        "concordant_roots": int(np.count_nonzero(data.advantage == 0.0)),
        "macro_gain": float(np.mean(gain, dtype=np.float64)),
        "v33_macro_gain": float(np.mean(baseline_gain, dtype=np.float64)),
        "macro_kl": float(np.mean(candidate["row_kl"], dtype=np.float64)),
        "argmax_changed_fraction": float(np.mean(candidate["argmax_changed"])),
        "teacher_argmax_matches_behavior_fraction": float(
            np.mean(teacher_argmax_matches_behavior)
        ),
        "positive_discordant_fraction": float(
            np.mean(gain[data.advantage != 0.0] > 0.0)
        ),
        "maximum_concordant_absolute_gain": float(
            np.max(np.abs(gain[data.advantage == 0.0]), initial=0.0)
        ),
        "supported_q_range_positive_fraction": float(
            np.mean(candidate["supported_q_range"] > 0.0)
        ),
        "missed_better_action_fraction": float(
            np.mean(candidate["missed_better_action"])
        ),
        "teacher_argmax_families": family_counts,
        "teacher_argmax_family_max_fraction": max(family_counts.values()) / rows,
        "actors": {
            str(value): _gain_view(gain, data.actor == value) for value in (0, 1)
        },
        "generations": {
            str(value): _gain_view(gain, data.generation == value)
            for value in GENERATIONS
        },
        "source_seats": {
            str(value): _gain_view(gain, data.seat_swap == value) for value in (0, 1)
        },
        "ages": {
            str(value): _gain_view(gain, data.age == value) for value in range(4)
        },
        "timing": {
            "early": _gain_view(gain, data.early),
            "late": _gain_view(gain, ~data.early),
        },
        "q_spread": {
            "mean": float(np.mean(candidate["supported_q_range"], dtype=np.float64)),
            "zero_fraction": float(np.mean(candidate["supported_q_range"] == 0.0)),
        },
        "hashes": {
            "identity_sha256": data.identity_sha256,
            "q_sha256": sha256_array(data.q_value),
            "candidate_probability_sha256": sha256_array(
                candidate["candidate_probability"]
            ),
            "gain_sha256": sha256_array(gain),
            "v33_gain_sha256": sha256_array(baseline_gain),
            "teacher_argmax_family_sha256": sha256_array(teacher_argmax_family),
            "teacher_argmax_matches_behavior_sha256": sha256_array(
                teacher_argmax_matches_behavior
            ),
        },
    }
    arrays = {
        "gain": gain,
        "baseline_gain": baseline_gain,
        "row_kl": candidate["row_kl"],
        "argmax_changed": candidate["argmax_changed"],
        "advantage": data.advantage,
        "actor": data.actor,
        "generation": data.generation,
    }
    return report, arrays


def combine_evaluations(
    control: Mapping[str, np.ndarray], audit: Mapping[str, np.ndarray]
) -> dict[str, object]:
    control_gain = np.asarray(control["gain"], dtype=np.float64)
    audit_gain = np.asarray(audit["gain"], dtype=np.float64)
    control_baseline = np.asarray(control["baseline_gain"], dtype=np.float64)
    audit_baseline = np.asarray(audit["baseline_gain"], dtype=np.float64)
    if (
        control_gain.shape != (EXPECTED_PARTITION_ROOTS["control"],)
        or audit_gain.shape != (EXPECTED_PARTITION_ROOTS["audit"],)
    ):
        raise TerminalReanalysisError("terminal combined roots differ")
    combined_gain = 0.5 * (
        float(np.mean(control_gain, dtype=np.float64))
        + float(np.mean(audit_gain, dtype=np.float64))
    )
    baseline_gain = 0.5 * (
        float(np.mean(control_baseline, dtype=np.float64))
        + float(np.mean(audit_baseline, dtype=np.float64))
    )
    rng = np.random.Generator(np.random.PCG64(RUN_SEED))
    bootstrap = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        control_rows = rng.integers(0, len(control_gain), size=len(control_gain))
        audit_rows = rng.integers(0, len(audit_gain), size=len(audit_gain))
        bootstrap[index] = 0.5 * (
            float(np.mean(control_gain[control_rows], dtype=np.float64))
            + float(np.mean(audit_gain[audit_rows], dtype=np.float64))
        )
    interval = np.quantile(bootstrap, (0.025, 0.975), method="linear")
    advantages = np.concatenate(
        (np.asarray(control["advantage"]), np.asarray(audit["advantage"]))
    )
    gains = np.concatenate((control_gain, audit_gain))
    argmax_changed = np.concatenate(
        (np.asarray(control["argmax_changed"]), np.asarray(audit["argmax_changed"]))
    )
    discordant = advantages != 0.0
    return {
        "macro_gain": combined_gain,
        "v33_macro_gain": baseline_gain,
        "improvement_over_v33": combined_gain - baseline_gain,
        "bootstrap_95": interval.tolist(),
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": RUN_SEED,
        "bootstrap_sha256": sha256_array(bootstrap),
        "discordant_roots": int(np.count_nonzero(discordant)),
        "positive_discordant_fraction": float(np.mean(gains[discordant] > 0.0)),
        "maximum_concordant_absolute_gain": float(
            np.max(np.abs(gains[~discordant]), initial=0.0)
        ),
        "argmax_changed_fraction": float(np.mean(argmax_changed)),
    }


def development_gates(
    *,
    update: Mapping[str, object],
    control: Mapping[str, object],
    audit: Mapping[str, object],
    combined: Mapping[str, object],
    update_kl: float,
    reproducible: bool,
    integrity: bool,
    within_deadline: bool,
    first_progress_within_deadline: bool,
) -> dict[str, object]:
    generation_values = [
        float(partition["generations"][str(generation)]["macro_gain"])
        for partition in (control, audit)
        for generation in GENERATIONS
    ]
    actor_values = [
        float(partition["actors"][str(actor)]["macro_gain"])
        for partition in (control, audit)
        for actor in (0, 1)
    ]
    family_values = [
        float(partition["teacher_argmax_family_max_fraction"])
        for partition in (update, control, audit)
    ]
    gates = {
        "control_macro_gain": float(control["macro_gain"]) > 0.0,
        "audit_macro_gain": float(audit["macro_gain"]) > 0.0,
        "combined_macro_gain": float(combined["macro_gain"]) >= 0.001,
        "bootstrap_lower_positive": float(combined["bootstrap_95"][0]) > 0.0,
        "improvement_over_v33": float(combined["improvement_over_v33"])
        >= 0.00025,
        "actor_cells_positive": all(value > 0.0 for value in actor_values),
        "generation_cells_positive": sum(value > 0.0 for value in generation_values)
        >= 6,
        "generation_cells_protected": all(value >= -0.001 for value in generation_values),
        "discordant_roots_exact": int(combined["discordant_roots"]) == 88,
        "positive_discordant_fraction": float(
            combined["positive_discordant_fraction"]
        )
        >= 0.58,
        "concordant_zero": float(combined["maximum_concordant_absolute_gain"])
        <= 1.0e-12,
        "update_kl": abs(float(update_kl) - TARGET_KL) <= 1.0e-8,
        "control_kl": float(control["macro_kl"]) <= 0.004,
        "audit_kl": float(audit["macro_kl"]) <= 0.004,
        "argmax_changed": 0.005
        <= float(combined["argmax_changed_fraction"])
        <= 0.15,
        "control_q_support": float(
            control["supported_q_range_positive_fraction"]
        )
        >= 0.60,
        "audit_q_support": float(audit["supported_q_range_positive_fraction"])
        >= 0.60,
        "family_not_dominant": all(value <= 0.80 for value in family_values),
        "reproducible": bool(reproducible),
        "integrity": bool(integrity),
        "within_deadline": bool(within_deadline),
        "first_progress_within_deadline": bool(first_progress_within_deadline),
    }
    gates["passed"] = all(gates.values())
    return gates


def reproducible_view(report: Mapping[str, object]) -> dict[str, object]:
    result = copy.deepcopy(dict(report))
    for field in (
        "repetition",
        "elapsed_seconds",
        "first_progress_seconds",
        "peak_cuda_bytes",
        "peak_rss_kib",
        "progress_events",
    ):
        result.pop(field, None)
    return result
