from __future__ import annotations

import copy
import hashlib
import math
import statistics
from collections import Counter
from typing import Mapping, Sequence, TypeVar

from tools.ai.neural_search.split import semantic_sha256


CONTRACT_ID = "rapid-v39-late-full-onestep-improvement-v1"
REPORT_CONTRACT_ID = "rapid-v39-late-full-onestep-improvement-report-v1"
RUNNER_INPUT_CONTRACT_ID = "rapid-v39-late-full-onestep-terminal-rollout-input-v1"
RUNNER_OUTPUT_CONTRACT_ID = "rapid-v39-late-full-onestep-terminal-rollout-output-v1"
RUNNER_MODE = "rapid-v39-late-full-onestep-terminal-rollout"
SCHEMA_VERSION = 1
PARTITIONS = ("update", "control", "audit")
GENERATIONS = (1, 2, 3, 4)
SOURCE_PARTITION_ROOTS = {"update": 320, "control": 96, "audit": 96}
SOURCE_CELL_ROOTS = {"update": 80, "control": 24, "audit": 24}
EXPECTED_ROOTS = 12
WORLD_SUPPORT = 16
BELIEF_QUANTILES = tuple(
    (index + 0.5) / WORLD_SUPPORT for index in range(WORLD_SUPPORT)
)
WORKER_THREADS = 20
RUN_SEED = 20260805
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 600
ROOT_SELECTOR_DOMAIN = "rapid-v39-late-full-onestep-v1"
ROOT_IDENTITY_SHA256 = (
    "9d9ae09f1a497801d112ddb54819f3cfad65e93cf1274a86a9bd543a7c993703"
)
EXPECTED_SELECTED_IDENTITIES = (
    ("update", 1, 90),
    ("update", 2, 20),
    ("update", 3, 92),
    ("update", 4, 24),
    ("control", 1, 86),
    ("control", 2, 94),
    ("control", 3, 81),
    ("control", 4, 9),
    ("audit", 1, 81),
    ("audit", 2, 64),
    ("audit", 3, 6),
    ("audit", 4, 117),
)
EXCLUDED_V38_IDENTITIES = frozenset(
    {
        ("update", 1, 54),
        ("update", 2, 53),
        ("update", 3, 85),
        ("update", 4, 0),
        ("control", 1, 99),
        ("control", 2, 36),
        ("control", 3, 20),
        ("control", 4, 31),
        ("audit", 1, 38),
        ("audit", 2, 12),
        ("audit", 3, 51),
        ("audit", 4, 55),
    }
)
OUTCOME_ISOLATION_CONTRACT = {
    "root_selection_outcome_free": True,
    "source_terminal_return_read": False,
    "source_terminal_return_hashed": False,
    "source_terminal_return_mapped": False,
    "source_visit_counts_mapped": False,
    "source_selected_action_used_as_target": False,
    "source_behavior_sent_to_teacher": False,
    "source_actual_world_privileged": False,
    "fresh_strength_payload_read": False,
}


class LateFullOneStepImprovementError(RuntimeError):
    pass


Descriptor = TypeVar("Descriptor")


def selector_digest(partition: str, generation: int, pair_index: int) -> bytes:
    if partition not in PARTITIONS or generation not in GENERATIONS or pair_index < 0:
        raise LateFullOneStepImprovementError("v39 root selector identity is invalid")
    return hashlib.sha256(
        f"{ROOT_SELECTOR_DOMAIN}:{partition}:{generation}:{pair_index}".encode("ascii")
    ).digest()


def root_identities(values: Sequence[Descriptor]) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (
            str(getattr(item, "partition")),
            int(getattr(item, "generation")),
            int(getattr(item, "pair_index")),
        )
        for item in values
    )


def root_identity_sha256(values: Sequence[Descriptor]) -> str:
    return semantic_sha256(
        [
            {
                "partition": partition,
                "generation": generation,
                "pair_index": pair_index,
            }
            for partition, generation, pair_index in root_identities(values)
        ]
    )


def select_pair_descriptors(
    values: Sequence[Descriptor], *, enforce_frozen: bool = True
) -> tuple[Descriptor, ...]:
    descriptors = tuple(values)
    if Counter(str(getattr(item, "partition")) for item in descriptors) != Counter(
        SOURCE_PARTITION_ROOTS
    ):
        raise LateFullOneStepImprovementError("v39 source partition counts differ")
    selected: list[Descriptor] = []
    for partition in PARTITIONS:
        for generation in GENERATIONS:
            candidates = tuple(
                item
                for item in descriptors
                if str(getattr(item, "partition")) == partition
                and int(getattr(item, "generation")) == generation
            )
            if len(candidates) != SOURCE_CELL_ROOTS[partition]:
                raise LateFullOneStepImprovementError("v39 source cell count differs")
            eligible = tuple(
                item
                for item in candidates
                if (
                    partition,
                    generation,
                    int(getattr(item, "pair_index")),
                )
                not in EXCLUDED_V38_IDENTITIES
            )
            if len(eligible) != len(candidates) - 1:
                raise LateFullOneStepImprovementError(
                    "v39 v38 exclusion identity differs"
                )
            selected.append(
                min(
                    eligible,
                    key=lambda item: (
                        selector_digest(
                            partition,
                            generation,
                            int(getattr(item, "pair_index")),
                        ),
                        int(getattr(item, "pair_index")),
                    ),
                )
            )
    result = tuple(selected)
    identities = root_identities(result)
    if len(result) != EXPECTED_ROOTS or len(set(identities)) != EXPECTED_ROOTS:
        raise LateFullOneStepImprovementError("v39 selected roots overlap")
    if enforce_frozen and (
        identities != EXPECTED_SELECTED_IDENTITIES
        or root_identity_sha256(result) != ROOT_IDENTITY_SHA256
    ):
        raise LateFullOneStepImprovementError("v39 frozen root identities differ")
    return result


def action_q_values(values: Sequence[Sequence[int]]) -> tuple[float, ...]:
    returns = tuple(tuple(int(item) for item in action) for action in values)
    if not returns or any(len(action) != WORLD_SUPPORT for action in returns):
        raise LateFullOneStepImprovementError("v39 terminal lattice differs")
    if any(item not in (-1, 0, 1) for action in returns for item in action):
        raise LateFullOneStepImprovementError("v39 terminal return differs")
    return tuple(math.fsum(action) / WORLD_SUPPORT for action in returns)


def top_action(actions: Sequence[int], q_values: Sequence[float]) -> int:
    if len(actions) != len(q_values):
        raise LateFullOneStepImprovementError("v39 action lattice differs")
    pairs = tuple(
        (int(action), float(q_value))
        for action, q_value in zip(actions, q_values, strict=True)
    )
    if not pairs or len({action for action, _ in pairs}) != len(pairs):
        raise LateFullOneStepImprovementError("v39 action lattice differs")
    if any(
        not math.isfinite(value) or value < -1.0 or value > 1.0 for _, value in pairs
    ):
        raise LateFullOneStepImprovementError("v39 Q value differs")
    maximum = max(value for _, value in pairs)
    return min(action for action, value in pairs if value == maximum)


def root_metrics(
    *,
    actions: Sequence[int],
    terminal_returns: Sequence[Sequence[int]],
    onestep_action: int,
) -> dict[str, object]:
    normalized_actions = tuple(int(action) for action in actions)
    q_values = action_q_values(terminal_returns)
    if (
        len(normalized_actions) != len(q_values)
        or tuple(sorted(normalized_actions)) != normalized_actions
        or int(onestep_action) not in normalized_actions
    ):
        raise LateFullOneStepImprovementError("v39 root action identity differs")
    best_action = top_action(normalized_actions, q_values)
    onestep_index = normalized_actions.index(int(onestep_action))
    best_index = normalized_actions.index(best_action)
    improvement = q_values[best_index] - q_values[onestep_index]
    if improvement < 0.0 or not math.isfinite(improvement):
        raise LateFullOneStepImprovementError("v39 policy improvement differs")
    return {
        "q_values": list(q_values),
        "q_range": max(q_values) - min(q_values),
        "best_action": best_action,
        "onestep_action": int(onestep_action),
        "improvement": improvement,
        "best_differs": best_action != int(onestep_action),
    }


def qualification_gates(
    *,
    roots: Sequence[Mapping[str, object]],
    reproducible: bool,
    integrity: bool,
    within_deadline: bool,
    first_progress_within_deadline: bool,
) -> dict[str, object]:
    roots = tuple(roots)
    if len(roots) != EXPECTED_ROOTS:
        raise LateFullOneStepImprovementError("v39 qualification root count differs")
    actors = tuple(int(root["actor"]) for root in roots)
    generations = tuple(int(root["generation"]) for root in roots)
    improvements = tuple(float(root["improvement"]) for root in roots)
    ranges = tuple(float(root["q_range"]) for root in roots)
    if Counter(actors) != Counter({0: 6, 1: 6}) or Counter(generations) != Counter(
        {1: 3, 2: 3, 3: 3, 4: 3}
    ):
        raise LateFullOneStepImprovementError("v39 root balance differs")
    if any(
        not math.isfinite(value) or value < 0.0 for value in (*improvements, *ranges)
    ):
        raise LateFullOneStepImprovementError("v39 qualification metric differs")
    positive = sum(value > 0.0 for value in improvements)
    strong = sum(value >= 2.0 / WORLD_SUPPORT for value in improvements)
    non_tied = sum(value >= 1.0 / WORLD_SUPPORT for value in ranges)
    mean_improvement = statistics.fmean(improvements)
    median_improvement = statistics.median(improvements)
    actor_mean = {
        str(actor): statistics.fmean(
            improvement
            for root_actor, improvement in zip(actors, improvements, strict=True)
            if root_actor == actor
        )
        for actor in (0, 1)
    }
    generation_positive = {
        str(generation): sum(
            improvement > 0.0
            for root_generation, improvement in zip(
                generations, improvements, strict=True
            )
            if root_generation == generation
        )
        for generation in GENERATIONS
    }
    best_differs = sum(bool(root["best_differs"]) for root in roots)
    gates = {
        "identity_integrity": bool(integrity),
        "reproducible": bool(reproducible),
        "first_progress_within_deadline": bool(first_progress_within_deadline),
        "within_deadline": bool(within_deadline),
        "non_tied_roots": non_tied >= 8,
        "positive_roots": positive >= 7,
        "strong_roots": strong >= 4,
        "mean_improvement": mean_improvement >= 1.0 / WORLD_SUPPORT,
        "median_improvement": median_improvement > 0.0,
        "actor_means": all(value > 0.0 for value in actor_mean.values()),
        "generation_coverage": all(
            value >= 1 for value in generation_positive.values()
        ),
        "best_action_changes": best_differs >= 4,
        "nonnegative_roots": all(value >= 0.0 for value in improvements),
    }
    return {
        "gates": gates,
        "go": all(gates.values()),
        "summary": {
            "non_tied_roots": non_tied,
            "positive_roots": positive,
            "strong_roots": strong,
            "mean_improvement": mean_improvement,
            "median_improvement": median_improvement,
            "actor_mean_improvement": actor_mean,
            "generation_positive_roots": generation_positive,
            "best_action_changes": best_differs,
        },
    }


def reproducible_view(value: Mapping[str, object]) -> dict[str, object]:
    result = copy.deepcopy(dict(value))
    result.pop("repetition", None)
    result.pop("first_progress_seconds", None)
    result.pop("runner_peak_rss_kib", None)
    result.pop("timing", None)
    result.pop("resource", None)
    for root in result.get("roots", []):
        if isinstance(root, dict):
            runner = root.get("runner")
            if isinstance(runner, dict):
                runner.pop("elapsed_seconds", None)
                runner.pop("peak_rss_kib", None)
    return result
