from __future__ import annotations

import copy
import hashlib
import math
import statistics
from collections import Counter
from typing import Mapping, Sequence, TypeVar

from tools.ai.neural_search.split import semantic_sha256


CONTRACT_ID = "rapid-v38-late-sampled-belief-mccfr-v1"
REPORT_CONTRACT_ID = "rapid-v38-late-sampled-belief-mccfr-report-v1"
RUNNER_INPUT_CONTRACT_ID = "rapid-v38-late-sampled-belief-mccfr-input-v1"
RUNNER_OUTPUT_CONTRACT_ID = "rapid-v38-late-sampled-belief-mccfr-output-v1"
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
SOLVER_SEEDS = (11, 23, 37)
CHECKPOINTS = (25_000, 50_000)
SEED_WORKERS = 3
ROOT_WORKERS = 4
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 600
ROOT_SELECTOR_DOMAIN = "rapid-v38-late-cfr-feasibility-v1"
ROOT_IDENTITY_SHA256 = (
    "b5cc69445f09087e4f6d6423ff47ef30aabb2ba4d1ee6e8b91bb5c94d28451ee"
)
EXPECTED_SELECTED_IDENTITIES = (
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
)
OUTCOME_ISOLATION_CONTRACT = {
    "root_selection_outcome_free": True,
    "teacher_source_outcome_free": True,
    "source_terminal_return_read": False,
    "source_terminal_return_hashed": False,
    "source_terminal_return_mapped": False,
    "source_actual_world_privileged": False,
    "source_behavior_sent_to_solver": False,
    "onestep_payload_read": False,
    "v33_v37_effect_payload_read": False,
    "fresh_strength_payload_read": False,
}


class LateSampledBeliefMCCFRError(RuntimeError):
    pass


Descriptor = TypeVar("Descriptor")


def selector_digest(partition: str, generation: int, pair_index: int) -> bytes:
    if partition not in PARTITIONS or generation not in GENERATIONS or pair_index < 0:
        raise LateSampledBeliefMCCFRError("v38 root selector identity is invalid")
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
        raise LateSampledBeliefMCCFRError("v38 source partition counts differ")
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
                raise LateSampledBeliefMCCFRError("v38 source cell count differs")
            selected.append(
                min(
                    candidates,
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
        raise LateSampledBeliefMCCFRError("v38 selected root identities overlap")
    if enforce_frozen and (
        identities != EXPECTED_SELECTED_IDENTITIES
        or root_identity_sha256(result) != ROOT_IDENTITY_SHA256
    ):
        raise LateSampledBeliefMCCFRError("v38 frozen root identities differ")
    return result


def total_variation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise LateSampledBeliefMCCFRError("v38 TV distributions differ")
    values = tuple(float(value) for value in (*left, *right))
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise LateSampledBeliefMCCFRError("v38 TV distribution is invalid")
    if abs(sum(left) - 1.0) > 1e-12 or abs(sum(right) - 1.0) > 1e-12:
        raise LateSampledBeliefMCCFRError("v38 TV distribution is not normalized")
    return 0.5 * sum(abs(float(a) - float(b)) for a, b in zip(left, right))


def js_divergence(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise LateSampledBeliefMCCFRError("v38 JS distributions differ")
    values = tuple(float(value) for value in (*left, *right))
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise LateSampledBeliefMCCFRError("v38 JS distribution is invalid")
    if abs(sum(left) - 1.0) > 1e-12 or abs(sum(right) - 1.0) > 1e-12:
        raise LateSampledBeliefMCCFRError("v38 JS distribution is not normalized")
    result = 0.0
    for left_value, right_value in zip(left, right):
        midpoint = 0.5 * (float(left_value) + float(right_value))
        if left_value > 0.0:
            result += 0.5 * float(left_value) * math.log(float(left_value) / midpoint)
        if right_value > 0.0:
            result += 0.5 * float(right_value) * math.log(float(right_value) / midpoint)
    if not math.isfinite(result) or result < -1e-15:
        raise LateSampledBeliefMCCFRError("v38 JS result is invalid")
    return max(0.0, result)


def mean_policy(values: Sequence[Sequence[float]]) -> tuple[float, ...]:
    policies = tuple(tuple(float(value) for value in policy) for policy in values)
    if (
        not policies
        or not policies[0]
        or any(len(policy) != len(policies[0]) for policy in policies)
    ):
        raise LateSampledBeliefMCCFRError("v38 policy mean shape differs")
    result = tuple(
        sum(policy[index] for policy in policies) / len(policies)
        for index in range(len(policies[0]))
    )
    if abs(sum(result) - 1.0) > 1e-12 or any(
        not math.isfinite(value) or value < 0.0 for value in result
    ):
        raise LateSampledBeliefMCCFRError("v38 policy mean is invalid")
    return result


def top_action(actions: Sequence[int], probabilities: Sequence[float]) -> int:
    if len(actions) != len(probabilities) or not actions:
        raise LateSampledBeliefMCCFRError("v38 top action lattice differs")
    pairs = tuple(
        (int(action), float(probability))
        for action, probability in zip(actions, probabilities)
    )
    if len({action for action, _ in pairs}) != len(pairs) or any(
        not math.isfinite(probability) or probability < 0.0 for _, probability in pairs
    ):
        raise LateSampledBeliefMCCFRError("v38 top action policy is invalid")
    maximum = max(probability for _, probability in pairs)
    return min(action for action, probability in pairs if probability == maximum)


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
        raise LateSampledBeliefMCCFRError("v38 qualification root count differs")
    checkpoint = [float(root["checkpoint_tv"]) for root in roots]
    seed = [float(root["seed_tv"]) for root in roots]
    divergence = [float(root["teacher_behavior_js"]) for root in roots]
    if any(
        not math.isfinite(value) or value < 0.0
        for value in (*checkpoint, *seed, *divergence)
    ):
        raise LateSampledBeliefMCCFRError("v38 qualification metric is invalid")
    stable = [
        checkpoint[index] <= 0.15 and seed[index] <= 0.20
        for index in range(EXPECTED_ROOTS)
    ]
    partition_coverage = {
        partition: any(
            stable[index] and str(root["partition"]) == partition
            for index, root in enumerate(roots)
        )
        for partition in PARTITIONS
    }
    generation_coverage = {
        str(generation): any(
            stable[index] and int(root["generation"]) == generation
            for index, root in enumerate(roots)
        )
        for generation in GENERATIONS
    }
    checks = {
        "integrity": bool(integrity),
        "first_progress_within_deadline": bool(first_progress_within_deadline),
        "within_deadline": bool(within_deadline),
        "reproducible": bool(reproducible),
        "checkpoint_root_count": sum(value <= 0.15 for value in checkpoint) >= 9,
        "checkpoint_median": statistics.median(checkpoint) <= 0.10,
        "seed_root_count": sum(value <= 0.20 for value in seed) >= 9,
        "seed_median": statistics.median(seed) <= 0.12,
        "teacher_behavior_mean_js": statistics.fmean(divergence) >= 0.01,
        "top1_differences": sum(bool(root["top1_different"]) for root in roots) >= 3,
        "partition_coverage": all(partition_coverage.values()),
        "generation_coverage": all(generation_coverage.values()),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "checkpoint_root_count": sum(value <= 0.15 for value in checkpoint),
            "checkpoint_median": statistics.median(checkpoint),
            "seed_root_count": sum(value <= 0.20 for value in seed),
            "seed_median": statistics.median(seed),
            "teacher_behavior_mean_js": statistics.fmean(divergence),
            "top1_differences": sum(bool(root["top1_different"]) for root in roots),
            "partition_coverage": partition_coverage,
            "generation_coverage": generation_coverage,
        },
    }


_RUNTIME_FIELDS = frozenset(
    {
        "repetition",
        "elapsed_seconds",
        "first_progress_seconds",
        "peak_rss_kib",
        "process_peak_rss_kib",
        "progress_events",
        "runner_elapsed_seconds",
        "runner_peak_rss_kib",
    }
)


def reproducible_view(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            key: reproducible_view(item)
            for key, item in copy.deepcopy(dict(value)).items()
            if key not in _RUNTIME_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [reproducible_view(item) for item in value]
    return value


def outcome_isolation_exact(value: Mapping[str, object]) -> bool:
    return dict(value) == OUTCOME_ISOLATION_CONTRACT
