from __future__ import annotations

import copy
import hashlib
from collections import Counter
from typing import Mapping, Sequence, TypeVar

from tools.ai.neural_search import information_set_terminal_reanalysis as terminal


CONTRACT_ID = "rapid-v37-two-onestep-prefix-reanalysis-v1"
REPORT_CONTRACT_ID = "rapid-v37-two-onestep-prefix-reanalysis-report-v1"
RUNNER_INPUT_CONTRACT_ID = (
    "rapid-v37-two-onestep-prefix-terminal-rollout-input-v1"
)
RUNNER_OUTPUT_CONTRACT_ID = (
    "rapid-v37-two-onestep-prefix-terminal-rollout-output-v1"
)
RUNNER_MODE = "rapid-v37-two-onestep-prefix-terminal-rollout"
SCHEMA_VERSION = 1
RUN_SEED = terminal.RUN_SEED
BELIEF_QUANTILES = terminal.BELIEF_QUANTILES
GENERATIONS = terminal.GENERATIONS
EXPECTED_PARTITION_ROOTS = {"update": 64, "control": 96, "audit": 96}
EXPECTED_UPDATE_PER_GENERATION = 16
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 1_800
WORKER_THREADS = 20
ONESTEP_DECISION_LIMIT = 2
CHUNK_ROOTS = 32
TEACHER_POLICY_ID = 0x770259415840D80E
TEACHER_POLICY_HASH = "770259415840d80e"
PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
PARENT_MODEL_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
CHANCE_SCHEDULE_ID = terminal.TERMINAL_CHANCE_DOMAIN
UPDATE_SELECTOR_DOMAIN = "rapid-v37-update-calibration-v1"
OUTCOME_ISOLATION_CONTRACT = {
    "root_selection_outcome_free": True,
    "calibration_subset_outcome_free": True,
    "teacher_outcome_free": True,
    "scale_frozen_before_pair_terminal": True,
    "source_actual_world_excluded": True,
    "v34_per_root_payload_read": False,
    "v36_effect_payload_read": False,
}


class TwoOneStepPrefixReanalysisError(RuntimeError):
    pass


Descriptor = TypeVar("Descriptor")


def update_calibration_digest(generation: int, pair_index: int) -> bytes:
    if generation not in GENERATIONS or pair_index < 0:
        raise TwoOneStepPrefixReanalysisError(
            "v37 update calibration identity is invalid"
        )
    return hashlib.sha256(
        f"{UPDATE_SELECTOR_DOMAIN}:{generation}:{pair_index}".encode("ascii")
    ).digest()


def select_pair_descriptors(values: Sequence[Descriptor]) -> tuple[Descriptor, ...]:
    descriptors = tuple(values)
    partitions = Counter(str(getattr(item, "partition")) for item in descriptors)
    if partitions != Counter({"update": 320, "control": 96, "audit": 96}):
        raise TwoOneStepPrefixReanalysisError(
            "v37 source pair partition counts differ"
        )
    selected: list[Descriptor] = [
        item for item in descriptors if getattr(item, "partition") != "update"
    ]
    for generation in GENERATIONS:
        candidates = [
            item
            for item in descriptors
            if getattr(item, "partition") == "update"
            and int(getattr(item, "generation")) == generation
        ]
        if len(candidates) != 80:
            raise TwoOneStepPrefixReanalysisError(
                "v37 update generation count differs"
            )
        selected.extend(
            sorted(
                candidates,
                key=lambda item: (
                    update_calibration_digest(
                        generation, int(getattr(item, "pair_index"))
                    ),
                    int(getattr(item, "pair_index")),
                ),
            )[:EXPECTED_UPDATE_PER_GENERATION]
        )
    result = tuple(
        sorted(
            selected,
            key=lambda item: (
                str(getattr(item, "partition")),
                int(getattr(item, "generation")),
                int(getattr(item, "pair_index")),
            ),
        )
    )
    counts = Counter(str(getattr(item, "partition")) for item in result)
    per_generation = Counter(
        int(getattr(item, "generation"))
        for item in result
        if getattr(item, "partition") == "update"
    )
    identities = {
        (
            str(getattr(item, "partition")),
            int(getattr(item, "generation")),
            int(getattr(item, "pair_index")),
        )
        for item in result
    }
    if (
        counts != Counter(EXPECTED_PARTITION_ROOTS)
        or per_generation
        != Counter(
            {generation: EXPECTED_UPDATE_PER_GENERATION for generation in GENERATIONS}
        )
        or len(identities) != len(result)
    ):
        raise TwoOneStepPrefixReanalysisError(
            "v37 selected pair identities differ"
        )
    return result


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
    return terminal.development_gates(
        update=update,
        control=control,
        audit=audit,
        combined=combined,
        update_kl=update_kl,
        reproducible=reproducible,
        integrity=integrity,
        within_deadline=within_deadline,
        first_progress_within_deadline=first_progress_within_deadline,
    )


def reproducible_view(report: Mapping[str, object]) -> dict[str, object]:
    result = copy.deepcopy(dict(report))
    for field in (
        "repetition",
        "elapsed_seconds",
        "first_progress_seconds",
        "runner_elapsed_seconds",
        "runner_peak_rss_kib",
        "runner_peak_cuda_bytes",
        "peak_rss_kib",
        "progress_events",
    ):
        result.pop(field, None)
    return result


def outcome_isolation_exact(value: Mapping[str, object]) -> bool:
    return dict(value) == OUTCOME_ISOLATION_CONTRACT
