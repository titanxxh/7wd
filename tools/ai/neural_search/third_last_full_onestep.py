from __future__ import annotations

import dataclasses
import hashlib
from collections import Counter
from typing import Mapping, Sequence, TypeVar

from tools.ai.neural_search import actor_stratified_late_full_onestep as v40
from tools.ai.neural_search import late_full_onestep_improvement as v39
from tools.ai.neural_search.split import semantic_sha256


CONTRACT_ID = "rapid-v41-third-last-full-onestep-v1"
REPORT_CONTRACT_ID = "rapid-v41-third-last-full-onestep-report-v1"
SCHEMA_VERSION = 1
PARTITIONS = v39.PARTITIONS
GENERATIONS = v39.GENERATIONS
EXPECTED_ROOTS = v39.EXPECTED_ROOTS
WORLD_SUPPORT = v39.WORLD_SUPPORT
FIRST_PROGRESS_DEADLINE_SECONDS = v39.FIRST_PROGRESS_DEADLINE_SECONDS
TOTAL_DEADLINE_SECONDS = v39.TOTAL_DEADLINE_SECONDS
ROOT_SELECTOR_DOMAIN = CONTRACT_ID
BRANCHING_OFFSET = -3
WORKLOAD_CAP = 20
EXPECTED_TRAJECTORIES = 992
ROOT_IDENTITY_SHA256 = (
    "b0f3b27aee5c345d6083388fa23d530948a1b95b49efd32fb3c30f8321a55da5"
)
EXPECTED_ELIGIBLE_COUNTS = {
    ("update", 1): 29,
    ("update", 2): 35,
    ("update", 3): 22,
    ("update", 4): 26,
    ("control", 1): 6,
    ("control", 2): 9,
    ("control", 3): 9,
    ("control", 4): 8,
    ("audit", 1): 7,
    ("audit", 2): 8,
    ("audit", 3): 8,
    ("audit", 4): 11,
}


@dataclasses.dataclass(frozen=True)
class RootMetadata:
    actor: int
    decision_index: int
    legal_action_count: int
    remaining_source_decisions: int
    workload_proxy: int


# partition, generation, pair, actor, decision, actions, remaining, proxy
EXPECTED_SELECTED_IDENTITIES = (
    ("update", 1, 31, 1, 104, 9, 2, 18),
    ("update", 2, 1, 0, 128, 3, 3, 9),
    ("update", 3, 2, 1, 119, 5, 2, 10),
    ("update", 4, 106, 0, 146, 5, 2, 10),
    ("control", 1, 87, 0, 130, 6, 2, 12),
    ("control", 2, 72, 1, 123, 7, 2, 14),
    ("control", 3, 7, 0, 121, 2, 3, 6),
    ("control", 4, 64, 1, 129, 2, 2, 4),
    ("audit", 1, 57, 1, 130, 9, 2, 18),
    ("audit", 2, 39, 0, 118, 2, 2, 4),
    ("audit", 3, 27, 1, 126, 8, 2, 16),
    ("audit", 4, 124, 0, 123, 4, 2, 8),
)
EXPECTED_EXECUTION_IDENTITIES = (
    ("control", 4, 64),
    ("audit", 2, 39),
    ("control", 3, 7),
    ("audit", 4, 124),
    ("update", 2, 1),
    ("update", 3, 2),
    ("update", 4, 106),
    ("control", 1, 87),
    ("control", 2, 72),
    ("audit", 3, 27),
    ("update", 1, 31),
    ("audit", 1, 57),
)
EXCLUDED_IDENTITIES = frozenset(
    set(v40.EXCLUDED_IDENTITIES)
    | {identity[:3] for identity in v40.EXPECTED_SELECTED_IDENTITIES}
)


class ThirdLastFullOneStepError(RuntimeError):
    pass


Descriptor = TypeVar("Descriptor")
Identity = tuple[str, int, int]


def target_actor(partition: str, generation: int) -> int:
    return v40.target_actor(partition, generation)


def selector_digest(
    partition: str, generation: int, actor: int, pair_index: int
) -> bytes:
    if actor != target_actor(partition, generation) or pair_index < 0:
        raise ThirdLastFullOneStepError("v41 root selector identity is invalid")
    return hashlib.sha256(
        f"{ROOT_SELECTOR_DOMAIN}:{partition}:{generation}:{actor}:{pair_index}".encode(
            "ascii"
        )
    ).digest()


def _metadata_record(metadata: RootMetadata) -> dict[str, int]:
    return {
        "target_actor": metadata.actor,
        "decision_index": metadata.decision_index,
        "branching_offset": BRANCHING_OFFSET,
        "legal_action_count": metadata.legal_action_count,
        "remaining_source_decisions": metadata.remaining_source_decisions,
        "workload_proxy": metadata.workload_proxy,
    }


def _valid_metadata(metadata: RootMetadata) -> bool:
    return bool(
        metadata.actor in (0, 1)
        and metadata.decision_index >= 0
        and metadata.legal_action_count >= 2
        and metadata.remaining_source_decisions >= 2
        and metadata.workload_proxy
        == metadata.legal_action_count * metadata.remaining_source_decisions
    )


def root_identity_records(
    values: Sequence[Descriptor], metadata: Mapping[Identity, RootMetadata]
) -> tuple[dict[str, object], ...]:
    result = []
    for item in values:
        identity = (
            str(getattr(item, "partition")),
            int(getattr(item, "generation")),
            int(getattr(item, "pair_index")),
        )
        root_metadata = metadata.get(identity)
        if root_metadata is None or not _valid_metadata(root_metadata):
            raise ThirdLastFullOneStepError("v41 root metadata is absent or invalid")
        result.append(
            {
                "partition": identity[0],
                "generation": identity[1],
                "pair_index": identity[2],
                **_metadata_record(root_metadata),
            }
        )
    return tuple(result)


def root_identities(
    values: Sequence[Descriptor], metadata: Mapping[Identity, RootMetadata]
) -> tuple[tuple[str, int, int, int, int, int, int, int], ...]:
    return tuple(
        (
            str(record["partition"]),
            int(record["generation"]),
            int(record["pair_index"]),
            int(record["target_actor"]),
            int(record["decision_index"]),
            int(record["legal_action_count"]),
            int(record["remaining_source_decisions"]),
            int(record["workload_proxy"]),
        )
        for record in root_identity_records(values, metadata)
    )


def root_identity_sha256(
    values: Sequence[Descriptor], metadata: Mapping[Identity, RootMetadata]
) -> str:
    return semantic_sha256(list(root_identity_records(values, metadata)))


def execution_order(
    values: Sequence[Descriptor],
    metadata: Mapping[Identity, RootMetadata],
    *,
    enforce_frozen: bool = True,
) -> tuple[Descriptor, ...]:
    def key(item: Descriptor) -> tuple[int, int, int, int, int]:
        identity = (
            str(getattr(item, "partition")),
            int(getattr(item, "generation")),
            int(getattr(item, "pair_index")),
        )
        root_metadata = metadata.get(identity)
        if root_metadata is None or not _valid_metadata(root_metadata):
            raise ThirdLastFullOneStepError("v41 execution metadata is invalid")
        return (
            root_metadata.workload_proxy,
            root_metadata.legal_action_count,
            PARTITIONS.index(identity[0]),
            identity[1],
            identity[2],
        )

    result = tuple(sorted(values, key=key))
    identities = tuple(
        (
            str(getattr(item, "partition")),
            int(getattr(item, "generation")),
            int(getattr(item, "pair_index")),
        )
        for item in result
    )
    if (
        enforce_frozen
        and len(result) == EXPECTED_ROOTS
        and identities != EXPECTED_EXECUTION_IDENTITIES
    ):
        raise ThirdLastFullOneStepError("v41 frozen execution order differs")
    return result


def select_pair_descriptors(
    values: Sequence[Descriptor],
    *,
    metadata: Mapping[Identity, RootMetadata],
    enforce_frozen: bool = True,
) -> tuple[Descriptor, ...]:
    descriptors = tuple(values)
    if Counter(str(getattr(item, "partition")) for item in descriptors) != Counter(
        v39.SOURCE_PARTITION_ROOTS
    ):
        raise ThirdLastFullOneStepError("v41 source partition counts differ")
    selected: list[Descriptor] = []
    eligible_counts: dict[tuple[str, int], int] = {}
    for partition in PARTITIONS:
        for generation in GENERATIONS:
            candidates = tuple(
                item
                for item in descriptors
                if str(getattr(item, "partition")) == partition
                and int(getattr(item, "generation")) == generation
            )
            if len(candidates) != v39.SOURCE_CELL_ROOTS[partition]:
                raise ThirdLastFullOneStepError("v41 source cell count differs")
            desired_actor = target_actor(partition, generation)
            eligible = []
            for item in candidates:
                identity = (partition, generation, int(getattr(item, "pair_index")))
                root_metadata = metadata.get(identity)
                if identity in EXCLUDED_IDENTITIES or root_metadata is None:
                    continue
                if not _valid_metadata(root_metadata):
                    raise ThirdLastFullOneStepError("v41 candidate metadata is invalid")
                if (
                    root_metadata.actor == desired_actor
                    and root_metadata.workload_proxy <= WORKLOAD_CAP
                ):
                    eligible.append(item)
            eligible_counts[(partition, generation)] = len(eligible)
            if not eligible:
                raise ThirdLastFullOneStepError("v41 workload-stratified cell is empty")
            selected.append(
                min(
                    eligible,
                    key=lambda item: (
                        selector_digest(
                            partition,
                            generation,
                            desired_actor,
                            int(getattr(item, "pair_index")),
                        ),
                        int(getattr(item, "pair_index")),
                    ),
                )
            )
    result = tuple(selected)
    identities = root_identities(result, metadata)
    if (
        len(result) != EXPECTED_ROOTS
        or len(set(identities)) != EXPECTED_ROOTS
        or Counter(identity[3] for identity in identities) != Counter({0: 6, 1: 6})
    ):
        raise ThirdLastFullOneStepError("v41 selected root balance differs")
    if enforce_frozen and (
        eligible_counts != EXPECTED_ELIGIBLE_COUNTS
        or identities != EXPECTED_SELECTED_IDENTITIES
        or root_identity_sha256(result, metadata) != ROOT_IDENTITY_SHA256
        or sum(identity[5] * WORLD_SUPPORT for identity in identities)
        != EXPECTED_TRAJECTORIES
    ):
        raise ThirdLastFullOneStepError("v41 frozen root identities differ")
    if enforce_frozen:
        execution_order(result, metadata)
    return result
