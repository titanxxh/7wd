from __future__ import annotations

import hashlib
from collections import Counter
from typing import Mapping, Sequence, TypeVar

from tools.ai.neural_search import late_full_onestep_improvement as v39
from tools.ai.neural_search.split import semantic_sha256


CONTRACT_ID = "rapid-v40-actor-stratified-late-full-onestep-v1"
REPORT_CONTRACT_ID = "rapid-v40-actor-stratified-late-full-onestep-report-v1"
SCHEMA_VERSION = 1
PARTITIONS = v39.PARTITIONS
GENERATIONS = v39.GENERATIONS
EXPECTED_ROOTS = v39.EXPECTED_ROOTS
WORLD_SUPPORT = v39.WORLD_SUPPORT
FIRST_PROGRESS_DEADLINE_SECONDS = v39.FIRST_PROGRESS_DEADLINE_SECONDS
TOTAL_DEADLINE_SECONDS = v39.TOTAL_DEADLINE_SECONDS
ROOT_SELECTOR_DOMAIN = "rapid-v40-actor-stratified-late-full-onestep-v1"
ROOT_IDENTITY_SHA256 = (
    "9acdd3027041869a2fb03f3ad9ef78436ecc09311a53615235df60c0744e8001"
)
EXPECTED_SELECTED_IDENTITIES = (
    ("update", 1, 10, 1),
    ("update", 2, 108, 0),
    ("update", 3, 99, 1),
    ("update", 4, 25, 0),
    ("control", 1, 34, 0),
    ("control", 2, 101, 1),
    ("control", 3, 122, 0),
    ("control", 4, 74, 1),
    ("audit", 1, 18, 1),
    ("audit", 2, 44, 0),
    ("audit", 3, 87, 1),
    ("audit", 4, 80, 0),
)
EXCLUDED_IDENTITIES = frozenset(
    set(v39.EXCLUDED_V38_IDENTITIES) | set(v39.EXPECTED_SELECTED_IDENTITIES)
)


class ActorStratifiedLateFullOneStepError(RuntimeError):
    pass


Descriptor = TypeVar("Descriptor")


def target_actor(partition: str, generation: int) -> int:
    if partition not in PARTITIONS or generation not in GENERATIONS:
        raise ActorStratifiedLateFullOneStepError(
            "v40 target actor identity is invalid"
        )
    return (PARTITIONS.index(partition) + generation) % 2


def selector_digest(
    partition: str, generation: int, actor: int, pair_index: int
) -> bytes:
    if actor != target_actor(partition, generation) or pair_index < 0:
        raise ActorStratifiedLateFullOneStepError(
            "v40 root selector identity is invalid"
        )
    return hashlib.sha256(
        f"{ROOT_SELECTOR_DOMAIN}:{partition}:{generation}:{actor}:{pair_index}".encode(
            "ascii"
        )
    ).digest()


def root_identities(
    values: Sequence[Descriptor], actors: Mapping[tuple[str, int, int], int]
) -> tuple[tuple[str, int, int, int], ...]:
    result = []
    for item in values:
        partition = str(getattr(item, "partition"))
        generation = int(getattr(item, "generation"))
        pair_index = int(getattr(item, "pair_index"))
        identity = (partition, generation, pair_index)
        if identity not in actors:
            raise ActorStratifiedLateFullOneStepError("v40 root actor is absent")
        result.append((*identity, int(actors[identity])))
    return tuple(result)


def root_identity_sha256(
    values: Sequence[Descriptor], actors: Mapping[tuple[str, int, int], int]
) -> str:
    return semantic_sha256(
        [
            {
                "partition": partition,
                "generation": generation,
                "pair_index": pair_index,
                "target_actor": actor,
            }
            for partition, generation, pair_index, actor in root_identities(
                values, actors
            )
        ]
    )


def select_pair_descriptors(
    values: Sequence[Descriptor],
    *,
    actors: Mapping[tuple[str, int, int], int],
    enforce_frozen: bool = True,
) -> tuple[Descriptor, ...]:
    descriptors = tuple(values)
    if Counter(str(getattr(item, "partition")) for item in descriptors) != Counter(
        v39.SOURCE_PARTITION_ROOTS
    ):
        raise ActorStratifiedLateFullOneStepError("v40 source partition counts differ")
    selected: list[Descriptor] = []
    for partition in PARTITIONS:
        for generation in GENERATIONS:
            candidates = tuple(
                item
                for item in descriptors
                if str(getattr(item, "partition")) == partition
                and int(getattr(item, "generation")) == generation
            )
            if len(candidates) != v39.SOURCE_CELL_ROOTS[partition]:
                raise ActorStratifiedLateFullOneStepError(
                    "v40 source cell count differs"
                )
            desired_actor = target_actor(partition, generation)
            eligible = tuple(
                item
                for item in candidates
                if (
                    partition,
                    generation,
                    int(getattr(item, "pair_index")),
                )
                not in EXCLUDED_IDENTITIES
                and actors.get(
                    (
                        partition,
                        generation,
                        int(getattr(item, "pair_index")),
                    )
                )
                == desired_actor
            )
            if not eligible:
                raise ActorStratifiedLateFullOneStepError(
                    "v40 actor-stratified cell is empty"
                )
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
    identities = root_identities(result, actors)
    if (
        len(result) != EXPECTED_ROOTS
        or len(set(identities)) != EXPECTED_ROOTS
        or Counter(identity[3] for identity in identities) != Counter({0: 6, 1: 6})
    ):
        raise ActorStratifiedLateFullOneStepError("v40 selected root balance differs")
    if enforce_frozen and (
        identities != EXPECTED_SELECTED_IDENTITIES
        or root_identity_sha256(result, actors) != ROOT_IDENTITY_SHA256
    ):
        raise ActorStratifiedLateFullOneStepError("v40 frozen root identities differ")
    return result
