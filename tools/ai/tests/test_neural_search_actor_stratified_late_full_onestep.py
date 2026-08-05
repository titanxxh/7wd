from __future__ import annotations

import dataclasses
import unittest

from tools.ai.neural_search import actor_stratified_late_full_onestep as v40


@dataclasses.dataclass(frozen=True)
class Descriptor:
    partition: str
    generation: int
    pair_index: int


class ActorStratifiedLateFullOneStepTest(unittest.TestCase):
    def test_target_actor_schedule_is_balanced(self) -> None:
        schedule = [
            v40.target_actor(partition, generation)
            for partition in v40.PARTITIONS
            for generation in v40.GENERATIONS
        ]
        self.assertEqual(schedule.count(0), 6)
        self.assertEqual(schedule.count(1), 6)

    @staticmethod
    def _source() -> tuple[list[Descriptor], dict[tuple[str, int, int], int]]:
        descriptors = []
        actors = {}
        for partition in v40.PARTITIONS:
            per_cell = v40.v39.SOURCE_CELL_ROOTS[partition]
            for generation in v40.GENERATIONS:
                excluded = sorted(
                    pair_index
                    for value_partition, value_generation, pair_index in v40.EXCLUDED_IDENTITIES
                    if value_partition == partition and value_generation == generation
                )
                pair_indexes = [
                    pair_index
                    for pair_index in range(128)
                    if pair_index not in excluded
                ][: per_cell - len(excluded)] + excluded
                for pair_index in pair_indexes:
                    descriptor = Descriptor(partition, generation, pair_index)
                    descriptors.append(descriptor)
                    actors[(partition, generation, pair_index)] = v40.target_actor(
                        partition, generation
                    )
        return descriptors, actors

    def test_selector_is_deterministic_balanced_and_excludes_prior_roots(self) -> None:
        descriptors, actors = self._source()
        selected = v40.select_pair_descriptors(
            descriptors, actors=actors, enforce_frozen=False
        )
        self.assertEqual(len(selected), 12)
        self.assertEqual(
            selected,
            v40.select_pair_descriptors(
                descriptors, actors=actors, enforce_frozen=False
            ),
        )
        identities = v40.root_identities(selected, actors)
        self.assertEqual([identity[3] for identity in identities].count(0), 6)
        self.assertEqual([identity[3] for identity in identities].count(1), 6)
        self.assertFalse(
            {identity[:3] for identity in identities} & v40.EXCLUDED_IDENTITIES
        )

    def test_selector_rejects_absent_actor_metadata(self) -> None:
        descriptors, _ = self._source()
        with self.assertRaisesRegex(v40.ActorStratifiedLateFullOneStepError, "empty"):
            v40.select_pair_descriptors(descriptors, actors={}, enforce_frozen=False)

    def test_selector_digest_binds_target_actor(self) -> None:
        actor = v40.target_actor("update", 1)
        digest = v40.selector_digest("update", 1, actor, 7)
        self.assertEqual(digest, v40.selector_digest("update", 1, actor, 7))
        with self.assertRaisesRegex(
            v40.ActorStratifiedLateFullOneStepError, "selector"
        ):
            v40.selector_digest("update", 1, 1 - actor, 7)


if __name__ == "__main__":
    unittest.main()
