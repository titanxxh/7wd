from __future__ import annotations

import dataclasses
import unittest

from tools.ai.neural_search import third_last_full_onestep as v41


@dataclasses.dataclass(frozen=True)
class Descriptor:
    partition: str
    generation: int
    pair_index: int


class ThirdLastFullOneStepTest(unittest.TestCase):
    @staticmethod
    def _source() -> tuple[
        list[Descriptor], dict[tuple[str, int, int], v41.RootMetadata]
    ]:
        descriptors = []
        metadata = {}
        for partition in v41.PARTITIONS:
            per_cell = v41.v39.SOURCE_CELL_ROOTS[partition]
            for generation in v41.GENERATIONS:
                excluded = sorted(
                    pair_index
                    for value_partition, value_generation, pair_index in v41.EXCLUDED_IDENTITIES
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
                    metadata[(partition, generation, pair_index)] = v41.RootMetadata(
                        actor=v41.target_actor(partition, generation),
                        decision_index=100,
                        legal_action_count=2,
                        remaining_source_decisions=2,
                        workload_proxy=4,
                    )
        return descriptors, metadata

    def test_frozen_identity_constants_are_balanced_and_bounded(self) -> None:
        identities = v41.EXPECTED_SELECTED_IDENTITIES
        self.assertEqual(len(identities), 12)
        self.assertEqual([item[3] for item in identities].count(0), 6)
        self.assertEqual([item[3] for item in identities].count(1), 6)
        self.assertTrue(all(item[7] <= v41.WORKLOAD_CAP for item in identities))
        self.assertEqual(
            sum(item[5] * v41.WORLD_SUPPORT for item in identities),
            v41.EXPECTED_TRAJECTORIES,
        )

    def test_selector_is_deterministic_and_excludes_prior_roots(self) -> None:
        descriptors, metadata = self._source()
        selected = v41.select_pair_descriptors(
            descriptors, metadata=metadata, enforce_frozen=False
        )
        self.assertEqual(
            selected,
            v41.select_pair_descriptors(
                descriptors, metadata=metadata, enforce_frozen=False
            ),
        )
        identities = v41.root_identities(selected, metadata)
        self.assertEqual([identity[3] for identity in identities].count(0), 6)
        self.assertEqual([identity[3] for identity in identities].count(1), 6)
        self.assertFalse(
            {identity[:3] for identity in identities} & v41.EXCLUDED_IDENTITIES
        )

    def test_selector_rejects_inconsistent_workload_metadata(self) -> None:
        descriptors, metadata = self._source()
        identity = next(iter(metadata))
        metadata[identity] = dataclasses.replace(
            metadata[identity], workload_proxy=5
        )
        with self.assertRaisesRegex(v41.ThirdLastFullOneStepError, "metadata"):
            v41.select_pair_descriptors(
                descriptors, metadata=metadata, enforce_frozen=False
            )

    def test_execution_order_prefers_proxy_then_action_count(self) -> None:
        values = (
            Descriptor("audit", 1, 3),
            Descriptor("update", 1, 2),
            Descriptor("control", 1, 1),
        )
        metadata = {
            ("audit", 1, 3): v41.RootMetadata(1, 10, 5, 2, 10),
            ("update", 1, 2): v41.RootMetadata(1, 10, 3, 2, 6),
            ("control", 1, 1): v41.RootMetadata(0, 10, 2, 3, 6),
        }
        self.assertEqual(
            v41.execution_order(values, metadata, enforce_frozen=False),
            (values[2], values[1], values[0]),
        )

    def test_selector_digest_binds_target_actor(self) -> None:
        actor = v41.target_actor("update", 1)
        self.assertEqual(
            v41.selector_digest("update", 1, actor, 7),
            v41.selector_digest("update", 1, actor, 7),
        )
        with self.assertRaisesRegex(v41.ThirdLastFullOneStepError, "selector"):
            v41.selector_digest("update", 1, 1 - actor, 7)


if __name__ == "__main__":
    unittest.main()
