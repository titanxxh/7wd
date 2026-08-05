from __future__ import annotations

import unittest

from tools.ai import probe_information_set_terminal_reanalysis as v34
from tools.ai import probe_third_last_full_onestep as probe


class FakeSource:
    def __init__(self) -> None:
        self.games = {
            (7, 0): {"row_start": 0, "decisions": 6},
        }
        self.offsets = [0, 1, 3, 4, 8, 10, 13]
        self.actor = [0, 0, 1, 1, 0, 1]


class ThirdLastFullOneStepProbeTest(unittest.TestCase):
    @staticmethod
    def _descriptor() -> v34.PairDescriptor:
        return v34.PairDescriptor(
            partition="update",
            generation=1,
            pair_index=7,
            root_seed=123,
            source_game={"seat_swap": 0},
        )

    def test_metadata_uses_third_last_branch_and_exact_workload(self) -> None:
        metadata = probe._third_last_metadata(self._descriptor(), FakeSource())
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.actor, 1)
        self.assertEqual(metadata.decision_index, 3)
        self.assertEqual(metadata.legal_action_count, 4)
        self.assertEqual(metadata.remaining_source_decisions, 2)
        self.assertEqual(metadata.workload_proxy, 8)

    def test_metadata_returns_none_with_too_few_branches(self) -> None:
        source = FakeSource()
        source.offsets = [0, 1, 2, 3, 4, 5, 7]
        self.assertIsNone(probe._third_last_metadata(self._descriptor(), source))

    def test_root_metadata_map_rejects_overlapping_identities(self) -> None:
        descriptor = self._descriptor()
        with self.assertRaisesRegex(
            probe.ThirdLastFullOneStepProbeError, "overlap"
        ):
            probe._root_metadata_map((descriptor, descriptor), {1: FakeSource()})

    def test_output_path_is_frozen(self) -> None:
        self.assertTrue(
            str(probe.DEFAULT_OUTPUT).endswith(
                "rapid-v41-third-last-full-onestep/qualification-v1"
            )
        )


if __name__ == "__main__":
    unittest.main()
