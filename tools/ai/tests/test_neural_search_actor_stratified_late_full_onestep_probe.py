from __future__ import annotations

import unittest

from tools.ai import probe_actor_stratified_late_full_onestep as probe
from tools.ai import probe_information_set_terminal_reanalysis as v34


class FakeSource:
    def __init__(self) -> None:
        self.games = {
            (7, 0): {"row_start": 0, "decisions": 5},
        }
        self.offsets = [0, 1, 3, 4, 6, 8]
        self.actor = [0, 0, 1, 1, 0]


class ActorStratifiedLateFullOneStepProbeTest(unittest.TestCase):
    def test_late_root_actor_uses_second_last_branch(self) -> None:
        descriptor = v34.PairDescriptor(
            partition="update",
            generation=1,
            pair_index=7,
            root_seed=123,
            source_game={"seat_swap": 0},
        )
        self.assertEqual(probe._late_root_actor(descriptor, FakeSource()), 1)

    def test_root_actor_map_rejects_overlapping_identities(self) -> None:
        descriptor = v34.PairDescriptor(
            partition="update",
            generation=1,
            pair_index=7,
            root_seed=123,
            source_game={"seat_swap": 0},
        )
        with self.assertRaisesRegex(
            probe.ActorStratifiedLateFullOneStepProbeError, "overlap"
        ):
            probe._root_actor_map((descriptor, descriptor), {1: FakeSource()})

    def test_output_path_is_frozen(self) -> None:
        self.assertTrue(
            str(probe.DEFAULT_OUTPUT).endswith(
                "rapid-v40-actor-stratified-late-full-onestep/qualification-v1"
            )
        )


if __name__ == "__main__":
    unittest.main()
