import unittest

from tools.ai.neural_search.on_policy_value_collection import (
    COLLECTIONS,
    RUN_SEED,
    root_collision_proof,
    root_schedule,
)
from tools.ai.neural_search.selfplay import derive_self_play_root


class OnPolicyValueCollectionTest(unittest.TestCase):
    def test_stage_schedules_are_symmetric_and_frozen(self):
        for name in ("stage-a", "stage-b"):
            schedule = root_schedule(name)
            config = COLLECTIONS[name]
            self.assertEqual(len(schedule), config["games"])
            for pair in range(config["pairs"]):
                rows = [item for item in schedule if item[0] == pair]
                self.assertEqual([item[1] for item in rows], [0, 1])
                self.assertEqual(rows[0][2], rows[1][2])
                self.assertEqual(
                    rows[0][2],
                    derive_self_play_root(
                        config["token"], pair, run_seed=RUN_SEED
                    ),
                )

    def test_root_domains_do_not_overlap(self):
        proof = root_collision_proof()
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["stage_a_stage_b_intersection"], 0)
        self.assertEqual(proof["stage_a_historical_intersection"], 0)
        self.assertEqual(proof["stage_b_historical_intersection"], 0)
        self.assertEqual(proof["reserved_evaluation_intersection"], 0)


if __name__ == "__main__":
    unittest.main()
