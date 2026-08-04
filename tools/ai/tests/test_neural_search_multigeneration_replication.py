import unittest

from tools.ai.neural_search.multigeneration_replication import (
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    replication_verdict,
)


def summary(overall, seat_zero, seat_one):
    return {
        "summary": {
            "paired_mean_score": overall,
            "by_seat": {
                "0": {"mean_score": seat_zero},
                "1": {"mean_score": seat_one},
            },
        }
    }


def one_step_report(seat_zero_wins, seat_one_wins):
    games = []
    for offset in range(REPLICATION_ROOT_COUNT):
        games.append(
            {
                "root_seed": REPLICATION_ROOT_START + offset,
                "candidate_seat": 0,
                "candidate_score": float(offset < seat_zero_wins),
            }
        )
        games.append(
            {
                "root_seed": REPLICATION_ROOT_START + offset,
                "candidate_seat": 1,
                "candidate_score": float(offset < seat_one_wins),
            }
        )
    return {"opponent_policy_hash": "one-step", "games": games}


class NeuralSearchMultigenerationReplicationTest(unittest.TestCase):
    def test_frozen_root_contract(self):
        self.assertEqual(
            REPLICATION_EVALUATION_SET,
            "learner-multigeneration-replication-v1",
        )
        self.assertEqual(
            (REPLICATION_ROOT_START, REPLICATION_ROOT_COUNT),
            (51712, 64),
        )

    def test_go_requires_strict_direct_seats_and_one_step(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.53125, 0.59375),
            g0_vs_one_step=one_step_report(20, 24),
            candidate_vs_one_step=one_step_report(22, 24),
        )
        self.assertEqual(verdict.verdict, "GO")
        self.assertTrue(verdict.direct_gate)
        self.assertTrue(verdict.one_step_gate)
        self.assertEqual(verdict.one_step_delta.overall, 0.015625)

    def test_direct_seat_at_half_is_no_go(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.625, 0.5),
            g0_vs_one_step=one_step_report(20, 24),
            candidate_vs_one_step=one_step_report(22, 24),
        )
        self.assertEqual(verdict.verdict, "NO-GO")
        self.assertFalse(verdict.direct_gate)

    def test_one_step_seat_regression_is_no_go(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.53125, 0.59375),
            g0_vs_one_step=one_step_report(20, 24),
            candidate_vs_one_step=one_step_report(24, 21),
        )
        self.assertEqual(verdict.verdict, "NO-GO")
        self.assertTrue(verdict.direct_gate)
        self.assertFalse(verdict.one_step_gate)
        self.assertEqual(verdict.one_step_delta.by_seat, (0.0625, -0.046875))


if __name__ == "__main__":
    unittest.main()
