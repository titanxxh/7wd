import unittest

from tools.ai.neural_search.replication import (
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    ReplicationError,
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


class NeuralSearchReplicationTest(unittest.TestCase):
    def test_frozen_root_contract(self):
        self.assertEqual(REPLICATION_EVALUATION_SET, "learner-replication-v1")
        self.assertEqual(REPLICATION_ROOT_START, 50800)
        self.assertEqual(REPLICATION_ROOT_COUNT, 64)

    def test_go_requires_direct_and_onestep_replication(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.53125, 0.59375),
            g0_vs_one_step=one_step_report(24, 30),
            candidate_vs_one_step=one_step_report(25, 30),
        )

        self.assertEqual(verdict.verdict, "GO")
        self.assertTrue(verdict.direct_gate)
        self.assertTrue(verdict.one_step_gate)
        self.assertEqual(verdict.one_step_delta.overall, 1 / 128)
        self.assertEqual(verdict.one_step_delta.by_seat, (1 / 64, 0.0))

    def test_direct_seat_failure_is_no_go(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.50, 0.625),
            g0_vs_one_step=one_step_report(24, 30),
            candidate_vs_one_step=one_step_report(25, 30),
        )

        self.assertEqual(verdict.verdict, "NO-GO")
        self.assertFalse(verdict.direct_gate)
        self.assertTrue(verdict.one_step_gate)

    def test_onestep_seat_regression_is_no_go(self):
        verdict = replication_verdict(
            direct=summary(0.5625, 0.53125, 0.59375),
            g0_vs_one_step=one_step_report(24, 30),
            candidate_vs_one_step=one_step_report(28, 27),
        )

        self.assertEqual(verdict.verdict, "NO-GO")
        self.assertTrue(verdict.direct_gate)
        self.assertFalse(verdict.one_step_gate)
        self.assertEqual(verdict.one_step_delta.by_seat, (0.0625, -0.046875))

    def test_invalid_summary_is_rejected(self):
        with self.assertRaisesRegex(ReplicationError, "score is invalid"):
            replication_verdict(
                direct=summary(float("nan"), 0.6, 0.6),
                g0_vs_one_step=one_step_report(24, 30),
                candidate_vs_one_step=one_step_report(25, 30),
            )


if __name__ == "__main__":
    unittest.main()
