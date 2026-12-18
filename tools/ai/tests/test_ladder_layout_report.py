"""Pair integrity and whole-opening bootstrap checks for the offline layout study."""

import unittest
from unittest.mock import patch

import numpy as np

from tools.ai.ladder.layout.experiment import check_pairs
from tools.ai.ladder.layout.report import bootstrap, compare, report


class ReportingTest(unittest.TestCase):
    def test_strata_never_mix_and_repetitions_are_not_separate_deals(self):
        values = np.broadcast_to(np.arange(8)[:, None] / 8, (8, 32)).copy()
        resampled = bootstrap(values)
        self.assertEqual(resampled.shape, (10000, 8))
        np.testing.assert_array_equal(resampled, np.broadcast_to(values[:, 0], resampled.shape))
        with self.assertRaises(ValueError):
            bootstrap(np.repeat(values, 8, axis=1))

    def test_equal_pick_requires_full_trace_equality(self):
        games = [dict(root=1, repeat=r, forced=flag, seed=10+r, first=3,
                      pick=dict(raw=3, assigned=3), trace=[[0, 4], [1, 6]])
                 for r in range(8) for flag in (False, True)]
        self.assertEqual(check_pairs({"root": 1}, games), 8)
        games[9]["trace"][1][1] = 5
        with self.assertRaisesRegex(ValueError, "diverged"):
            check_pairs({"root": 1}, games)

    def test_draws_reverse_transitions_and_zero_effect_pairs(self):
        def game(action, points):
            return dict(first=action, terminal=dict(reason=5 if points == .5 else 4, points=points),
                        details=dict(early=False, taken=action == 1, goal=action == 1,
                                     coins=0, rival_coins=0, military=0, conflict_delta=0,
                                     picks=[1, 1], peaks=[[0, 4], [5, 2]]))

        record = dict(seat=1, mass=.25)
        pairs = [(game(0, 0), game(1, .5)), (game(0, 1), game(1, 0)),
                 (game(1, 1), game(1, 1)), (game(0, 0), game(1, 1))]
        result = compare([(record, pairs)], [-1, 1], screened=3)
        self.assertEqual(result["delta"], .125)
        self.assertEqual(result["changed_rate"], .75)
        self.assertEqual(result["transitions"]["civilian.win"]["civilian.loss"], 1)
        self.assertEqual(result["transitions"]["civilian.loss"]["civilian.win"], 1)
        self.assertEqual(result["assigned"]["events"]["own_symbols_5"], 4)
        self.assertEqual(result["assigned"]["events"]["rival_halls_4"], 4)

    def test_no_report_from_incomplete_replay(self):
        with patch("tools.ai.ladder.layout.report.read", return_value={"verified": 4095}):
            with self.assertRaisesRegex(ValueError, "complete verified traces"):
                report()


if __name__ == "__main__":
    unittest.main()
