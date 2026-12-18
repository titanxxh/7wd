"""S2 layout contracts on synthetic public views and the exact sampling streams."""

import math
import unittest
from dataclasses import replace

import numpy as np

from tools.ai.ladder.layout.rules import (
    Board, POLITICS, SCIENCE, catalog, eligible, execution, first_operation,
)
from tools.ai.ladder.layout.streams import (
    BLOCK, FIRST, REPEATS, ROLLOUT, Replay, Stratum, continuation, coupled, normalize, sample,
)


def example(seat=0):
    obs = np.zeros(1236, np.float32)
    obs[:8] = (1, 11, seat+1, 7, seat+5, 0, 1, 4)
    obs[34:36] = 12
    return obs


def place_card(obs, row, code, seat, flags=2):
    obs[138 + 6*row:144 + 6*row] = (1, code, 7, 1, seat+2, flags)


class LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        builds, discards, _, cls.place, cls.move, cls.kinds = catalog()
        cls.build = {v["id"]: a for a, v in builds.items()}
        cls.discard = min(discards)

    def choice(self, obs, card=74):
        return eligible(POLITICS, obs, [self.discard, self.build[card]])

    def test_views_and_first_operation_goals(self):
        for seat in range(2):
            obs = example(seat)
            obs[22 + 6*(1-seat)] = 1
            choice, = self.choice(obs)
            self.assertEqual([t["gap"] for t in choice["targets"]], [-1, 0])
            before = Board.observe(obs)
            obs[22 + 6*seat] = 1
            obs[14+seat] = 3
            obs[9] = -2
            after = Board.observe(obs)
            result = execution(choice, before, after, seat, True, [self.place[1], self.place[5]])
            self.assertTrue(result["theirs_to_tied"] and result["goal"] and result["held_first"])
            self.assertEqual(result["military"], 2 if seat else -2)
            self.assertEqual(result["coins"], 3)
            self.assertFalse(execution(choice, before, after, seat, False, [self.place[1]])["held_first"])

    def test_cross_section_move_and_reserve_empty(self):
        obs = example()
        obs[34] = 0
        obs[23] = 2
        choice, = self.choice(obs, 79)
        self.assertEqual({x["action"] for x in choice["targets"]}, {self.move[2, 1], self.move[2, 3]})
        self.assertFalse(self.choice(obs, 81))
        obs[23] = 1
        self.assertFalse(self.choice(obs, 79))  # Would lose the only controlled cube.
        obs[29] = 1
        self.assertFalse(self.choice(obs, 79))  # Tie would go to rival.
        obs[29] = 2
        self.assertEqual(len(self.choice(obs, 79)[0]["targets"]), 2)  # Rival keeps source.

    def test_many_targets_do_not_duplicate_card(self):
        obs = example()
        obs[24] = 2
        choices = eligible(POLITICS, obs, [self.build[81], self.discard, self.build[74]])
        self.assertEqual([x["card"] for x in choices], [74, 81])
        self.assertEqual(len(choices[0]["targets"]), 4)
        self.assertEqual(len(choices[1]["targets"]), 5)
        self.assertFalse(eligible(POLITICS, obs, [self.build[74]]))
        self.assertFalse(eligible(POLITICS, obs, [self.build[81], self.build[74]]))
        obs[3] = 8
        self.assertFalse(self.choice(obs))

    def test_skip_and_conspiracy_are_not_placed_influence(self):
        choice, = self.choice(example(), 81)
        kinds = {name: a for a, name in self.kinds.items()}
        skip = kinds["skip_move_influence"]
        start = kinds["choose_conspirator_place_influence"]
        self.assertEqual(first_operation(choice, [kinds["conspire"], self.place[1]])[0], "conspire")
        self.assertEqual(first_operation(choice, [start, skip, self.place[1]])[0], "skip")
        self.assertEqual(first_operation(choice, [start, self.place[6]])[0], "target")
        politician, = self.choice(example())
        self.assertEqual(first_operation(politician, [self.place[4], self.place[1]])[0], "other")

    def test_exclude_close_wins(self):
        obs = example()
        obs[22:25] = 1
        self.assertFalse(self.choice(obs))
        obs[24] = 0
        self.assertTrue(self.choice(obs, 76))
        for row, code in enumerate((29, 30, 31, 32, 111)):
            place_card(obs, row, code, 0)
        self.assertFalse(eligible(SCIENCE, obs, [self.discard, self.build[52]]))
        obs[138 + 6*4 + 1] = 0
        picks = eligible(SCIENCE, obs, [self.discard, self.build[52], self.build[54]])
        self.assertEqual([x["symbol"] for x in picks], [3, 3])

    def test_snake_progress_divinity_and_duplicate_symbols(self):
        for seat in (0, 1):
            obs = example(seat)
            for i, code in enumerate((111, 124, 125, 29, 53)):
                place_card(obs, i, code, seat)
            place_card(obs, 5, 30, 1-seat, 2 | 32)
            place_card(obs, 6, 31, 1-seat, 32)  # Unbuilt.
            place_card(obs, 7, 0, seat, 32)
            self.assertEqual(Board.observe(obs).signs[seat], {2, 5, 6})
            picks = eligible(SCIENCE, obs, [self.discard, self.build[13], self.build[14], self.build[15]])
            self.assertEqual([x["symbol"] for x in picks], [4])
            before = Board.observe(obs)
            place_card(obs, 8, 31, seat)
            after = Board.observe(obs)
            self.assertTrue(execution(picks[0], before, after, seat, True, [])["goal"])
            self.assertEqual(execution(picks[0], replace(before, start_player=seat),
                                       replace(after, conflict=1), seat, True, [])["military"], 1)

    def test_two_source_domains_and_pairing(self):
        roots = [Stratum(j).root(i) for j in range(16) for i in range(BLOCK)]
        self.assertEqual(roots, list(range(FIRST, FIRST + 16384)))
        self.assertLess(roots[-1], ROLLOUT)
        self.assertEqual(continuation(roots[-1], 7), ROLLOUT + len(roots)*REPEATS - 1)
        self.assertEqual(Stratum(14).fields(), dict(group=14, seat=0, age=2, opponent="602", topic="science"))
        for args in [(FIRST-1, 0), (FIRST, -1), (FIRST, 8), (FIRST+16384, 0)]:
            with self.assertRaises(ValueError):
                continuation(*args)

    def test_conditional_draw_and_identical_first_hand(self):
        logits = list(map(math.log, [.2, .3, .5]))
        np.testing.assert_allclose(normalize(logits[:2]), [.4, .6], rtol=1e-14)
        self.assertEqual(sample(1 << 63, [0.5, 0.5]), 1)
        for seat in (0, 1):
            assigned = []
            for seed in range(5000):
                picked = coupled(Replay, seed, seat, [10, 20, 30], logits, [10, 20])
                self.assertAlmostEqual(picked["mass"], .5)
                self.assertEqual(picked["redraw"] is None, picked["raw"] == picked["assigned"])
                if picked["raw"] in (10, 20):
                    self.assertEqual(picked["raw"], picked["assigned"])
                assigned.append(picked["assigned"])
            self.assertEqual(set(assigned), {10, 20})
            self.assertAlmostEqual(assigned.count(10)/5000, .4, delta=.025)
            self.assertEqual(coupled(Replay, 4, seat, [10, 20, 30], logits, [30])["assigned"], 30)
            self.assertEqual(coupled(Replay, 4, seat, [10, 20], [0, -1500], [20])["assigned"], 20)

    def test_empty_or_unordered_partitions_rejected(self):
        for actions in ([], [2, 5], [5, 2], [5, 5], [9]):
            with self.assertRaises(ValueError):
                coupled(Replay, 0, 1, [2, 5], [0, 0], actions)


if __name__ == "__main__":
    unittest.main()
