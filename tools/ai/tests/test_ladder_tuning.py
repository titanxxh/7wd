import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.ai.ladder.__main__ import main as ladder_main
from tools.ai.ladder.evaluation import _policy_args, bot_hash, evaluate
from tools.ai.ladder.opponents import (
    BOTS, BOT_HASHES, MODULES, REFERENCE_BOTS, REFERENCE_HASHES, TunedGreedy, rule_groups,
    tuned_opponent,
)
from tools.ai.ladder.tune import (
    CMA, FIRST_DEAL, SELECTION_DEAL, opponents, play_pair, policy, save, score_champion, search,
)


class WeightTest(unittest.TestCase):
    def test_s1_opponent_matches_the_selected_policy_and_preserves_baselines(self):
        opponent = tuned_opponent("s1")
        self.assertEqual(opponent.policy_hash, "09a26c5d296645ef")
        self.assertEqual(BOT_HASHES["Greedy"], "619757e46452cca2")
        self.assertEqual(BOT_HASHES["OneStep"], "09f3d0c6b4abdb83")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "champion.json"
            save(path, opponent.as_record())
            self.assertEqual(tuned_opponent(str(path)), opponent)

    def test_standalone_evaluation_adds_the_named_opponent_before_previous(self):
        with TemporaryDirectory() as tmp, patch("tools.ai.ladder.__main__.match") as match:
            args = ["ladder", "--output", tmp, "evaluate", "milestone.ts",
                    "--tuned", "s1", "--previous", "previous.ts"]
            with patch("sys.argv", args):
                ladder_main()
            self.assertEqual([c.args[2] for c in match.call_args_list], [
                "Random", "Greedy", "OneStep", tuned_opponent("s1"), Path("previous.ts"),
            ])

    def test_reference_bots_are_opt_in_and_outside_the_rule_baselines(self):
        self.assertEqual(REFERENCE_BOTS, {"Strategist": "strategist:v1"})
        self.assertEqual(REFERENCE_HASHES, {"Strategist": "3546ae6b2d64c1d3"})
        self.assertFalse(set(REFERENCE_BOTS) & set(BOTS))
        self.assertFalse(set(REFERENCE_HASHES.values()) & set(BOT_HASHES.values()))
        self.assertEqual(bot_hash("Strategist"), "3546ae6b2d64c1d3")
        self.assertEqual(_policy_args("opponent", "Strategist"), ["--opponent", "strategist:v1"])
        self.assertEqual(_policy_args("candidate", "Strategist"),
                         ["--candidate", "strategist:v1"])
        expected = {(): ["Random", "Greedy", "OneStep", Path("previous.ts")],
                    ("--reference", "Strategist"):
                        ["Random", "Greedy", "OneStep", "Strategist", Path("previous.ts")]}
        for extra, opponents in expected.items():
            with TemporaryDirectory() as tmp, patch("tools.ai.ladder.__main__.match") as match:
                args = ["ladder", "--output", tmp, "evaluate", "milestone.ts", *extra,
                        "--previous", "previous.ts"]
                with patch("sys.argv", args):
                    ladder_main()
                self.assertEqual([c.args[2] for c in match.call_args_list], opponents)
        with TemporaryDirectory() as tmp, patch("tools.ai.ladder.__main__.match") as match, \
                patch("sys.argv", ["ladder", "--output", tmp, "evaluate", "milestone.ts",
                                   "--reference", "OneStep"]), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            ladder_main()
        match.assert_not_called()

    def test_exact_tokens_stable_ids_and_corruption(self):
        unit = TunedGreedy()
        self.assertEqual(policy(np.zeros(11)), unit)
        self.assertEqual(unit.token, "greedy-tuned:v1:" + ",".join(["1000"] * 11))
        self.assertNotIn(unit.policy_hash, BOT_HASHES.values())
        self.assertEqual(policy(np.array([999, -999] + [0] * 9)).units[:2], (8000, 1))
        for invalid in ((1,) * 10, (True,) * 11, (1.5,) * 11, (0,) * 11, (8001,) * 11):
            with self.assertRaises(ValueError):
                TunedGreedy(invalid)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.json"
            save(path, unit.as_record())
            self.assertEqual(TunedGreedy.load(path), unit)
            data = json.loads(path.read_text())
            data["thousandths"][MODULES[0]] += 1
            save(path, data)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                TunedGreedy.load(path)

    def test_optional_pool_balances_all_seats_without_changing_original_schedule(self):
        tuned = TunedGreedy()
        self.assertEqual(rule_groups(2560, 10), (("one_step", 10), ("greedy", 630)))
        self.assertEqual(rule_groups(2560, 10, tuned),
                         (("one_step", 10), ("greedy", 316), (tuned, 314)))
        with self.assertRaises(ValueError):
            rule_groups(16, 2, tuned)

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_runner_hashes_and_seat_swaps_for_tuned_policies(self):
        runner = os.environ["DUEL_AI_RUNNER"]
        unit = TunedGreedy()
        with patch.dict(os.environ, DUEL_BOT_SERIAL="1"):
            versus = evaluate(runner, unit, "Greedy", 1, roots=1)
            reverse = evaluate(runner, "Greedy", unit, 1, roots=1)
        self.assertEqual(versus["candidate_bot_hash"], unit.policy_hash)
        self.assertEqual(reverse["opponent_bot_hash"], unit.policy_hash)
        self.assertEqual(versus["opponent_bot_hash"], BOT_HASHES["Greedy"])
        self.assertEqual(versus["score"], 0.5)
        self.assertEqual(reverse["score"], 0.5)
        self.assertEqual(versus["terminals"], reverse["terminals"])

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_runner_hashes_and_seat_swaps_for_the_strategist_reference(self):
        runner = os.environ["DUEL_AI_RUNNER"]
        with patch.dict(os.environ, DUEL_BOT_SERIAL="1"):
            versus = evaluate(runner, "Strategist", "Greedy", 1, roots=1)
            reverse = evaluate(runner, "Greedy", "Strategist", 1, roots=1)
        self.assertEqual(versus["candidate_bot_hash"], REFERENCE_HASHES["Strategist"])
        self.assertEqual(reverse["opponent_bot_hash"], REFERENCE_HASHES["Strategist"])
        self.assertEqual(versus["score"] + reverse["score"], 1)
        self.assertEqual(versus["terminals"], reverse["terminals"])


class TuningTest(unittest.TestCase):
    def test_full_covariance_cma_learns_a_rotated_quadratic(self):
        rng = np.random.default_rng(370)
        n = len(MODULES)
        target = rng.uniform(-2.0, 2.0, n)
        rotation, _ = np.linalg.qr(rng.normal(size=(n, n)))
        cma = CMA(n, 12)
        for _ in range(110):
            samples = cma.ask(rng)
            residual = (samples - target) @ rotation
            scores = -(residual ** 2) @ np.linspace(0.5, 5.0, n)
            self.assertEqual(cma.tell(samples, scores), int(scores.argmax()))
        self.assertLess(np.linalg.norm(cma.mean - target), 0.08)
        self.assertGreater(np.linalg.eigvalsh(cma.cov).min(), 0)
        self.assertFalse(np.allclose(cma.cov, np.diag(cma.cov.diagonal())))
        with self.assertRaises(ValueError):
            cma.tell(samples, [np.nan] * 12)

    def test_real_cpu_deal_replays_with_swapped_seats_and_no_sampling_drift(self):
        a, b = TunedGreedy(), policy(np.arange(11) / 4 - 2)
        with patch.dict(os.environ, DUEL_BOT_SERIAL="1"):
            original = play_pair((FIRST_DEAL, a, b))
            swapped = play_pair((FIRST_DEAL, b, a))
            self.assertEqual(original, play_pair((FIRST_DEAL, a, b)))
        self.assertEqual(original, [-v for v in reversed(swapped)])
        rivals = opponents([a, b], 16, FIRST_DEAL)
        self.assertEqual(rivals.count(a), 8)
        self.assertEqual(rivals.count(b), 8)

    def test_search_uses_common_deals_and_past_winners_and_resumes(self):
        batches = []

        def fake_map(fn, tasks, chunksize):
            tasks = list(tasks)
            batches.append(tasks)
            return [[1, 0] if p.units[0] > rival.units[0] else [-1, 0] for _, p, rival in tasks]

        workers = Mock()
        workers.map.side_effect = fake_map
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp)
            winner = search(workers, root, generations=3, population=4, pairs=6, selection=12)
            self.assertEqual(TunedGreedy.load(root / "champion.json"), winner)
            self.assertEqual(len(batches), 4)
            for g, batch in enumerate(batches[:3]):
                self.assertEqual(len(batch), 24)
                first = [(seed, rival) for seed, _, rival in batch[:6]]
                self.assertEqual([s for s, _ in first], list(range(FIRST_DEAL + 6*g, FIRST_DEAL + 6*g + 6)))
                for i in range(6, 24, 6):
                    self.assertEqual([(s, r) for s, _, r in batch[i:i+6]], first)
                self.assertEqual(len({r for _, r in first}), g + 1)
            self.assertEqual(batches[-1][0][0], SELECTION_DEAL)
            again = search(workers, root, generations=3, population=4, pairs=6, selection=12)
            self.assertEqual(winner, again)
            self.assertEqual(len(batches), 4)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                search(workers, root, generations=3, population=4, pairs=7, selection=12)

    def test_selected_policy_joins_one_scoreboard_once(self):
        def result(runner, candidate, opponent, jobs):
            return dict(candidate=str(candidate), opponent=str(opponent))

        with TemporaryDirectory() as tmp, patch("builtins.print"), patch(
            "tools.ai.ladder.tune.evaluate", side_effect=result
        ) as measure:
            board = Path(tmp) / "scoreboard.jsonl"
            for _ in range(2):
                score_champion(TunedGreedy(), Path("milestone.ts"), "runner", board, 4)
            self.assertEqual(measure.call_count, 4)
            rows = [json.loads(line) for line in board.read_text().splitlines()]
            self.assertEqual([r["opponent"] for r in rows],
                             ["Random", "Greedy", "OneStep", "TunedGreedy"])


if __name__ == "__main__":
    unittest.main()
