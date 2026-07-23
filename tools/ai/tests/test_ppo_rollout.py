import json
import math
import os
import statistics
import sys
import unittest
from itertools import islice
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))
sys.path.insert(0, str(BUILD_DIR / "open_spiel-build/python"))

import pyspiel

from tools.ai.ppo.rollout import (
    PolicyAssignment,
    RolloutTask,
    TorchPolicy,
    UniformPolicy,
    collect_game,
    current_policy_seat,
    iter_validation_cases,
    sample_categorical,
)
from tools.ai.ppo.model import SharedActorCritic


class PpoRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("seven_wonders_duel")

    def test_categorical_sampling_uses_sorted_ids_and_strict_cumulative_boundaries(self):
        actions = [7, 3]
        probabilities = [0.8, 0.2]
        self.assertEqual(sample_categorical(actions, probabilities, 0.0), 3)
        self.assertEqual(sample_categorical(actions, probabilities, 0.2), 7)
        self.assertEqual(sample_categorical(actions, probabilities, 0.999999), 7)

    def test_current_policy_seat_alternates_by_game_id(self):
        self.assertEqual([current_policy_seat(index) for index in range(6)], [0, 1, 0, 1, 0, 1])

    def test_uniform_self_play_collects_a_complete_deterministic_game(self):
        policy = UniformPolicy()
        task = RolloutTask(
            update=0,
            game_index=0,
            seats=(
                PolicyAssignment(100, policy, True),
                PolicyAssignment(100, policy, True),
            ),
        )

        first = collect_game(self.game, task, master_seed=20260714)
        second = collect_game(self.game, task, master_seed=20260714)

        self.assertEqual(first.transcript, second.transcript)
        self.assertEqual(first.returns, second.returns)
        self.assertIn(first.terminal_reason, {"military", "science", "political", "civilian", "draw"})
        self.assertGreater(len(first.decisions), 0)
        self.assertEqual({decision.acting_player for decision in first.decisions}, {0, 1})
        self.assertEqual(first.player_decision_count, len(first.decisions))
        self.assertLessEqual(first.player_decision_count, self.game.max_game_length())
        self.assertLessEqual(len(first.transcript), self.game.max_history_length())
        phases = {decision.phase for decision in first.decisions}
        self.assertIn(9, phases)
        self.assertIn(11, phases)
        self.assertTrue(phases.intersection(range(16, 22)))
        replay = self.game.new_initial_state()
        for _, action in first.transcript:
            replay.apply_action(action)
        terminal_code = json.loads(replay.observation_string(0))["terminal"][0]
        self.assertEqual(
            first.terminal_reason,
            {1: "military", 2: "science", 3: "political", 4: "civilian", 5: "draw"}[
                terminal_code
            ],
        )
        for decision in first.decisions:
            self.assertEqual(decision.information_state.shape, (18134,))
            self.assertEqual(str(decision.information_state.dtype), "torch.int16")
            self.assertIn(decision.action, decision.legal_actions)
            self.assertEqual(decision.target_return, first.returns[decision.acting_player])
            self.assertTrue(math.isfinite(decision.old_log_probability))
            self.assertGreaterEqual(decision.old_value, -1.0)
            self.assertLessEqual(decision.old_value, 1.0)

    def test_different_master_seed_changes_the_transcript(self):
        policy = UniformPolicy()
        task = RolloutTask(
            update=0,
            game_index=7,
            seats=(
                PolicyAssignment(100, policy, True),
                PolicyAssignment(100, policy, True),
            ),
        )
        first = collect_game(self.game, task, master_seed=20260714)
        second = collect_game(self.game, task, master_seed=20260715)
        self.assertNotEqual(first.transcript, second.transcript)

    def test_history_match_records_only_current_policy_decisions(self):
        current = UniformPolicy()
        history = UniformPolicy()
        seat = current_policy_seat(9)
        assignments = [
            PolicyAssignment(55, history, False),
            PolicyAssignment(55, history, False),
        ]
        assignments[seat] = PolicyAssignment(101, current, True)
        trajectory = collect_game(
            self.game,
            RolloutTask(update=3, game_index=9, seats=tuple(assignments)),
            master_seed=20260714,
        )

        self.assertGreater(len(trajectory.decisions), 0)
        self.assertEqual({decision.acting_player for decision in trajectory.decisions}, {seat})
        self.assertEqual({decision.policy_id for decision in trajectory.decisions}, {101})
        self.assertLess(len(trajectory.decisions), trajectory.player_decision_count)

    def test_torch_policy_is_a_frozen_snapshot_with_legal_probabilities(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        policy = TorchPolicy(model)
        information_state = torch.zeros(18134, dtype=torch.int16)
        legal_actions = (0, 7, 4511)

        before = policy.evaluate(information_state, legal_actions)
        with torch.no_grad():
            model.policy_head.bias[0] += 100.0
        after = policy.evaluate(information_state, legal_actions)

        self.assertEqual(before, after)
        self.assertEqual(len(before.probabilities), len(legal_actions))
        self.assertAlmostEqual(math.fsum(before.probabilities), 1.0, places=6)
        self.assertTrue(all(probability > 0.0 for probability in before.probabilities))
        self.assertGreaterEqual(before.value, -1.0)
        self.assertLessEqual(before.value, 1.0)

    def test_fresh_torch_policy_is_not_saturated_on_fixed_full_game_states(self):
        uniform = UniformPolicy()
        trajectory = collect_game(
            self.game,
            RolloutTask(
                0,
                0,
                (
                    PolicyAssignment(0, uniform, True),
                    PolicyAssignment(0, uniform, True),
                ),
            ),
        )
        torch.manual_seed(20260714)
        policy = TorchPolicy(SharedActorCritic())
        outputs = [
            policy.evaluate(decision.information_state, decision.legal_actions)
            for decision in trajectory.decisions
        ]
        entropies = [
            -math.fsum(
                probability * math.log(probability)
                for probability in output.probabilities
                if probability > 0.0
            )
            for output in outputs
        ]
        self.assertGreater(statistics.median(entropies), 0.5)
        self.assertLess(
            statistics.median(max(output.probabilities) for output in outputs), 0.9
        )
        self.assertLess(statistics.median(abs(output.value) for output in outputs), 0.9)

    def test_validation_cases_use_only_reserved_roots_and_sorted_action_ids(self):
        cases = list(islice(iter_validation_cases(self.game, 3), 3))
        self.assertEqual(len(cases), 3)
        for root_seed, decision_index, state, legal_actions in cases:
            self.assertEqual(root_seed, 30000)
            self.assertGreaterEqual(decision_index, 0)
            self.assertEqual(state.shape, (18134,))
            self.assertEqual(legal_actions, tuple(sorted(legal_actions)))


if __name__ == "__main__":
    unittest.main()
