import math
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path


BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))
sys.path.insert(0, str(BUILD_DIR / "open_spiel-build/python"))

import pyspiel
import torch

from tools.ai.neural_search.model import DenseResMlp
from tools.ai.ppo.rollout import (
    PolicyAssignment,
    RolloutTask,
    UniformPolicy,
    collect_game,
)
from tools.ai.regularized_pg.rollout import (
    REGULARIZED_POLICY_SAMPLING_ID,
    DenseLogitPolicy,
    collect_regularized_rollouts,
    plan_regularized_rollouts,
)


ROOT = Path(__file__).resolve().parents[3]
PARENT_POLICY = (
    ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
    "generations/generation-000004/bundle/policy.ts"
)


def _trajectory_sha256(trajectories):
    payload = []
    for trajectory in trajectories:
        payload.append(
            {
                "task_id": trajectory.task_id,
                "game_id": trajectory.game_id,
                "returns": trajectory.returns,
                "terminal_reason": trajectory.terminal_reason,
                "transcript": trajectory.transcript,
                "chance_count": trajectory.chance_count,
                "player_decision_count": trajectory.player_decision_count,
                "decisions": [
                    {
                        "information_state_sha256": hashlib.sha256(
                            decision.information_state.numpy().tobytes()
                        ).hexdigest(),
                        "legal_actions": decision.legal_actions,
                        "action": decision.action,
                        "old_log_probability": decision.old_log_probability,
                        "old_value": decision.old_value,
                        "acting_player": decision.acting_player,
                        "phase": decision.phase,
                        "age": decision.age,
                        "policy_id": decision.policy_id,
                        "game_id": decision.game_id,
                        "decision_index": decision.decision_index,
                        "target_return": decision.target_return,
                        "old_legal_log_probabilities": (
                            decision.old_legal_log_probabilities
                        ),
                    }
                    for decision in trajectory.decisions
                ],
            }
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class RegularizedPgRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("seven_wonders_duel")

    def test_complete_behavior_distribution_is_recorded_at_each_decision(self):
        policy = UniformPolicy()
        trajectory = collect_game(
            self.game,
            RolloutTask(
                update=0,
                game_index=0,
                seats=(
                    PolicyAssignment(101, policy, True),
                    PolicyAssignment(101, policy, True),
                ),
            ),
            master_seed=20260714,
        )

        self.assertGreater(len(trajectory.decisions), 0)
        for decision in trajectory.decisions:
            self.assertEqual(
                len(decision.old_legal_log_probabilities),
                len(decision.legal_actions),
            )
            self.assertAlmostEqual(
                math.fsum(
                    math.exp(value) for value in decision.old_legal_log_probabilities
                ),
                1.0,
                places=12,
            )
            selected = decision.legal_actions.index(decision.action)
            self.assertEqual(
                decision.old_log_probability,
                decision.old_legal_log_probabilities[selected],
            )

    def test_fixed_sampling_lane_is_independent_of_policy_content_id(self):
        policy = UniformPolicy()

        def collect(policy_id):
            assignment = PolicyAssignment(
                policy_id,
                policy,
                True,
                sampling_id=0x5245475047000001,
            )
            return collect_game(
                self.game,
                RolloutTask(
                    update=3,
                    game_index=7,
                    seats=(assignment, assignment),
                ),
                master_seed=20260714,
            )

        first = collect(101)
        second = collect(202)

        self.assertEqual(first.transcript, second.transcript)
        self.assertEqual(first.returns, second.returns)
        self.assertEqual(
            [decision.policy_id for decision in first.decisions],
            [101] * len(first.decisions),
        )
        self.assertEqual(
            [decision.policy_id for decision in second.decisions],
            [202] * len(second.decisions),
        )

    def test_dense_logit_policy_is_a_frozen_legal_distribution(self):
        torch.manual_seed(20260714)
        model = DenseResMlp()
        policy = DenseLogitPolicy(model)
        information_state = torch.zeros(18134, dtype=torch.int16)
        legal_actions = (0, 7, 4511)

        before = policy.evaluate(information_state, legal_actions)
        with torch.no_grad():
            model.policy.bias[0] += 100.0
        after = policy.evaluate(information_state, legal_actions)

        self.assertEqual(before, after)
        self.assertEqual(len(before.probabilities), 3)
        self.assertAlmostEqual(math.fsum(before.probabilities), 1.0, places=12)
        self.assertTrue(all(probability > 0.0 for probability in before.probabilities))
        self.assertGreaterEqual(before.value, -1.0)
        self.assertLessEqual(before.value, 1.0)

    def test_rollout_plan_is_only_current_policy_self_play(self):
        tasks, games = plan_regularized_rollouts(
            update=4,
            policy_id=303,
            policy=UniformPolicy(),
            game_count=2,
        )

        self.assertEqual(
            games,
            (
                {
                    "game_id": (4 << 32),
                    "game_index": 0,
                    "matchup": "current_self_play",
                    "seat_policy_ids": [303, 303],
                    "recorded_seats": [0, 1],
                    "sampling_id": REGULARIZED_POLICY_SAMPLING_ID,
                },
                {
                    "game_id": (4 << 32) | 1,
                    "game_index": 1,
                    "matchup": "current_self_play",
                    "seat_policy_ids": [303, 303],
                    "recorded_seats": [0, 1],
                    "sampling_id": REGULARIZED_POLICY_SAMPLING_ID,
                },
            ),
        )
        self.assertEqual([task.task_id for task in tasks], [(4, 0), (4, 1)])
        for task in tasks:
            self.assertEqual(
                [assignment.policy_id for assignment in task.seats], [303, 303]
            )
            self.assertEqual(
                [assignment.record for assignment in task.seats], [True, True]
            )
            self.assertEqual(
                [assignment.sampling_id for assignment in task.seats],
                [REGULARIZED_POLICY_SAMPLING_ID] * 2,
            )

    def test_spawn_workers_one_and_eight_produce_exact_trajectories(self):
        arguments = {
            "policy_path": PARENT_POLICY,
            "update": 0,
            "policy_id": 3307946664679518717,
            "master_seed": 20260714,
            "game_count": 2,
        }

        serial = collect_regularized_rollouts(**arguments, workers=1)
        parallel = collect_regularized_rollouts(**arguments, workers=8)

        self.assertEqual(
            _trajectory_sha256(serial.trajectories),
            _trajectory_sha256(parallel.trajectories),
        )
        self.assertEqual(serial.games, parallel.games)
        self.assertEqual(serial.workers, 1)
        self.assertEqual(parallel.workers, 8)


if __name__ == "__main__":
    unittest.main()
