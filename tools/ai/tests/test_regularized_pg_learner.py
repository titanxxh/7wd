import copy
import math
import unittest

import torch

from tools.ai.neural_search.model import DenseResMlp
from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.ppo.rollout import Decision, GameTrajectory
from tools.ai.regularized_pg.learner import (
    DenseRegularizedPpoLearner,
    RegularizedPgError,
    build_regularized_training_batch,
    regularized_ppo_loss,
)


class RegularizedPgLearnerTest(unittest.TestCase):
    def assert_nested_equal(self, left, right):
        self.assertIs(type(left), type(right))
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for left_value, right_value in zip(left, right, strict=True):
                self.assert_nested_equal(left_value, right_value)
        else:
            self.assertEqual(left, right)

    def test_loss_matches_worked_ragged_legal_distribution(self):
        logits = torch.tensor(
            [
                [math.log(0.75), math.log(0.25), 37.0],
                [math.log(0.20), math.log(0.80), -12.0],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        behavior_log_probabilities = torch.tensor(
            [
                [math.log(0.50), math.log(0.50), 11.0],
                [math.log(0.25), math.log(0.75), -9.0],
            ],
            dtype=torch.float64,
        )
        losses = regularized_ppo_loss(
            legal_logits=logits,
            legal_mask=torch.tensor(
                [[True, True, False], [True, True, False]], dtype=torch.bool
            ),
            behavior_log_probabilities=behavior_log_probabilities,
            selected_offsets=torch.tensor([0, 1], dtype=torch.int64),
            advantages=torch.tensor([1.0, -0.5], dtype=torch.float64),
            values=torch.tensor([0.25, -0.5], dtype=torch.float64),
            target_returns=torch.tensor([1.0, -1.0], dtype=torch.float64),
            entropy_coefficient=0.05,
            reverse_kl_coefficient=0.025,
        )

        expected = {
            "policy": -0.3333333333333333,
            "value": 0.40625,
            "entropy": 0.5313687840784981,
            "normalized_entropy": 0.7666031096732475,
            "reverse_kl": 0.06890707129417598,
            "forward_kl": 0.07561151660063224,
            "approximate_kl": 0.04833151871046555,
            "clip_fraction": 0.5,
            "total": -0.1550540957549038,
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(
                    float(getattr(losses, name).detach()), value, places=12
                )

        losses.total.backward()
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))
        self.assertEqual(logits.grad[:, 2].tolist(), [0.0, 0.0])

    def test_loss_rejects_behavior_distribution_with_missing_mass(self):
        with self.assertRaisesRegex(
            RegularizedPgError, "behavior legal probability mass"
        ):
            regularized_ppo_loss(
                legal_logits=torch.tensor([[0.0, 0.0]], dtype=torch.float64),
                legal_mask=torch.tensor([[True, True]], dtype=torch.bool),
                behavior_log_probabilities=torch.log(
                    torch.tensor([[0.4, 0.4]], dtype=torch.float64)
                ),
                selected_offsets=torch.tensor([0], dtype=torch.int64),
                advantages=torch.tensor([1.0], dtype=torch.float64),
                values=torch.tensor([0.0], dtype=torch.float64),
                target_returns=torch.tensor([1.0], dtype=torch.float64),
                entropy_coefficient=0.01,
                reverse_kl_coefficient=0.0,
            )

    def test_loss_rejects_selected_padding_offset(self):
        with self.assertRaisesRegex(RegularizedPgError, "selected offset is not legal"):
            regularized_ppo_loss(
                legal_logits=torch.tensor([[0.0, 0.0]], dtype=torch.float64),
                legal_mask=torch.tensor([[True, False]], dtype=torch.bool),
                behavior_log_probabilities=torch.tensor(
                    [[0.0, 123.0]], dtype=torch.float64
                ),
                selected_offsets=torch.tensor([1], dtype=torch.int64),
                advantages=torch.tensor([1.0], dtype=torch.float64),
                values=torch.tensor([0.0], dtype=torch.float64),
                target_returns=torch.tensor([1.0], dtype=torch.float64),
                entropy_coefficient=0.01,
                reverse_kl_coefficient=0.0,
            )

    def test_single_legal_action_has_zero_entropy_and_full_kl(self):
        losses = regularized_ppo_loss(
            legal_logits=torch.tensor([[17.0]], dtype=torch.float64),
            legal_mask=torch.tensor([[True]], dtype=torch.bool),
            behavior_log_probabilities=torch.tensor([[0.0]], dtype=torch.float64),
            selected_offsets=torch.tensor([0], dtype=torch.int64),
            advantages=torch.tensor([0.25], dtype=torch.float64),
            values=torch.tensor([0.0], dtype=torch.float64),
            target_returns=torch.tensor([1.0], dtype=torch.float64),
            entropy_coefficient=0.1,
            reverse_kl_coefficient=0.05,
        )

        self.assertEqual(float(losses.entropy), 0.0)
        self.assertEqual(float(losses.normalized_entropy), 0.0)
        self.assertEqual(float(losses.reverse_kl), 0.0)
        self.assertEqual(float(losses.forward_kl), 0.0)

    def test_loss_rejects_nonfinite_legal_input_before_backward(self):
        with self.assertRaisesRegex(RegularizedPgError, "finite"):
            regularized_ppo_loss(
                legal_logits=torch.tensor([[float("nan"), 0.0]]),
                legal_mask=torch.tensor([[True, True]], dtype=torch.bool),
                behavior_log_probabilities=torch.log(torch.tensor([[0.5, 0.5]])),
                selected_offsets=torch.tensor([0], dtype=torch.int64),
                advantages=torch.tensor([1.0]),
                values=torch.tensor([0.0]),
                target_returns=torch.tensor([1.0]),
                entropy_coefficient=0.01,
                reverse_kl_coefficient=0.0,
            )

    def test_dense_learner_consumes_complete_ragged_behavior_snapshot(self):
        model = DenseResMlp()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        old_logs = (math.log(0.5), math.log(0.5))

        def decision(player, action, target):
            return Decision(
                information_state=torch.zeros(18134, dtype=torch.int16),
                legal_actions=(0, 1),
                action=action,
                old_log_probability=old_logs[action],
                old_value=0.0,
                acting_player=player,
                phase=9,
                age=0,
                policy_id=3307946664679518717,
                game_id=7,
                decision_index=player,
                target_return=target,
                old_legal_log_probabilities=old_logs,
            )

        trajectory = GameTrajectory(
            task_id=(0, 7),
            game_id=7,
            decisions=(decision(0, 0, 1.0), decision(1, 1, -1.0)),
            returns=(1.0, -1.0),
            terminal_reason="civilian",
            transcript=(),
            chance_count=0,
            player_decision_count=2,
        )
        before = semantic_state_sha256(model.state_dict())
        learner = DenseRegularizedPpoLearner(
            model,
            arm_id="K025",
            master_seed=20260714,
            device="cpu",
        )

        metric = learner.update((trajectory,))

        self.assertEqual(metric["update"], 1)
        self.assertEqual(metric["batch_complete_games"], 1)
        self.assertEqual(metric["batch_current_policy_decisions"], 2)
        self.assertEqual(metric["optimizer_steps"], 4)
        self.assertEqual(metric["illegal_probability_mass"], 0.0)
        self.assertTrue(
            all(math.isfinite(value) for value in metric["losses"].values())
        )
        self.assertNotEqual(semantic_state_sha256(learner.model.state_dict()), before)
        self.assertEqual(semantic_state_sha256(model.state_dict()), before)

    def test_same_information_state_cannot_change_legal_mask(self):
        old_logs = (math.log(0.5), math.log(0.5))

        def decision(legal_actions, action, index):
            return Decision(
                information_state=torch.zeros(18134, dtype=torch.int16),
                legal_actions=legal_actions,
                action=action,
                old_log_probability=old_logs[legal_actions.index(action)],
                old_value=0.0,
                acting_player=0,
                phase=9,
                age=0,
                policy_id=1,
                game_id=1,
                decision_index=index,
                target_return=1.0,
                old_legal_log_probabilities=old_logs,
            )

        trajectory = GameTrajectory(
            task_id=(0, 1),
            game_id=1,
            decisions=(decision((0, 1), 0, 0), decision((0, 2), 0, 1)),
            returns=(1.0, -1.0),
            terminal_reason="civilian",
            transcript=(),
            chance_count=0,
            player_decision_count=2,
        )

        with self.assertRaisesRegex(RegularizedPgError, "different legal actions"):
            build_regularized_training_batch((trajectory,))

    def test_update_rolls_back_model_optimizer_and_counters_after_one_step(self):
        model = DenseResMlp()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        old_logs = (math.log(0.5), math.log(0.5))

        def decision(player, action, target):
            return Decision(
                information_state=torch.zeros(18134, dtype=torch.int16),
                legal_actions=(0, 1),
                action=action,
                old_log_probability=old_logs[action],
                old_value=0.0,
                acting_player=player,
                phase=9,
                age=0,
                policy_id=1,
                game_id=2,
                decision_index=player,
                target_return=target,
                old_legal_log_probabilities=old_logs,
            )

        trajectory = GameTrajectory(
            task_id=(0, 2),
            game_id=2,
            decisions=(decision(0, 0, 1.0), decision(1, 1, -1.0)),
            returns=(1.0, -1.0),
            terminal_reason="civilian",
            transcript=(),
            chance_count=0,
            player_decision_count=2,
        )
        learner = DenseRegularizedPpoLearner(
            model,
            arm_id="C01",
            master_seed=20260714,
            device="cpu",
        )
        model_before = copy.deepcopy(learner.model.state_dict())
        optimizer_before = copy.deepcopy(learner.optimizer.state_dict())
        hook_calls = 0

        def poison_second_gradient(gradient):
            nonlocal hook_calls
            hook_calls += 1
            if hook_calls == 2:
                return torch.full_like(gradient, float("nan"))
            return gradient

        handle = learner.model.encoder.weight.register_hook(poison_second_gradient)
        try:
            with self.assertRaisesRegex(RegularizedPgError, "gradient is non-finite"):
                learner.update((trajectory,))
        finally:
            handle.remove()

        self.assertGreaterEqual(hook_calls, 2)
        self.assert_nested_equal(learner.model.state_dict(), model_before)
        self.assert_nested_equal(learner.optimizer.state_dict(), optimizer_before)
        self.assertEqual(
            (
                learner.update_index,
                learner.complete_games,
                learner.current_policy_decisions,
            ),
            (0, 0, 0),
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in learner.model.parameters())
        )


if __name__ == "__main__":
    unittest.main()
