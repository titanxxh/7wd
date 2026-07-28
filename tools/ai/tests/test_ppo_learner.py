import copy
import math
import unittest

import torch

from tools.ai.ppo.learner import (
    LearnerError,
    PpoLearner,
    build_training_batch,
    minibatch_indices,
    ppo_loss,
    standardize_advantages,
)
from tools.ai.ppo.model import SharedActorCritic
from tools.ai.ppo.rollout import Decision, GameTrajectory


def make_decision(index, target_return=None):
    information_state = torch.zeros(18134, dtype=torch.int16)
    information_state[0] = index
    acting_player = index % 2
    return Decision(
        information_state=information_state,
        legal_actions=(0, 1),
        action=index % 2,
        old_log_probability=math.log(0.5),
        old_value=0.0,
        acting_player=acting_player,
        phase=6,
        age=1,
        policy_id=100,
        game_id=index // 2,
        decision_index=index,
        target_return=(1.0 if acting_player == 0 else -1.0)
        if target_return is None
        else target_return,
    )


def make_trajectory(game_index, decisions):
    return GameTrajectory(
        task_id=(0, game_index),
        game_id=game_index,
        decisions=tuple(decisions),
        returns=(1.0, -1.0),
        terminal_reason="civilian",
        transcript=(("chance", 0), ("player0", 0)),
        chance_count=1,
        player_decision_count=len(decisions),
    )


def assert_nested_equal(test_case, left, right):
    if isinstance(left, torch.Tensor):
        test_case.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test_case.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_nested_equal(test_case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test_case.assertEqual(len(left), len(right))
        for left_item, right_item in zip(left, right):
            assert_nested_equal(test_case, left_item, right_item)
    else:
        test_case.assertEqual(left, right)


class PpoLearnerTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_advantages_are_standardized_with_population_variance(self):
        advantages = standardize_advantages(torch.tensor([-2.0, 0.0, 2.0]))
        self.assertAlmostEqual(advantages.mean().item(), 0.0, places=7)
        self.assertAlmostEqual(advantages.std(unbiased=False).item(), 1.0, places=6)
        self.assertTrue(torch.equal(standardize_advantages(torch.tensor([4.0])), torch.zeros(1)))

    def test_ppo_loss_uses_clipped_surrogate_value_and_legal_entropy(self):
        result = ppo_loss(
            new_log_probabilities=torch.log(torch.tensor([2.0, 0.5])),
            old_log_probabilities=torch.zeros(2),
            advantages=torch.tensor([1.0, -1.0]),
            values=torch.zeros(2),
            target_returns=torch.tensor([1.0, -1.0]),
            entropy=torch.full((2,), 0.5),
        )
        self.assertAlmostEqual(result.policy.item(), -0.2, places=6)
        self.assertAlmostEqual(result.value.item(), 1.0, places=6)
        self.assertAlmostEqual(result.entropy.item(), 0.5, places=6)
        self.assertAlmostEqual(result.total.item(), 0.295, places=6)
        self.assertAlmostEqual(result.clip_fraction.item(), 1.0, places=6)

    def test_minibatches_are_deterministic_and_keep_the_tail(self):
        first = minibatch_indices(8, 3, 20260714)
        second = minibatch_indices(8, 3, 20260714)
        self.assertEqual(first, second)
        self.assertEqual([len(indices) for indices in first], [3, 3, 2])
        self.assertEqual(sorted(index for indices in first for index in indices), list(range(8)))

    def test_batch_is_sorted_by_task_and_checks_information_mask_consistency(self):
        later = make_trajectory(1, [make_decision(2), make_decision(3)])
        earlier = make_trajectory(0, [make_decision(0), make_decision(1)])
        batch = build_training_batch((later, earlier))
        self.assertEqual([decision.game_id for decision in batch.decisions], [0, 0, 1, 1])

        conflicting = copy.deepcopy(make_decision(0))
        conflicting = Decision(
            **{
                **conflicting.__dict__,
                "legal_actions": (1,),
                "action": 1,
                "game_id": 2,
            }
        )
        with self.assertRaisesRegex(LearnerError, "different legal masks"):
            build_training_batch((earlier, make_trajectory(2, [conflicting])))

    def test_update_is_deterministic_and_runs_four_optimizer_epochs(self):
        trajectories = (
            make_trajectory(0, [make_decision(0), make_decision(1)]),
            make_trajectory(1, [make_decision(2), make_decision(3)]),
        )
        torch.manual_seed(20260714)
        first = PpoLearner(SharedActorCritic())
        torch.manual_seed(20260714)
        second = PpoLearner(SharedActorCritic())

        first_metrics = first.update(trajectories)
        second_metrics = second.update(tuple(reversed(trajectories)))

        self.assertEqual(first_metrics["optimizer_steps"], 4)
        self.assertEqual(first_metrics["update"], 1)
        self.assertEqual(first_metrics["complete_games"], 2)
        self.assertEqual(first_metrics["current_policy_decisions"], 4)
        self.assertEqual(first_metrics["illegal_probability_mass"], 0.0)
        self.assertEqual(first_metrics["value_return_mse"], 1.0)
        self.assertTrue(all(math.isfinite(value) for value in first_metrics["losses"].values()))
        self.assertEqual(first_metrics["losses"], second_metrics["losses"])
        for first_parameter, second_parameter in zip(
            first.model.parameters(), second.model.parameters()
        ):
            self.assertTrue(torch.equal(first_parameter, second_parameter))
        gradient_norm = torch.sqrt(
            sum(
                torch.sum(parameter.grad**2)
                for parameter in first.model.parameters()
                if parameter.grad is not None
            )
        )
        self.assertLessEqual(gradient_norm.item(), 0.500001)

    def test_update_accepts_single_optimizer_epoch_for_streaming(self):
        trajectories = (
            make_trajectory(0, [make_decision(0), make_decision(1)]),
            make_trajectory(1, [make_decision(2), make_decision(3)]),
        )
        torch.manual_seed(20260714)
        learner = PpoLearner(SharedActorCritic())
        with torch.no_grad():
            learner.model.value_head.weight.zero_()
            learner.model.value_head.bias.zero_()

        metrics = learner.update(
            trajectories, value_only=True, optimizer_epochs=1
        )

        self.assertEqual(metrics["optimizer_steps"], 1)
        self.assertEqual(learner.update_index, 1)
        for invalid in (0, -1, 1.5, "1"):
            with self.assertRaises(LearnerError):
                learner.update(
                    trajectories, value_only=True, optimizer_epochs=invalid
                )
        self.assertEqual(learner.update_index, 1)

    def test_value_only_update_keeps_policy_weights_exact(self):
        trajectories = (
            make_trajectory(0, [make_decision(0), make_decision(1)]),
            make_trajectory(1, [make_decision(2), make_decision(3)]),
        )
        torch.manual_seed(20260714)
        learner = PpoLearner(SharedActorCritic())
        with torch.no_grad():
            learner.model.value_head.weight.zero_()
            learner.model.value_head.bias.zero_()
        policy_before = {
            name: value.detach().clone()
            for name, value in learner.model.state_dict().items()
            if not name.startswith("value_head.")
        }
        value_before = {
            name: value.detach().clone()
            for name, value in learner.model.value_head.state_dict().items()
        }

        metrics = learner.update(trajectories, value_only=True)

        self.assertEqual(metrics["objective"], "value_only")
        self.assertEqual(metrics["trainable_parameters"], 257)
        for name, value in learner.model.state_dict().items():
            if name in policy_before:
                self.assertTrue(torch.equal(value, policy_before[name]))
        self.assertTrue(
            any(
                not torch.equal(value, value_before[name])
                for name, value in learner.model.value_head.state_dict().items()
            )
        )
        self.assertTrue(
            all(parameter.requires_grad for parameter in learner.model.parameters())
        )

    def test_invalid_update_leaves_model_optimizer_and_counters_unchanged(self):
        learner = PpoLearner(SharedActorCritic())
        valid = (
            make_trajectory(0, [make_decision(0), make_decision(1)]),
        )
        learner.update(valid)
        model_before = [parameter.detach().clone() for parameter in learner.model.parameters()]
        optimizer_before = copy.deepcopy(learner.optimizer.state_dict())
        counters_before = (
            learner.update_index,
            learner.complete_games,
            learner.current_policy_decisions,
        )
        invalid = make_decision(2, target_return=float("nan"))

        with self.assertRaisesRegex(LearnerError, "finite"):
            learner.update((make_trajectory(1, [invalid]),))

        for before, after in zip(model_before, learner.model.parameters()):
            self.assertTrue(torch.equal(before, after))
        assert_nested_equal(self, optimizer_before, learner.optimizer.state_dict())
        self.assertEqual(
            counters_before,
            (
                learner.update_index,
                learner.complete_games,
                learner.current_policy_decisions,
            ),
        )



if __name__ == "__main__":
    unittest.main()
