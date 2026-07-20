import math
import unittest

import numpy as np
import pyspiel
import torch

from tools.ai.deep_cfr.solver import (
    DeepCfrConfig,
    DeepCfrSolver,
    KUHN_SEEDS,
    Reservoir,
    masked_mse,
    masked_softmax,
    masked_strategy_mse,
    run_kuhn_smoke,
)
from tools.ai.ppo.model import preprocess_information_state as ppo_preprocess


class DeepCfrTest(unittest.TestCase):
    def test_reservoir_replacement_and_sampling_are_replayable(self):
        reservoir = Reservoir(3, np.random.default_rng(11))

        for value in range(8):
            reservoir.append(value)

        self.assertEqual(reservoir.items, (4, 1, 2))
        self.assertEqual(reservoir.sample(2), (2, 1))

    def test_masked_softmax_assigns_no_mass_to_illegal_actions(self):
        probabilities = masked_softmax(
            torch.tensor([[0.0, 1.0, 2.0, 3.0]]),
            torch.tensor([[True, False, True, False]]),
        )

        first = 1.0 / (1.0 + math.exp(2.0))
        self.assertTrue(
            torch.allclose(
                probabilities,
                torch.tensor([[first, 0.0, 1.0 - first, 0.0]]),
                atol=1e-7,
            )
        )

    def test_solver_reuses_the_ppo_information_preprocessing(self):
        from tools.ai.deep_cfr.solver import preprocess_information_state

        self.assertIs(preprocess_information_state, ppo_preprocess)

    def test_masked_mse_ignores_illegal_targets_and_weights_iterations(self):
        loss = masked_mse(
            torch.tensor([[1.0, 100.0, 3.0, -100.0]]),
            torch.tensor([[0.0, -100.0, 5.0, 100.0]]),
            torch.tensor([[True, False, True, False]]),
            torch.tensor([2.0]),
        )

        self.assertEqual(loss.item(), 5.0)

    def test_strategy_loss_applies_masked_softmax_before_mse(self):
        loss = masked_strategy_mse(
            torch.tensor([[0.0, 100.0, math.log(3.0), -100.0]]),
            torch.tensor([[0.25, 0.0, 0.75, 0.0]]),
            torch.tensor([[True, False, True, False]]),
            torch.tensor([1.0]),
        )

        self.assertLessEqual(loss.item(), 1e-14)

    def test_kuhn_solver_produces_a_complete_native_policy(self):
        solver = DeepCfrSolver(
            pyspiel.load_game("kuhn_poker"),
            DeepCfrConfig(
                iterations=2,
                traversals=8,
                advantage_train_steps=4,
                strategy_train_steps=4,
                advantage_batch_size=None,
                strategy_batch_size=None,
                advantage_capacity=256,
                strategy_capacity=256,
                torch_threads=1,
            ),
            seed=11,
        )

        solver.solve()
        mapping = solver.policy_mapping()
        metrics = solver.exact_metrics()

        for reservoir in (
            *solver.advantage_reservoirs,
            solver.strategy_reservoir,
        ):
            for sample in reservoir.items:
                self.assertTrue(
                    np.all(sample.target[~sample.legal_mask] == 0.0)
                )
        self.assertEqual(len(mapping), 12)
        self.assertTrue(
            all(
                abs(sum(probability for _, probability in actions) - 1.0)
                <= 1e-6
                for actions in mapping.values()
            )
        )
        self.assertAlmostEqual(
            metrics.nash_conv, 2.0 * metrics.exploitability, places=12
        )

    def test_solver_algorithm_metrics_are_replayable(self):
        config = DeepCfrConfig(
            iterations=2,
            traversals=8,
            advantage_train_steps=4,
            strategy_train_steps=4,
            advantage_batch_size=None,
            strategy_batch_size=None,
            advantage_capacity=256,
            strategy_capacity=256,
            torch_threads=1,
        )
        first = DeepCfrSolver(
            pyspiel.load_game("kuhn_poker"), config, seed=11
        ).solve()
        second = DeepCfrSolver(
            pyspiel.load_game("kuhn_poker"), config, seed=11
        ).solve()

        self.assertEqual(first.training_metrics(), second.training_metrics())
        self.assertEqual(first.training_metrics()["completed_traversals"], 32)
        self.assertRegex(
            first.training_metrics()["sample_sequence_sha256"],
            r"^[0-9a-f]{64}$",
        )
        small_batches = first.policy_mapping(batch_size=3)
        large_batches = first.policy_mapping(batch_size=64)
        self.assertEqual(small_batches.keys(), large_batches.keys())
        for key in small_batches:
            self.assertEqual(
                [action for action, _ in small_batches[key]],
                [action for action, _ in large_batches[key]],
            )
            np.testing.assert_allclose(
                [probability for _, probability in small_batches[key]],
                [probability for _, probability in large_batches[key]],
                rtol=0.0,
                atol=1e-6,
            )

    def test_sparse_player_without_samples_keeps_previous_advantage_network(self):
        solver = DeepCfrSolver(
            pyspiel.load_game(
                "seven_wonders_duel_subgame",
                {"fixture": "private_conspiracy"},
            ),
            DeepCfrConfig(
                iterations=1,
                traversals=1,
                advantage_train_steps=1,
                strategy_train_steps=1,
                advantage_batch_size=None,
                strategy_batch_size=None,
                advantage_capacity=256,
                strategy_capacity=256,
                torch_threads=1,
            ),
            seed=23,
        ).solve()

        metrics = solver.training_metrics()
        self.assertEqual(metrics["advantage"][1]["seen"], 0)
        self.assertEqual(metrics["advantage"][1]["losses"], [None])

    def test_kuhn_smoke_meets_the_five_seed_exploitability_gate(self):
        result = run_kuhn_smoke()

        self.assertEqual(
            tuple(seed for seed, _ in result.metrics), KUHN_SEEDS
        )
        self.assertLessEqual(result.median_exploitability, 0.02)
        for _, metrics in result.metrics:
            self.assertAlmostEqual(
                metrics.nash_conv, 2.0 * metrics.exploitability, places=12
            )


if __name__ == "__main__":
    unittest.main()
