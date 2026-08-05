import math
import unittest
from unittest import mock

import numpy as np
import torch

from tools.ai.neural_search.outcome_values import OutcomeValueBatch
from tools.ai.neural_search.structured_outcome_value import FEATURE_COUNT
from tools.ai.neural_search.trajectory_td_policy import (
    FOLD_COUNT,
    FOLD_COUNTS,
    PARTITION_COUNTS,
    PARTITION_DIAGNOSTICS,
    GameUniformRowSampler,
    TrajectoryPotentialMlp,
    TrajectoryTdPolicyError,
    build_trajectory_partition,
    combined_actor_metrics,
    reproducible_development_view,
    trajectory_fold,
    trajectory_td_credit,
    value_prerequisite_gates,
    weighted_prediction_metrics,
)


class _FakeOutcome:
    def __init__(self):
        self.manifest = {
            "games": [
                {
                    "partition": "update",
                    "group_id": "g0",
                    "game_id": "game-0",
                    "row_start": 0,
                    "decisions": 2,
                    "winner_seat": 0,
                },
                {
                    "partition": "update",
                    "group_id": "g0",
                    "game_id": "game-1",
                    "row_start": 2,
                    "decisions": 3,
                    "winner_seat": 1,
                },
                {
                    "partition": "update",
                    "group_id": "g1",
                    "game_id": "game-2",
                    "row_start": 5,
                    "decisions": 4,
                    "winner_seat": 0,
                },
            ]
        }
        self.actor = np.asarray((0, 1, 0, 1, 0, 0, 0, 1, 1), dtype=np.int64)
        winners = np.asarray((0, 0, 1, 1, 1, 0, 0, 0, 0), dtype=np.int64)
        self.target = np.where(self.actor == winners, 1.0, -1.0).astype(np.float32)
        self.age = np.asarray((0, 1, 2, 3, 0, 1, 2, 3, 0), dtype=np.int64)

    def batch_rows(self, rows):
        return OutcomeValueBatch(
            self.target[rows], self.actor[rows], self.age[rows]
        )


def _fake_partition():
    folds = [trajectory_fold("g0"), trajectory_fold("g1")]
    fold_groups = tuple(folds.count(fold) for fold in range(FOLD_COUNT))
    fold_games = tuple(
        2 * int(folds[0] == fold) + int(folds[1] == fold)
        for fold in range(FOLD_COUNT)
    )
    fold_rows = tuple(
        5 * int(folds[0] == fold) + 4 * int(folds[1] == fold)
        for fold in range(FOLD_COUNT)
    )
    with (
        mock.patch.dict(
            PARTITION_COUNTS,
            {"update": {"groups": 2, "games": 3, "samples": 9}},
        ),
        mock.patch.dict(
            FOLD_COUNTS,
            {"groups": fold_groups, "games": fold_games, "rows": fold_rows},
        ),
        mock.patch.dict(
            PARTITION_DIAGNOSTICS,
            {
                "update": {
                    "mixed_winner_groups": 1,
                    "nonzero_fraction": 5.0 / 9.0,
                    "residual_rms": math.sqrt(5.0 / 9.0),
                }
            },
        ),
    ):
        return build_trajectory_partition(_FakeOutcome(), "update")


class TrajectoryTdPolicyTest(unittest.TestCase):
    def test_partition_uses_group_game_decision_weights_and_zero_sum_residual(self):
        partition = _fake_partition()
        self.assertAlmostEqual(float(partition.weights.sum()), 1.0)
        self.assertEqual(partition.diagnostics["mixed_winner_groups"], 1)
        for group in (0, 1):
            selected = partition.group_index == group
            self.assertAlmostEqual(float(partition.weights[selected].sum()), 0.5)
        expected_game_weights = (0.25, 0.25, 0.5)
        for game, expected in zip(partition.games_index, expected_game_weights):
            selected = slice(game.position_start, game.position_stop)
            self.assertAlmostEqual(float(partition.weights[selected].sum()), expected)
            actor = partition.labels.actor[selected]
            np.testing.assert_array_equal(
                partition.residual[selected],
                np.where(actor == 0, game.residual_actor0, -game.residual_actor0),
            )
        self.assertEqual(partition.games_index[0].residual_actor0, 1.0)
        self.assertEqual(partition.games_index[1].residual_actor0, -1.0)
        self.assertEqual(partition.games_index[2].residual_actor0, 0.0)

    def test_sampler_is_three_level_uniform_deterministic_and_fold_filterable(self):
        partition = _fake_partition()
        first = GameUniformRowSampler(partition, seed=7)
        second = GameUniformRowSampler(partition, seed=7)
        positions = first.sample_positions(20_000)
        np.testing.assert_array_equal(positions, second.sample_positions(20_000))
        sampled_groups = partition.group_index[positions]
        self.assertLess(abs(float(np.mean(sampled_groups)) - 0.5), 0.025)
        g0_games = partition.game_index[positions[sampled_groups == 0]]
        self.assertLess(abs(float(np.mean(g0_games)) - 0.5), 0.03)
        only_g1 = GameUniformRowSampler(
            partition, seed=7, allowed_groups=np.asarray([1])
        )
        only_positions = only_g1.sample_positions(100)
        self.assertTrue(np.all(partition.group_index[only_positions] == 1))
        with self.assertRaises(TrajectoryTdPolicyError):
            first.sample_positions(0)

    def test_potential_model_has_frozen_shape_and_zero_initialized_output(self):
        torch.manual_seed(3)
        model = TrajectoryPotentialMlp()
        features = torch.randn(4, FEATURE_COUNT)
        self.assertEqual(tuple(model(features).shape), (4,))
        self.assertTrue(torch.equal(model(features), torch.zeros(4)))
        self.assertTrue(torch.equal(model.value.weight, torch.zeros_like(model.value.weight)))
        self.assertTrue(torch.equal(model.value.bias, torch.zeros_like(model.value.bias)))
        with self.assertRaises(ValueError):
            model(torch.zeros(4, FEATURE_COUNT - 1))

    def test_weighted_value_metrics_and_prerequisite_gates(self):
        target = np.asarray((-1.0, -0.5, 0.5, 1.0))
        prediction = 0.8 * target
        metrics = weighted_prediction_metrics(
            prediction, target, np.asarray((1.0, 1.0, 1.0, 1.0))
        )
        self.assertGreater(metrics["mse_improvement"], 0.01)
        self.assertAlmostEqual(metrics["correlation"], 1.0)
        combined = {"0": metrics, "1": metrics}
        gates = value_prerequisite_gates(
            update=metrics,
            control=metrics,
            audit=metrics,
            combined_actor=combined,
            oof_exclusion_valid=True,
            integrity_valid=True,
        )
        self.assertTrue(gates["passed"])
        failed = value_prerequisite_gates(
            update=metrics,
            control={**metrics, "correlation": 0.0},
            audit=metrics,
            combined_actor=combined,
            oof_exclusion_valid=True,
            integrity_valid=True,
        )
        self.assertFalse(failed["control_correlation"])
        self.assertFalse(failed["passed"])

    def test_combined_actor_metrics_equal_weights_partitions(self):
        partition = _fake_partition()
        prediction = 0.8 * partition.residual
        combined = combined_actor_metrics(
            control_prediction=prediction,
            control=partition,
            audit_prediction=prediction,
            audit=partition,
        )
        self.assertAlmostEqual(combined["0"]["correlation"], 1.0)
        self.assertAlmostEqual(combined["1"]["correlation"], 1.0)

    def test_td_credit_respects_actor_switch_and_game_telescoping(self):
        partition = _fake_partition()
        prediction = np.asarray(
            (0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.2, -0.3, -0.4),
            dtype=np.float64,
        )
        credit = trajectory_td_credit(partition, prediction)
        self.assertLessEqual(credit.maximum_telescoping_error, 1.0e-12)
        self.assertGreater(credit.rms, 0.0)
        self.assertTrue(np.all(np.abs(credit.normalized_clipped) <= 2.0))
        for game in partition.games_index:
            selected = slice(game.position_start, game.position_stop)
            actor = partition.labels.actor[selected]
            sign = np.where(actor == 0, 1.0, -1.0)
            expected = game.residual_actor0 - sign[0] * prediction[game.position_start]
            actual = float(np.sum(sign * credit.raw[selected]))
            self.assertAlmostEqual(actual, expected)

    def test_reproducible_view_ignores_only_runtime_fields(self):
        left = {
            "repetition": 1,
            "elapsed_seconds": 1.0,
            "peak_cuda_bytes": 10,
            "prediction": "same",
        }
        right = {
            "repetition": 2,
            "elapsed_seconds": 9.0,
            "peak_cuda_bytes": 20,
            "prediction": "same",
        }
        self.assertEqual(
            reproducible_development_view(left),
            reproducible_development_view(right),
        )


if __name__ == "__main__":
    unittest.main()
