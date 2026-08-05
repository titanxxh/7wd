from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools.ai.neural_search import antithetic_ranked_value as ranked


def _tiny_partition() -> ranked.RankedPartition:
    pairs = 4
    decisions = 8
    rows = pairs * 2 * decisions
    features = np.zeros((rows, 2), dtype=np.float32)
    target = np.empty(rows, dtype=np.float32)
    actor = np.empty(rows, dtype=np.int64)
    age = np.empty(rows, dtype=np.int64)
    starter = np.zeros(rows, dtype=np.int64)
    generation = np.empty(rows, dtype=np.int64)
    pair_index = np.zeros(rows, dtype=np.int64)
    pair_key = np.empty(rows, dtype=np.int64)
    seat_swap = np.empty(rows, dtype=np.int8)
    games = []
    cursor = 0
    for generation_id in range(1, 5):
        key = generation_id * 100
        for seat in (0, 1):
            returns = (1, -1) if seat == 0 else (-1, 1)
            game_actor = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])
            game_age = np.asarray([0, 1, 2, 3, 0, 1, 2, 3])
            game_target = np.asarray(returns, dtype=np.float32)[game_actor]
            selected = slice(cursor, cursor + decisions)
            actor[selected] = game_actor
            age[selected] = game_age
            target[selected] = game_target
            features[selected, 0] = game_target
            features[selected, 1] = generation_id
            generation[selected] = generation_id
            pair_key[selected] = key
            seat_swap[selected] = seat
            games.append(
                ranked.RankedGame(
                    generation_id,
                    0,
                    key,
                    seat,
                    cursor,
                    decisions,
                    returns,
                )
            )
            cursor += decisions
    weights = np.full(rows, 1.0 / rows, dtype=np.float64)
    return ranked.RankedPartition(
        "tiny",
        features,
        target,
        actor,
        age,
        starter,
        generation,
        pair_index,
        pair_key,
        seat_swap,
        weights,
        tuple(games),
        "tiny-identity",
    )


class AntitheticRankedValueTest(unittest.TestCase):
    def test_trajectory_phase_is_deterministic_and_bounded(self):
        np.testing.assert_array_equal(ranked.trajectory_phase(1), [0])
        np.testing.assert_array_equal(ranked.trajectory_phase(4), [0, 1, 2, 3])
        np.testing.assert_array_equal(ranked.trajectory_phase(5), [0, 0, 1, 2, 3])
        with self.assertRaises(ranked.AntitheticRankedValueError):
            ranked.trajectory_phase(0)

    def test_contrasts_orient_winner_minus_loser(self):
        data = _tiny_partition()
        with (
            patch.dict(
                ranked.EXPECTED_PARTITION_COUNTS,
                {"tiny": {"pairs": 4, "games": 8, "rows": 64}},
            ),
            patch.dict(ranked.EXPECTED_DISCORDANT_ROOTS, {"tiny": 4}),
            patch.dict(ranked.EXPECTED_CONTRASTS, {"tiny": 32}),
        ):
            strata = ranked.build_contrast_strata(data)
        self.assertEqual(len(strata), 32)
        difference = ranked.contrast_differences(data.features, strata)
        np.testing.assert_array_equal(difference[:, 0], np.full(32, 2.0))
        weight = ranked.contrast_weights(strata)
        self.assertAlmostEqual(float(weight.sum()), 1.0)
        for generation in range(1, 5):
            selected = np.asarray(
                [item.generation == generation for item in strata], dtype=np.bool_
            )
            self.assertAlmostEqual(float(weight[selected].sum()), 0.25)

    def test_newton_rank_fit_learns_positive_margin(self):
        difference = np.asarray(
            [[2.0, 0.0], [1.0, 0.5], [1.5, -0.5]], dtype=np.float32
        )
        weight = np.full(3, 1.0 / 3.0, dtype=np.float64)
        parameter, metadata = ranked.fit_rank_newton(
            difference, weight, torch.device("cpu")
        )
        self.assertGreater(parameter[0], 0.0)
        self.assertTrue(np.all(difference @ parameter > 0.0))
        self.assertLess(metadata["steps"][-1]["objective"], np.log(2.0))
        self.assertEqual(len(metadata["steps"]), ranked.NEWTON_STEPS)

    def test_partition_evaluation_reports_pair_and_subgroup_views(self):
        data = _tiny_partition()
        with (
            patch.dict(
                ranked.EXPECTED_PARTITION_COUNTS,
                {"tiny": {"pairs": 4, "games": 8, "rows": 64}},
            ),
            patch.dict(ranked.EXPECTED_DISCORDANT_ROOTS, {"tiny": 4}),
            patch.dict(ranked.EXPECTED_CONTRASTS, {"tiny": 32}),
        ):
            strata = ranked.build_contrast_strata(data)
        report, arrays = ranked.evaluate_ranked_partition(
            data,
            strata,
            data.target * 0.5,
            np.zeros(len(data.target), dtype=np.float32),
        )
        self.assertEqual(report["counts"]["discordant_pairs"], 4)
        self.assertEqual(report["rank"]["candidate"]["strict_accuracy"], 1.0)
        self.assertEqual(report["rank"]["baseline"]["tie_fraction"], 1.0)
        self.assertEqual(report["trajectory"]["candidate"]["strict_accuracy"], 1.0)
        self.assertEqual(report["generations"]["1"]["roots"], 1)
        self.assertEqual(len(arrays["pair_loss_gain"]), 4)
        combined, interval = ranked.combine_ranked_evaluations(arrays, arrays)
        self.assertEqual(
            combined["raw_value"]["pair_macro"]["candidate"]["auc"], 1.0
        )
        self.assertGreater(interval[0], 0.0)

    def test_development_gates_enforce_bootstrap_and_generation_support(self):
        rank_view = {
            "candidate": {
                "samples": 100,
                "strict_accuracy": 0.62,
                "logistic_loss": 0.60,
            },
            "baseline": {
                "samples": 100,
                "strict_accuracy": 0.58,
                "logistic_loss": 0.65,
            },
        }
        partition = {
            "rank": rank_view,
            "trajectory": {
                "candidate": {"strict_accuracy": 0.60},
                "baseline": {"strict_accuracy": 0.55},
            },
            "actors": {"0": rank_view, "1": rank_view},
            "ages": {"0": rank_view, "1": rank_view, "late_2_3": rank_view},
            "generations": {
                str(value): {**rank_view, "roots": 5} for value in range(1, 5)
            },
            "raw_value": {
                name: {
                    "candidate": {"mse": 0.90, "auc": 0.65, "standard_deviation": 0.30},
                    "baseline": {"mse": 0.91, "auc": 0.64, "standard_deviation": 0.25},
                }
                for name in ("pair_macro", "decision_micro")
            },
        }
        combined = {
            "rank": rank_view,
            "actors": {"0": rank_view, "1": rank_view},
            "ages": {"0": rank_view, "1": rank_view, "late_2_3": rank_view},
            "raw_value": {
                "pair_macro": {
                    "candidate": {"standard_deviation": 0.30},
                    "baseline": {"standard_deviation": 0.25},
                }
            },
            "pair_loss_gain": {"bootstrap_95": [0.01, 0.03]},
        }
        gates = ranked.development_gates(
            partition,
            partition,
            combined,
            age_scale=[0.1, 0.2, 0.3, 0.0],
            reproducible=True,
            integrity=True,
        )
        self.assertTrue(gates["passed"])
        partition["generations"]["4"]["roots"] = 4
        gates = ranked.development_gates(
            partition,
            partition,
            combined,
            age_scale=[0.1, 0.2, 0.3, 0.0],
            reproducible=True,
            integrity=True,
        )
        self.assertFalse(gates["generation_cells_supported"])
        self.assertFalse(gates["passed"])

    def test_reproducible_view_excludes_only_runtime_fields(self):
        report = {
            "repetition": 1,
            "progress_events": [{"elapsed_seconds": 0.5}],
            "elapsed_seconds": 4.0,
            "peak_cuda_bytes": 100,
            "parameter_sha256": "kept",
        }
        self.assertEqual(
            ranked.reproducible_view(report), {"parameter_sha256": "kept"}
        )


if __name__ == "__main__":
    unittest.main()
