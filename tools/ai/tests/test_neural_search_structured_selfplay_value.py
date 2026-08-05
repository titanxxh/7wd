import unittest

import numpy as np
import torch

from tools.ai.neural_search.structured_outcome_value import FEATURE_COUNT
from tools.ai.neural_search.structured_selfplay_value import (
    StructuredSelfPlayValueError,
    _partition_span,
    calibrated_prediction,
    confirmation_gates,
    fit_public_age_scale,
    fit_structured_ridge,
    parameter_payload,
    partition_row_weights,
    predict_structured_ridge,
)


class StructuredSelfPlayValueTest(unittest.TestCase):
    def test_partition_span_keeps_both_seats_and_contiguous_rows(self):
        games = [
            {
                "pair_index": 0,
                "seat_swap": 0,
                "root_seed": 11,
                "row_start": 7,
                "decisions": 2,
            },
            {
                "pair_index": 0,
                "seat_swap": 1,
                "root_seed": 11,
                "row_start": 9,
                "decisions": 1,
            },
            {
                "pair_index": 1,
                "seat_swap": 0,
                "root_seed": 12,
                "row_start": 10,
                "decisions": 1,
            },
            {
                "pair_index": 1,
                "seat_swap": 1,
                "root_seed": 12,
                "row_start": 11,
                "decisions": 2,
            },
        ]
        span = _partition_span(
            generation=1,
            partition="update",
            games=games,
            lower_pair=0,
            upper_pair=2,
            expected_rows=6,
        )
        self.assertEqual(span.row_start, 7)
        self.assertEqual(span.rows, 6)
        self.assertEqual(len(span.games), 4)
        self.assertEqual(len(span.identity_sha256), 64)

        broken = [dict(game) for game in games]
        broken[-1]["row_start"] = 12
        with self.assertRaises(StructuredSelfPlayValueError):
            _partition_span(
                generation=1,
                partition="update",
                games=broken,
                lower_pair=0,
                upper_pair=2,
                expected_rows=6,
            )

        broken_root = [dict(game) for game in games]
        broken_root[1]["root_seed"] = 99
        with self.assertRaises(StructuredSelfPlayValueError):
            _partition_span(
                generation=1,
                partition="update",
                games=broken_root,
                lower_pair=0,
                upper_pair=2,
                expected_rows=6,
            )

    def test_partition_weights_equalize_pair_game_and_rows(self):
        games = [
            {"decisions": 1},
            {"decisions": 3},
            {"decisions": 2},
            {"decisions": 4},
        ]
        weights = partition_row_weights(games, total_pairs=2)
        self.assertAlmostEqual(weights.sum(), 1.0)
        offsets = np.cumsum([0, 1, 3, 2, 4])
        for start, stop in zip(offsets[:-1], offsets[1:]):
            self.assertAlmostEqual(weights[start:stop].sum(), 0.25)

    def test_oof_age_scale_is_unique_and_calibration_is_public_age_only(self):
        prediction = np.asarray(
            [0.5, -0.5, 0.25, -0.25] * 4, dtype=np.float32
        )
        target = np.asarray([1, -1, 1, -1] * 4, dtype=np.float32)
        age = np.repeat(np.arange(4), 4)
        weights = np.full(16, 1.0 / 16)
        scale = fit_public_age_scale(
            prediction=prediction,
            target=target,
            age=age,
            weights=weights,
        )
        np.testing.assert_array_equal(scale, np.ones(4, dtype=np.float32))
        np.testing.assert_array_equal(
            calibrated_prediction(prediction, age, scale), prediction
        )

    def test_ridge_fit_predict_and_payload_contract(self):
        features = np.zeros((16, FEATURE_COUNT), dtype=np.float32)
        target = np.asarray([1, -1] * 8, dtype=np.float32)
        features[:, 0] = target
        features[:, 1] = np.arange(16, dtype=np.float32)
        weights = np.full(16, 1.0 / 16, dtype=np.float64)
        parameters, metadata = fit_structured_ridge(
            features=features,
            target=target,
            weights=weights,
            device=torch.device("cpu"),
        )
        prediction = predict_structured_ridge(features, parameters)
        self.assertEqual(metadata["cholesky_info"], 0)
        self.assertEqual(metadata["parameter_bytes"], 16_024)
        self.assertGreater(np.mean(prediction * target), 0.0)
        payload = parameter_payload(parameters, np.ones(4, dtype=np.float32))
        self.assertEqual(len(payload), 16_040)

    @staticmethod
    def _view(*, generation_auc=0.8):
        candidate = {
            "mse": 0.7,
            "auc": generation_auc,
            "standard_deviation": 0.3,
            "actors": {
                "0": {"mse": 0.7, "auc": 0.7},
                "1": {"mse": 0.7, "auc": 0.7},
            },
            "ages": {
                "0": {"mse": 0.95, "auc": 0.55},
                "1": {"mse": 0.9, "auc": 0.6},
                "2": {"mse": 0.7, "auc": 0.7},
                "3": {"mse": 0.5, "auc": 0.8},
            },
            "starter": {
                "0": {"mse": 0.7, "auc": 0.7},
                "1": {"mse": 0.7, "auc": 0.7},
            },
        }
        simple_metrics = {
            "mse": 1.0,
            "auc": 0.5,
            "actors": {
                "0": {"mse": 1.0, "auc": 0.5},
                "1": {"mse": 1.0, "auc": 0.5},
            },
            "ages": {
                str(age): {"mse": 1.0, "auc": 0.5} for age in range(4)
            },
            "starter": {
                "0": {"mse": 1.0, "auc": 0.5},
                "1": {"mse": 1.0, "auc": 0.5},
            },
        }
        return {
            "candidate": candidate,
            "simple": {"constant": simple_metrics},
            "best_simple_mse": 1.0,
            "best_simple_auc": 0.5,
        }

    def test_confirmation_gates_cover_generation_and_pair_effect(self):
        macro = self._view()
        micro = self._view()
        generations = {str(value): self._view() for value in range(1, 5)}
        pair_gain = {"positive_pairs": 60, "bootstrap_95": [0.03, 0.2]}
        gates = confirmation_gates(
            macro=macro,
            micro=micro,
            generations=generations,
            pair_gain=pair_gain,
            integrity=True,
        )
        self.assertTrue(gates["passed"])

        generations["1"] = self._view(generation_auc=0.54)
        failed = confirmation_gates(
            macro=macro,
            micro=micro,
            generations=generations,
            pair_gain=pair_gain,
            integrity=True,
        )
        self.assertFalse(failed["generation_1_auc"])
        self.assertFalse(failed["passed"])


if __name__ == "__main__":
    unittest.main()
