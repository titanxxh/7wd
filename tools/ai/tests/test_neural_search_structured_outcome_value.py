import unittest
import warnings

import numpy as np

from tools.ai.neural_search.structured_outcome_value import (
    FEATURE_CONTRACT_SHA256,
    FEATURE_COUNT,
    HEADER_WIDTH,
    MATERIAL_COUNT,
    OBSERVATION_WIDTH,
    evaluation_view,
    extract_structured_features,
    feature_contract,
    fit_structured_baselines,
    view_gates,
    weighted_auc,
)
from tools.ai.probe_actor_relative_structured_value import _weighted_standardizer


class StructuredOutcomeValueTest(unittest.TestCase):
    def _observation(self, actor):
        opponent = 1 - actor
        value = np.zeros((1, OBSERVATION_WIDTH), dtype=np.float32)
        header = value[:, :HEADER_WIDTH]
        header[0, 0] = 1
        header[0, 1] = 11
        header[0, 2] = actor + 1
        header[0, 3] = 7
        header[0, 4] = actor + 5
        header[0, 5] = 1
        header[0, 6] = 2
        header[0, 7] = actor + 4
        header[0, 8] = opponent + 4
        header[0, 9] = 3 if actor == 0 else -3
        header[0, 10] = 1
        header[0, 11] = 2 if actor == 0 else -2
        header[0, 12] = 1
        header[0, 13] = 1
        coins = [0, 0]
        coins[actor] = 10
        coins[opponent] = 6
        header[0, 14:16] = coins
        astarte = [0, 0]
        astarte[actor] = 1
        astarte[opponent] = 3
        header[0, 16:18] = astarte
        header[0, 18:22] = [1, 2, 3, 1]
        self_senate = np.asarray([1, 2, 3, 4, 5, 6])
        opponent_senate = np.asarray([6, 5, 4, 3, 2, 1])
        senate = np.zeros((2, 6))
        senate[actor] = self_senate
        senate[opponent] = opponent_senate
        header[0, 22:34] = senate.reshape(-1)
        reserve = [0, 0]
        reserve[actor] = 10
        reserve[opponent] = 8
        header[0, 34:36] = reserve
        header[0, 36] = 1
        header[0, 37] = actor + 4
        header[0, 38] = 1
        header[0, 39] = 3
        header[0, 40] = 1
        header[0, 41] = 2
        placements = value[:, HEADER_WIDTH:].reshape(1, MATERIAL_COUNT, 6)
        placements[:, :, 0] = 1
        placements[:, :, 2] = 1
        placements[:, :, 4] = 1
        placements[0, 0] = [1, 1, 7, 0, actor + 2, 2]
        return value

    def test_feature_contract_has_preregistered_dimension(self):
        contract = feature_contract()
        self.assertEqual(FEATURE_COUNT, 1335)
        self.assertEqual(contract["feature_count"], 1335)
        self.assertEqual(contract["contract_sha256"], FEATURE_CONTRACT_SHA256)
        self.assertFalse(contract["event_history_included"])
        self.assertFalse(contract["terminal_header_fields_included"])

    def test_actor_relative_projection_is_seat_symmetric(self):
        left, left_starter = extract_structured_features(self._observation(0), [0], [2])
        right, right_starter = extract_structured_features(
            self._observation(1), [1], [2]
        )
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(left_starter, [1])
        np.testing.assert_array_equal(right_starter, [1])

    def test_terminal_header_fields_are_not_features(self):
        left = self._observation(0)
        right = left.copy()
        right[0, 12] = 6
        right[0, 13] = 5
        left_features, _ = extract_structured_features(left, [0], [2])
        right_features, _ = extract_structured_features(right, [0], [2])
        np.testing.assert_array_equal(left_features, right_features)

    def test_weighted_auc_uses_weighted_average_ties(self):
        self.assertEqual(weighted_auc([0, 0], [-1, 1], [1, 3]), 0.5)
        self.assertEqual(weighted_auc([-1, 1], [-1, 1], [9, 1]), 1.0)

    def test_constant_feature_standardization_has_no_divide_warning(self):
        features = np.zeros((2, FEATURE_COUNT), dtype=np.float32)
        features[1, 0] = 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mean, inverse, metadata = _weighted_standardizer(
                features, np.asarray([0.5, 0.5])
            )
        self.assertTrue(np.isfinite(mean).all())
        self.assertTrue(np.isfinite(inverse).all())
        self.assertEqual(metadata["constant_features"], FEATURE_COUNT - 1)

    def test_starter_only_prediction_cannot_beat_start_aware_baseline(self):
        target = []
        actor = []
        age = []
        starter = []
        for _ in range(4):
            for age_id in range(4):
                for actor_id in (0, 1):
                    for outcome in (-1.0, 1.0):
                        target.append(outcome)
                        actor.append(actor_id)
                        age.append(age_id)
                        starter.append(1 - actor_id)
        target = np.asarray(target)
        actor = np.asarray(actor)
        age = np.asarray(age)
        starter = np.asarray(starter)
        weights = np.full(len(target), 1.0 / len(target))
        baselines = fit_structured_baselines(target, actor, age, starter, weights)
        prediction = np.where(starter == 1, 0.2, -0.2)
        view = evaluation_view(
            prediction,
            target,
            actor,
            age,
            starter,
            weights,
            baselines,
        )
        gates = view_gates(view, audit=False)
        self.assertFalse(gates["global_auc"])
        self.assertFalse(gates["passed"])


if __name__ == "__main__":
    unittest.main()
