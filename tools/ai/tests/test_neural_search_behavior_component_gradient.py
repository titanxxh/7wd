from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from tools.ai.neural_search import behavior_component_gradient as component


def _synthetic_partition(name: str = "update") -> component.ComponentPartition:
    rows = 16
    entries = rows * 2
    features = np.empty((entries, component.FEATURE_COUNT), dtype=np.float64)
    probability = np.full(entries, 0.5, dtype=np.float64)
    offsets = np.arange(0, entries + 1, 2, dtype=np.int64)
    chosen = np.empty(rows, dtype=np.int64)
    advantage = np.empty(rows, dtype=np.float64)
    generation = np.repeat(np.arange(1, 5, dtype=np.int64), 4)
    pair_key = generation * 100
    actor = np.tile([0, 1], rows // 2).astype(np.int64)
    age = np.tile([0, 1, 2, 3], rows // 4).astype(np.int64)
    early = np.tile([True, False], rows // 2)
    for row in range(rows):
        vector = np.zeros(component.FEATURE_COUNT, dtype=np.float64)
        vector[row % component.FEATURE_COUNT] = 1.0
        vector[(row + 5) % component.FEATURE_COUNT] = 0.25
        features[2 * row] = -vector
        features[2 * row + 1] = vector
        if row % 2:
            chosen[row] = 2 * row
            advantage[row] = -1.0
        else:
            chosen[row] = 2 * row + 1
            advantage[row] = 1.0
    return component.ComponentPartition(
        name=name,
        features=features,
        behavior_probability=probability,
        offsets=offsets,
        chosen_entry=chosen,
        advantage=advantage,
        weight=np.full(rows, 1.0 / rows, dtype=np.float64),
        actor=actor,
        age=age,
        early=early,
        generation=generation,
        pair_key=pair_key,
        source_rows=rows,
        source_games=8,
        zero_support_entries=0,
        identity_sha256="tiny",
    )


class BehaviorComponentGradientTest(unittest.TestCase):
    def _patch_contract(self):
        return (
            patch.dict(
                component.EXPECTED_PARTITION_COUNTS,
                {
                    "update": {
                        "pairs": 4,
                        "games": 8,
                        "rows": 16,
                        "branching": 16,
                    }
                },
            ),
            patch.dict(component.EXPECTED_DISCORDANT_ROOTS, {"update": 4}),
        )

    def test_centering_has_zero_behavior_mean_and_full_rank(self):
        data = _synthetic_partition()
        first, second = self._patch_contract()
        with first, second:
            standardized, sigma, metadata = component.behavior_centered_features(
                data
            )
        row_mean = np.add.reduceat(
            data.behavior_probability[:, None] * standardized,
            data.offsets[:-1],
            axis=0,
        )
        np.testing.assert_allclose(row_mean, 0.0, atol=1.0e-12, rtol=0.0)
        self.assertTrue(np.all(sigma > 1.0e-6))
        self.assertEqual(metadata["covariance_rank"], component.FEATURE_COUNT)

    def test_natural_gradient_and_kl_scale_improve_synthetic_outcome(self):
        data = _synthetic_partition()
        first, second = self._patch_contract()
        with first, second:
            parameters, fit = component.fit_component_direction(data)
            scale, scale_fit = component.fit_tilt_scale(
                data,
                sigma=parameters["sigma"],
                direction=parameters["direction"],
            )
            report, arrays = component.evaluate_partition(
                data,
                sigma=parameters["sigma"],
                direction=parameters["direction"],
                scale=scale,
            )
        self.assertGreater(fit["gradient_dot_direction"], 0.0)
        self.assertGreater(scale, 0.0)
        self.assertAlmostEqual(scale_fit["update_macro_kl"], component.TARGET_KL)
        self.assertGreater(report["macro"]["outcome_gain"], 0.0)
        self.assertTrue(np.all(arrays["gain"] > 0.0))

    def test_combined_bootstrap_is_pair_based_and_deterministic(self):
        data = _synthetic_partition()
        first, second = self._patch_contract()
        with first, second:
            parameters, _ = component.fit_component_direction(data)
            scale, _ = component.fit_tilt_scale(
                data,
                sigma=parameters["sigma"],
                direction=parameters["direction"],
            )
            _, arrays = component.evaluate_partition(
                data,
                sigma=parameters["sigma"],
                direction=parameters["direction"],
                scale=scale,
            )
            left = component.combine_evaluations(arrays, arrays)
            right = component.combine_evaluations(arrays, arrays)
        self.assertEqual(left, right)
        self.assertGreater(left["bootstrap_95"][0], 0.0)
        self.assertEqual(left["discordant_roots"], 8)

    def test_development_gates_keep_all_partition_and_subgroup_requirements(self):
        metric = {"outcome_gain": 0.001, "kl": 0.002}
        view = {
            "macro": metric,
            "micro": metric,
            "actors": {"0": metric, "1": metric},
            "ages": {str(value): metric for value in range(4)},
            "temperature": {"early": metric, "late": metric},
            "generations": {str(value): metric for value in range(1, 5)},
        }
        combined = {
            "macro_outcome_gain": 0.001,
            "bootstrap_95": [0.0001, 0.002],
            "positive_discordant_fraction": 0.60,
            "argmax_changed": 0.02,
            "ages": {str(value): 0.001 for value in range(4)},
            "temperature": {"early": 0.001, "late": 0.001},
        }
        gates = component.development_gates(
            view,
            view,
            combined,
            update_kl=component.TARGET_KL,
            fit_integrity=True,
            reproducible=True,
        )
        self.assertTrue(gates["passed"])
        combined["bootstrap_95"][0] = -0.0001
        gates = component.development_gates(
            view,
            view,
            combined,
            update_kl=component.TARGET_KL,
            fit_integrity=True,
            reproducible=True,
        )
        self.assertFalse(gates["pair_bootstrap"])
        self.assertFalse(gates["passed"])


if __name__ == "__main__":
    unittest.main()
