import unittest

import numpy as np

from tools.ai.neural_search.group_centered_age_family_prior import (
    ACTIVE_FAMILY_COUNT,
    ARGMAX_RESERVE,
    TARGET_RAW_UPDATE_KL,
    add_alpha_indicators,
    age_family_natural_directions,
    centered_evaluation_view,
    confirmation_gates,
    contextual_mean_parent_kl,
    group_actor_centered_residual,
    margin_preserving_row_metrics,
    scale_age_family_directions,
)


class GroupCenteredAgeFamilyPriorTest(unittest.TestCase):
    def test_group_actor_residual_centers_every_cell(self):
        target = np.asarray([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.float64)
        actor = np.asarray([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
        group = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        weights = np.asarray([1, 3, 2, 2, 4, 1, 1, 4], dtype=np.float64)
        residual, means, error = group_actor_centered_residual(
            target=target,
            actor=actor,
            group_index=group,
            weights=weights,
            group_count=2,
        )
        cell = group * 2 + actor
        for cell_id in range(4):
            selected = cell == cell_id
            self.assertAlmostEqual(
                np.dot(weights[selected], residual[selected]), 0.0
            )
        self.assertEqual(means.shape, (4,))
        self.assertLessEqual(error, 1e-12)

    def test_age_directions_reach_fixed_raw_kl(self):
        rows = 32
        mass = np.zeros((rows, ACTIVE_FAMILY_COUNT), dtype=np.float64)
        mass[:, :2] = [0.6, 0.4]
        age = np.repeat(np.arange(4), rows // 4)
        chosen = np.tile([0, 1], rows // 2)
        residual = np.tile([1.0, -1.0], rows // 2)
        weights = np.full(rows, 1.0 / rows)
        directions, metadata = age_family_natural_directions(
            family_mass=mass,
            chosen_family=chosen,
            residual=residual,
            age=age,
            weights=weights,
        )
        delta, scale = scale_age_family_directions(
            family_mass=mass,
            age=age,
            directions=directions,
            weights=weights,
        )
        self.assertEqual(directions.shape, (4, ACTIVE_FAMILY_COUNT))
        self.assertIn("directions_sha256", metadata)
        self.assertGreater(scale["scale"], 0.0)
        self.assertAlmostEqual(
            contextual_mean_parent_kl(
                family_mass=mass,
                age=age,
                delta=delta,
                weights=weights,
            ),
            TARGET_RAW_UPDATE_KL,
            places=8,
        )

    def test_margin_transform_preserves_parent_top_and_caps_rising_family(self):
        mass = np.zeros((2, ACTIVE_FAMILY_COUNT), dtype=np.float64)
        mass[:, :2] = [[0.51, 0.49], [0.8, 0.2]]
        maximum = np.full((2, ACTIVE_FAMILY_COUNT), -100.0)
        maximum[:, :2] = [[1.0, 0.999], [2.0, 0.5]]
        delta = np.zeros((4, ACTIVE_FAMILY_COUNT), dtype=np.float64)
        delta[:, 1] = 1.0
        rows = add_alpha_indicators(
            margin_preserving_row_metrics(
                family_mass=mass,
                family_max_logit=maximum,
                chosen_family=[0, 0],
                expert_is_family_top=[True, True],
                parent_expert_log_probability=np.log([0.51, 0.8]),
                age=[0, 3],
                delta=delta,
            )
        )
        self.assertFalse(rows["argmax_family_changed"].any())
        self.assertTrue(rows["parent_correct"].all())
        self.assertTrue(rows["candidate_correct"].all())
        self.assertAlmostEqual(rows["alpha"][0], 0.001 - ARGMAX_RESERVE)
        self.assertEqual(rows["alpha"][1], 1.0)
        self.assertTrue(rows["alpha_capped"][0])
        self.assertFalse(rows["alpha_zero"].any())

    def test_confirmation_view_and_gates_require_exact_argmax(self):
        row_metrics = {
            "log_probability_delta": np.asarray([0.002, -0.002] * 32),
            "parent_nll": np.ones(64),
            "candidate_nll": np.ones(64) + 0.0001,
            "kl": np.full(64, 0.001),
            "parent_correct": np.ones(64, dtype=bool),
            "candidate_correct": np.ones(64, dtype=bool),
            "argmax_family_changed": np.zeros(64, dtype=bool),
            "alpha": np.ones(64),
        }
        row_metrics = add_alpha_indicators(row_metrics)
        residual = np.asarray([1.0, -1.0] * 32)
        actor = np.tile([0, 0, 1, 1], 16)
        age = np.tile([2, 2, 3, 3], 16)
        group = np.arange(64)
        weights = np.full(64, 1.0 / 64)
        macro = centered_evaluation_view(
            row_metrics=row_metrics,
            residual=residual,
            actor=actor,
            age=age,
            weights=weights,
            group_index=group,
            group_count=64,
        )
        micro = centered_evaluation_view(
            row_metrics=row_metrics,
            residual=residual,
            actor=actor,
            age=age,
            weights=weights,
        )
        gates = confirmation_gates(macro, micro)
        self.assertTrue(gates["passed"])
        altered = dict(macro)
        altered["argmax_family_changed_count"] = 1
        self.assertFalse(confirmation_gates(altered, micro)["passed"])


if __name__ == "__main__":
    unittest.main()
