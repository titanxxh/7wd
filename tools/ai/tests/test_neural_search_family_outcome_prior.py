import unittest

import numpy as np

from tools.ai.neural_search.family_outcome_prior import (
    ACTIVE_FAMILY_COUNT,
    TARGET_UPDATE_KL,
    candidate_row_metrics,
    fit_age_actor_baseline,
    group_bootstrap_interval,
    mean_parent_kl,
    natural_gradient_direction,
    outcome_residual,
    scale_to_trust_region,
)


class FamilyOutcomePriorTest(unittest.TestCase):
    def _balanced_labels(self):
        target = []
        actor = []
        age = []
        for age_id in range(4):
            for actor_id in (0, 1):
                target.extend((-1.0, 1.0))
                actor.extend((actor_id, actor_id))
                age.extend((age_id, age_id))
        target = np.asarray(target)
        actor = np.asarray(actor)
        age = np.asarray(age)
        weights = np.full(len(target), 1.0 / len(target))
        return target, actor, age, weights

    def test_age_actor_baseline_centers_each_cell(self):
        target, actor, age, weights = self._balanced_labels()
        baseline = fit_age_actor_baseline(target, actor, age, weights)
        residual = outcome_residual(target, actor, age, baseline)
        for age_id in range(4):
            for actor_id in (0, 1):
                selected = (age == age_id) & (actor == actor_id)
                self.assertAlmostEqual(
                    np.dot(weights[selected], residual[selected]), 0.0
                )

    def test_natural_gradient_and_fixed_kl_scale_are_finite(self):
        mass = np.zeros((4, ACTIVE_FAMILY_COUNT), dtype=np.float64)
        mass[:, :2] = [0.6, 0.4]
        chosen = np.asarray([0, 1, 0, 1])
        residual = np.asarray([1.0, -1.0, 1.0, -1.0])
        weights = np.full(4, 0.25)
        direction, metadata = natural_gradient_direction(
            mass, chosen, residual, weights
        )
        delta, scale = scale_to_trust_region(mass, direction, weights)
        self.assertGreater(direction[0], direction[1])
        self.assertGreater(metadata["gradient_direction_alignment"], 0.0)
        self.assertAlmostEqual(
            mean_parent_kl(mass, delta, weights), TARGET_UPDATE_KL, places=8
        )
        self.assertGreater(scale["scale"], 0.0)

    def test_candidate_family_bias_preserves_within_family_ranking(self):
        mass = np.zeros((2, ACTIVE_FAMILY_COUNT), dtype=np.float64)
        mass[:, :2] = [[0.7, 0.3], [0.4, 0.6]]
        maximum = np.full((2, ACTIVE_FAMILY_COUNT), -100.0)
        maximum[:, :2] = [[2.0, 1.0], [1.0, 2.0]]
        result = candidate_row_metrics(
            family_mass=mass,
            family_max_logit=maximum,
            chosen_family=[0, 1],
            expert_is_family_top=[True, True],
            parent_expert_log_probability=np.log([0.7, 0.6]),
            delta=np.asarray([0.1, -0.1] + [0.0] * (ACTIVE_FAMILY_COUNT - 2)),
        )
        self.assertTrue(result["parent_correct"].all())
        self.assertTrue(result["candidate_correct"].all())
        self.assertTrue(np.all(result["kl"] >= 0.0))

    def test_group_bootstrap_is_deterministic_and_uses_groups(self):
        values = np.repeat(np.linspace(-0.01, 0.02, 64), 2)
        groups = np.repeat(np.arange(64), 2)
        first = group_bootstrap_interval(values, groups, 64)
        second = group_bootstrap_interval(values, groups, 64)
        self.assertEqual(first, second)
        self.assertLess(first[0], first[1])
        self.assertGreater(first[0], 0.0)


if __name__ == "__main__":
    unittest.main()
