import unittest

import torch

from tools.ai.probe_anchored_structured_policy import (
    DEFAULT_PROBE_RECIPE,
    AnchoredStructuredProbeRecipe,
    _residual_objective,
)
from tools.ai.probe_expert_weighted_anchored_policy import PROBE_RECIPE


class AnchoredStructuredProbeRecipeTest(unittest.TestCase):
    def test_historical_recipe_remains_balanced(self):
        self.assertEqual(DEFAULT_PROBE_RECIPE.expert_loss_weight, 0.5)
        self.assertEqual(DEFAULT_PROBE_RECIPE.preference_loss_weight, 0.5)
        self.assertEqual(
            DEFAULT_PROBE_RECIPE.contract_id,
            "rapid-v17-anchored-structured-prototype-v1",
        )

    def test_expert_weighted_recipe_is_frozen_without_cli_coefficient(self):
        self.assertEqual(PROBE_RECIPE.expert_loss_weight, 0.625)
        self.assertEqual(PROBE_RECIPE.preference_loss_weight, 0.375)
        self.assertEqual(
            PROBE_RECIPE.preference_stream,
            "rapid-v18-expert-weighted-anchored:teacher-update",
        )

    def test_objective_uses_recipe_weights_and_frozen_kl_weight(self):
        actual = _residual_objective(
            torch.tensor(2.0),
            torch.tensor(4.0),
            torch.tensor(0.5),
            PROBE_RECIPE,
        )
        self.assertEqual(float(actual), 4.75)

    def test_recipe_rejects_non_unit_or_non_positive_mixtures(self):
        with self.assertRaises(ValueError):
            AnchoredStructuredProbeRecipe("x", 0.5, 0.4, "stream", "subject")
        with self.assertRaises(ValueError):
            AnchoredStructuredProbeRecipe("x", 1.0, 0.0, "stream", "subject")


if __name__ == "__main__":
    unittest.main()
