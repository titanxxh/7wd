import unittest
from collections import OrderedDict

import torch

from tools.ai.neural_search.residual_composition import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    ResidualCompositionError,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    compose_state_dict,
    create_residual_logical_checkpoint,
    create_residual_training_mix,
    residual_geometry,
)


class ResidualCompositionTest(unittest.TestCase):
    def _states(self):
        base = OrderedDict(
            floating=torch.tensor([1.0, 2.0]),
            counter=torch.tensor([3], dtype=torch.int64),
        )
        outcome = OrderedDict(
            floating=torch.tensor([2.0, 4.0]),
            counter=torch.tensor([3], dtype=torch.int64),
        )
        teacher = OrderedDict(
            floating=torch.tensor([1.5, 1.0]),
            counter=torch.tensor([3], dtype=torch.int64),
        )
        return base, outcome, teacher

    def test_composes_the_complete_teacher_residual_onto_outcome(self):
        base, outcome, teacher = self._states()

        result = compose_state_dict(base, outcome, teacher)

        torch.testing.assert_close(
            result["floating"], torch.tensor([2.5, 3.0]), rtol=0, atol=0
        )
        self.assertTrue(torch.equal(result["counter"], outcome["counter"]))

    def test_rejects_key_tensor_and_nonfloating_drift(self):
        base, outcome, teacher = self._states()
        missing = OrderedDict(outcome)
        missing.pop("counter")
        with self.assertRaises(ResidualCompositionError):
            compose_state_dict(base, missing, teacher)

        wrong_dtype = OrderedDict(outcome)
        wrong_dtype["floating"] = wrong_dtype["floating"].double()
        with self.assertRaises(ResidualCompositionError):
            compose_state_dict(base, wrong_dtype, teacher)

        wrong_counter = OrderedDict(teacher)
        wrong_counter["counter"] = torch.tensor([4], dtype=torch.int64)
        with self.assertRaises(ResidualCompositionError):
            compose_state_dict(base, outcome, wrong_counter)

    def test_geometry_uses_both_full_float32_directions(self):
        base, outcome, teacher = self._states()

        geometry = residual_geometry(base, outcome, teacher)

        self.assertEqual(geometry["floating_dimensions"], 2)
        self.assertAlmostEqual(geometry["outcome_residual_l2"], 5**0.5)
        self.assertAlmostEqual(geometry["teacher_residual_l2"], 1.25**0.5)
        self.assertAlmostEqual(geometry["dot_product"], -1.5)

    def test_training_mix_freezes_formula_identity_and_fresh_roots(self):
        mix = create_residual_training_mix()

        self.assertEqual(
            mix["configuration"]["formula"], "outcome + (teacher - g0)"
        )
        self.assertEqual(mix["configuration"]["updates"], 0)
        self.assertEqual(
            mix["candidate"]["expected_model_state_sha256"],
            EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
        )
        self.assertEqual(
            mix["candidate"]["expected_value_state_sha256"],
            EXPECTED_FROZEN_VALUE_STATE_SHA256,
        )
        self.assertEqual(
            mix["root_domains"][SCREEN_EVALUATION_SET],
            [SCREEN_ROOT_START, SCREEN_ROOT_START + SCREEN_ROOT_COUNT],
        )
        self.assertEqual(
            mix["root_domains"][CONFIRMATION_EVALUATION_SET],
            [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        )
        checkpoint = create_residual_logical_checkpoint(mix["manifest_sha256"])
        self.assertEqual(
            checkpoint["model_state_sha256"],
            EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
        )
        self.assertIsNone(checkpoint["optimizer"])
        self.assertFalse(checkpoint["resumable"])


if __name__ == "__main__":
    unittest.main()
