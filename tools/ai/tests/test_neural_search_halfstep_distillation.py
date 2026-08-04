import unittest

import torch

from tools.ai.neural_search.halfstep_distillation import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_HALFSTEP_MODEL_STATE_SHA256,
    EXPECTED_PAIR_SPLIT_SHA256,
    HALFSTEP_ALPHA,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    create_halfstep_training_mix,
    interpolate_state_dict,
    reference_batch_sha256,
)
from tools.ai.neural_search.sampling import DemonstrationReference
from tools.ai.neural_search.teacher_distillation import TeacherDistillationError


class HalfstepInterpolationTest(unittest.TestCase):
    def test_interpolation_is_exactly_fixed_half_and_uses_step_nonfloats(self):
        base = {
            "weight": torch.tensor([0.0, 2.0], dtype=torch.float32),
            "counter": torch.tensor([3], dtype=torch.int64),
        }
        step = {
            "weight": torch.tensor([2.0, -2.0], dtype=torch.float32),
            "counter": torch.tensor([4], dtype=torch.int64),
        }

        result = interpolate_state_dict(base, step)

        torch.testing.assert_close(result["weight"], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(result["counter"], torch.tensor([4]))
        with self.assertRaises(TeacherDistillationError):
            interpolate_state_dict(base, step, alpha=0.25)

    def test_interpolation_rejects_state_identity_drift(self):
        with self.assertRaises(TeacherDistillationError):
            interpolate_state_dict(
                {"a": torch.tensor([1.0])},
                {"b": torch.tensor([1.0])},
            )

    def test_reference_identity_is_ordered_and_deterministic(self):
        references = (
            DemonstrationReference("group-a", "game-a", 1),
            DemonstrationReference("group-b", "game-b", 2),
        )

        first = reference_batch_sha256(references)

        self.assertEqual(first, reference_batch_sha256(references))
        self.assertNotEqual(first, reference_batch_sha256(tuple(reversed(references))))


class HalfstepContractTest(unittest.TestCase):
    def test_training_mix_freezes_one_update_and_half_interpolation(self):
        mix = create_halfstep_training_mix()

        self.assertEqual(mix["configuration"]["full_updates"], 1)
        self.assertEqual(mix["configuration"]["alpha"], HALFSTEP_ALPHA)
        self.assertEqual(
            mix["candidate"]["expected_model_state_sha256"],
            EXPECTED_HALFSTEP_MODEL_STATE_SHA256,
        )
        self.assertFalse(
            mix["candidate"]["optimizer_is_resumable_candidate_state"]
        )
        self.assertEqual(
            mix["inputs"]["pair_split_manifest_sha256"],
            EXPECTED_PAIR_SPLIT_SHA256,
        )
        self.assertEqual(
            mix["inputs"]["bga_split_manifest_sha256"],
            EXPECTED_BGA_SPLIT_SHA256,
        )

    def test_root_domains_are_fresh_and_frozen(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-one-step-halfstep-v1-screen", 52608, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-one-step-halfstep-v1-confirmation", 52736, 32),
        )


if __name__ == "__main__":
    unittest.main()
