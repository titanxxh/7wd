import unittest

import torch

from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.model import DenseResMlp
from tools.ai.neural_search.success_conditioning import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    FOLD_MAX_ABSOLUTE_ERROR,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    SuccessConditionedPolicy,
    SuccessConditioningError,
    fold_success_condition,
    screen_passes,
)


def summary(overall, seat_zero, seat_one):
    return {
        "summary": {
            "paired_mean_score": overall,
            "by_seat": {
                "0": {"mean_score": seat_zero},
                "1": {"mean_score": seat_one},
            },
        }
    }


class NeuralSearchSuccessConditioningTest(unittest.TestCase):
    def test_frozen_root_contract(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-success-conditioning-v1-screen", 51840, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-success-conditioning-v1-confirmation", 51968, 32),
        )

    def test_success_condition_folds_into_existing_encoder(self):
        torch.manual_seed(7)
        conditioned = SuccessConditionedPolicy(DenseResMlp())
        with torch.no_grad():
            conditioned.success_embedding.normal_(mean=0.0, std=0.01)
        information = torch.randn((2, INFORMATION_STATE_SIZE))
        legal_mask = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal_mask[:, :5] = True
        value_before = {
            key: value.clone() for key, value in conditioned.model.value.state_dict().items()
        }

        model, maximum_error, embedding_sha256 = fold_success_condition(
            conditioned, information, legal_mask
        )

        self.assertIs(model, conditioned.model)
        self.assertLessEqual(maximum_error, FOLD_MAX_ABSOLUTE_ERROR)
        self.assertEqual(len(embedding_sha256), 64)
        self.assertTrue(
            all(
                torch.equal(value, value_before[key])
                for key, value in model.value.state_dict().items()
            )
        )

    def test_condition_must_be_terminal_return(self):
        conditioned = SuccessConditionedPolicy(DenseResMlp())
        information = torch.zeros((1, INFORMATION_STATE_SIZE))
        legal_mask = torch.ones((1, ACTION_COUNT), dtype=torch.bool)
        with self.assertRaisesRegex(SuccessConditioningError, "terminal returns"):
            conditioned.conditioned_logits(
                information, legal_mask, torch.tensor([0.5])
            )

    def test_screen_is_only_a_catastrophic_floor(self):
        self.assertTrue(screen_passes(summary(0.5, 0.375, 0.625)))
        self.assertFalse(screen_passes(summary(0.46875, 0.5, 0.4375)))
        self.assertFalse(screen_passes(summary(0.5, 0.3125, 0.6875)))


if __name__ == "__main__":
    unittest.main()
