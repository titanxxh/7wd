import math
import unittest

import torch

from tools.ai.ppo.model import (
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
    MaskedPolicy,
    ModelContractError,
    SharedActorCritic,
    assert_information_mask_consistency,
    masked_distribution,
    preprocess_information_state,
)


class PpoModelTest(unittest.TestCase):
    def test_information_state_uses_fixed_signed_log1p_preprocessing(self):
        values = torch.tensor([0.0, 1.0, -2.0, 3708.0])
        expected = torch.tensor(
            [0.0, math.log(2.0), -math.log(3.0), math.log(3709.0)]
        )
        self.assertTrue(
            torch.allclose(preprocess_information_state(values), expected, atol=1e-7)
        )

    def test_shared_actor_critic_has_the_fixed_network_contract(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        self.assertEqual(INFORMATION_STATE_SIZE, 18134)
        self.assertEqual(ACTION_COUNT, 4512)
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in model.hidden],
            [(18134, 256), (256, 256)],
        )
        self.assertEqual((model.policy_head.in_features, model.policy_head.out_features), (256, 4512))
        self.assertEqual((model.value_head.in_features, model.value_head.out_features), (256, 1))

        logits, values = model(torch.zeros(2, INFORMATION_STATE_SIZE))
        self.assertEqual(logits.shape, (2, ACTION_COUNT))
        self.assertEqual(values.shape, (2,))
        self.assertTrue(torch.all(values >= -1.0))
        self.assertTrue(torch.all(values <= 1.0))

    def test_masked_distribution_has_zero_illegal_probability(self):
        logits = torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 3.0, 2.0, 1.0]])
        legal_mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True]]
        )

        distribution = masked_distribution(logits, legal_mask)

        self.assertTrue(torch.equal(distribution.probabilities[~legal_mask], torch.zeros(4)))
        self.assertLessEqual(
            torch.max(torch.abs(distribution.probabilities.sum(dim=-1) - 1.0)).item(),
            1e-6,
        )
        first_probability = 1.0 / (1.0 + math.exp(2.0))
        expected_entropy = -(
            first_probability * math.log(first_probability)
            + (1.0 - first_probability) * math.log(1.0 - first_probability)
        )
        self.assertAlmostEqual(distribution.entropy[0].item(), expected_entropy, places=6)
        self.assertTrue(torch.isneginf(distribution.log_probabilities[~legal_mask]).all())

    def test_empty_legal_mask_is_rejected(self):
        with self.assertRaisesRegex(ModelContractError, "at least one legal action"):
            masked_distribution(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))

    def test_same_information_state_cannot_have_different_masks(self):
        states = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        masks = torch.tensor([[True, False], [False, True]])
        with self.assertRaisesRegex(ModelContractError, "different legal masks"):
            assert_information_mask_consistency(states, masks)

        assert_information_mask_consistency(states, torch.tensor([[True, False], [True, False]]))

    def test_masked_policy_returns_probabilities_and_bounded_values(self):
        torch.manual_seed(20260714)
        policy = MaskedPolicy(SharedActorCritic())
        states = torch.zeros(1, INFORMATION_STATE_SIZE)
        mask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool)
        mask[0, [0, 7, 4511]] = True

        probabilities, values = policy(states, mask)

        self.assertEqual(probabilities.shape, (1, ACTION_COUNT))
        self.assertEqual(values.shape, (1,))
        self.assertEqual(torch.count_nonzero(probabilities[~mask]).item(), 0)
        self.assertAlmostEqual(probabilities.sum().item(), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
