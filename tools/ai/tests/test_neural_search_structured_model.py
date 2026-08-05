import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.structured_model import (
    ACTION_ARGUMENT_VALUE_OFFSET,
    EXPECTED_ACTION_DESCRIPTOR_SHA256,
    MATERIAL_COUNT,
    MODEL_ARCHITECTURE,
    PAYMENT_ACTION_START,
    create_action_descriptors,
    create_structured_action_policy,
    export_torchscript,
)


class StructuredActionPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.descriptors = create_action_descriptors()

    def test_descriptors_cover_game_actions_and_material_arguments(self):
        descriptors = self.descriptors
        self.assertEqual(descriptors.kind.shape, (ACTION_COUNT,))
        self.assertEqual(descriptors.arguments.shape, (ACTION_COUNT, 4))
        self.assertEqual(descriptors.argument_mask.shape, (ACTION_COUNT, 4))
        self.assertEqual(descriptors.material_indices.shape, (ACTION_COUNT, 4))
        self.assertEqual(len(descriptors.contract_sha256), 64)
        self.assertEqual(
            descriptors.contract_sha256,
            EXPECTED_ACTION_DESCRIPTOR_SHA256,
        )
        self.assertEqual(int(descriptors.material_indices[0, 0]), 0)
        self.assertEqual(int(descriptors.material_indices[18, 0]), 16)
        self.assertEqual(int(descriptors.kind[PAYMENT_ACTION_START]), 41)
        self.assertEqual(
            descriptors.arguments[PAYMENT_ACTION_START:].tolist(),
            [
                [index + ACTION_ARGUMENT_VALUE_OFFSET + 1, 0, 0, 0]
                for index in range(6)
            ],
        )
        encoded_arguments = descriptors.arguments[descriptors.argument_mask]
        self.assertEqual(int(encoded_arguments.min()), 8)
        self.assertEqual(int(encoded_arguments.max()), 108)
        self.assertTrue(
            torch.all(descriptors.material_indices[PAYMENT_ACTION_START:] == -1)
        )
        self.assertTrue(
            torch.all(
                (descriptors.material_indices < MATERIAL_COUNT)
                & (descriptors.material_indices >= -1)
            )
        )

    def test_forward_masks_illegal_actions_and_keeps_zero_value(self):
        torch.manual_seed(7)
        model = create_structured_action_policy().eval()
        information = torch.zeros((2, INFORMATION_STATE_SIZE))
        information[:, 0] = 1
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[0, [0, 18, PAYMENT_ACTION_START]] = True
        legal[1, [1, 19, PAYMENT_ACTION_START + 1]] = True
        logits, value = model(information, legal)
        self.assertEqual(logits.shape, (2, ACTION_COUNT))
        self.assertEqual(value.shape, (2,))
        self.assertTrue(torch.all(value == 0))
        self.assertTrue(torch.all(torch.isfinite(logits[legal])))
        self.assertTrue(torch.all(logits[~legal] == -1.0e9))
        self.assertEqual(
            model.descriptor_contract_sha256,
            self.descriptors.contract_sha256,
        )
        self.assertEqual(MODEL_ARCHITECTURE, "structured-action-policy-v2")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 953_606)

    def test_torchscript_round_trip_matches_eager(self):
        torch.manual_seed(11)
        model = create_structured_action_policy().eval()
        information = torch.zeros((2, INFORMATION_STATE_SIZE))
        information[:, 0] = 1
        information[:, 6] = torch.tensor([1.0, 3.0])
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[:, [0, 18, PAYMENT_ACTION_START]] = True
        eager = model(information, legal)
        with tempfile.TemporaryDirectory() as directory:
            path = export_torchscript(model, Path(directory) / "policy.ts")
            scripted = torch.jit.load(str(path))
            actual = scripted(information, legal)
        self.assertTrue(torch.equal(eager[0], actual[0]))
        self.assertTrue(torch.equal(eager[1], actual[1]))

    def test_placement_rows_are_not_treated_as_material_slots(self):
        torch.manual_seed(13)
        model = create_structured_action_policy().eval()
        information = torch.zeros((2, INFORMATION_STATE_SIZE))
        information[:, 0] = 1
        first = torch.tensor([1, 1, 2, 7, 2, 3], dtype=torch.float32)
        second = torch.tensor([1, 19, 4, 9, 3, 5], dtype=torch.float32)
        placement_offset = 138
        information[0, placement_offset : placement_offset + 6] = first
        information[0, placement_offset + 6 : placement_offset + 12] = second
        information[1, placement_offset : placement_offset + 6] = second
        information[1, placement_offset + 6 : placement_offset + 12] = first
        legal = torch.ones((2, ACTION_COUNT), dtype=torch.bool)
        logits, values = model(information, legal)
        self.assertTrue(torch.equal(logits[0], logits[1]))
        self.assertTrue(torch.equal(values[0], values[1]))

    def test_event_encoder_keeps_full_summary_beyond_recent_window(self):
        torch.manual_seed(17)
        model = create_structured_action_policy().eval()
        information = torch.zeros((2, INFORMATION_STATE_SIZE))
        information[:, 0] = 1
        event_offset = 138 + MATERIAL_COUNT * 6
        for index in range(300):
            base = event_offset + index * 14
            information[:, base] = 1
            information[:, base + 1] = index % 15 + 1
            information[:, base + 3] = index % 41 + 1
        information[1, event_offset + 13] = 7
        recent, full = model._summarize_events(information)
        self.assertTrue(torch.equal(recent[0], recent[1]))
        self.assertFalse(torch.equal(full[0], full[1]))


if __name__ == "__main__":
    unittest.main()
