import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.model import (
    DenseResMlp,
    expert_policy_loss,
    export_torchscript,
    parameter_count,
    self_play_losses,
)


class DenseResMlpTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20260803)
        self.model = DenseResMlp()
        self.information = torch.randn(3, INFORMATION_STATE_SIZE)
        self.mask = torch.zeros(3, ACTION_COUNT, dtype=torch.bool)
        self.mask[:, [3, 11, 4505]] = True

    def test_architecture_masks_logits_and_zero_initializes_value(self):
        logits, value = self.model(self.information, self.mask)

        self.assertEqual(tuple(logits.shape), (3, ACTION_COUNT))
        self.assertEqual(tuple(value.shape), (3,))
        self.assertGreater(parameter_count(self.model), 13_000_000)
        self.assertLess(parameter_count(self.model), 15_000_000)
        self.assertTrue(torch.all(logits[~self.mask] <= -1.0e8))
        self.assertTrue(torch.all(torch.isfinite(logits)))
        self.assertTrue(torch.equal(value, torch.zeros_like(value)))

    def test_expert_warm_start_has_policy_only_gradient(self):
        logits, _ = self.model(self.information, self.mask)
        loss = expert_policy_loss(
            logits, self.mask, torch.tensor([3, 11, 4505], dtype=torch.long)
        )

        loss.backward()

        self.assertIsNotNone(self.model.policy.weight.grad)
        self.assertIsNone(self.model.value.weight.grad)
        with self.assertRaisesRegex(ValueError, "not legal"):
            expert_policy_loss(
                logits.detach(),
                self.mask,
                torch.tensor([4, 11, 4505], dtype=torch.long),
            )

    def test_self_play_uses_visits_and_terminal_return(self):
        logits, value = self.model(self.information, self.mask)
        visits = torch.zeros_like(logits)
        visits[:, 3] = 0.25
        visits[:, 11] = 0.75

        losses = self_play_losses(
            logits,
            self.mask,
            value,
            visits,
            torch.tensor([1.0, -1.0, 0.0]),
        )

        self.assertTrue(torch.isfinite(losses.total))
        self.assertGreater(losses.policy.item(), 0)
        self.assertGreater(losses.value.item(), 0)

    def test_torchscript_matches_eager_and_exports_once(self):
        self.model.train()
        state = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        self.model.eval()
        eager = self.model(self.information, self.mask)
        self.model.train()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "policy.ts"
            export_torchscript(self.model, output)
            scripted = torch.jit.load(output)
            actual = scripted(self.information, self.mask)

            self.assertTrue(torch.equal(eager[0], actual[0]))
            self.assertTrue(torch.equal(eager[1], actual[1]))
            self.assertTrue(self.model.training)
            self.assertTrue(
                all(
                    torch.equal(value, self.model.state_dict()[name])
                    for name, value in state.items()
                )
            )
            with self.assertRaises(FileExistsError):
                export_torchscript(self.model, output)


if __name__ == "__main__":
    unittest.main()
