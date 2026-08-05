import copy
import unittest

import torch

from tools.ai.neural_search.anchored_structured import (
    MAX_RESIDUAL_SCALE,
    MODEL_ARCHITECTURE,
    AnchoredStructuredPolicy,
)
from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.model import DenseResMlp
from tools.ai.neural_search.structured_model import create_structured_action_policy


class AnchoredStructuredPolicyTest(unittest.TestCase):
    def _fixture(self):
        torch.manual_seed(19)
        parent = DenseResMlp().eval()
        residual = create_structured_action_policy().eval()
        model = AnchoredStructuredPolicy(parent, residual).eval()
        information = torch.zeros((2, INFORMATION_STATE_SIZE))
        information[:, 0] = 1
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[0, [0, 18, 4506]] = True
        legal[1, [1, 19, 4507]] = True
        return model, information, legal

    def test_zero_residual_is_bit_exact_parent_and_parent_is_frozen(self):
        model, information, legal = self._fixture()
        parent = model.parent(information, legal)
        actual = model(information, legal)
        self.assertTrue(torch.equal(parent[0], actual[0]))
        self.assertTrue(torch.equal(parent[1], actual[1]))
        self.assertTrue(torch.all(actual[0][~legal] == -1.0e9))
        self.assertTrue(all(not p.requires_grad for p in model.parent.parameters()))
        self.assertEqual(float(model.residual_scale().detach()), 0.0)
        self.assertEqual(MAX_RESIDUAL_SCALE, 0.25)
        self.assertEqual(MODEL_ARCHITECTURE, "anchored-structured-residual-v1")

    def test_zero_scale_opens_one_gradient_gate_before_residual(self):
        model, information, legal = self._fixture()
        logits, _ = model(information, legal)
        logits[legal].sum().backward()
        self.assertNotEqual(float(model.raw_residual_scale.grad), 0.0)
        self.assertTrue(
            all(
                parameter.grad is None
                or int(torch.count_nonzero(parameter.grad)) == 0
                for parameter in model.residual.parameters()
            )
        )

        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.raw_residual_scale.fill_(0.1)
        logits, _ = model(information, legal)
        logits[legal].sum().backward()
        self.assertTrue(
            any(
                parameter.grad is not None
                and int(torch.count_nonzero(parameter.grad)) > 0
                for parameter in model.residual.parameters()
            )
        )

    def test_torchscript_matches_eager(self):
        model, information, legal = self._fixture()
        with torch.no_grad():
            model.raw_residual_scale.fill_(0.2)
        eager = model(information, legal)
        scripted = torch.jit.script(copy.deepcopy(model))
        actual = scripted(information, legal)
        self.assertTrue(torch.equal(eager[0], actual[0]))
        self.assertTrue(torch.equal(eager[1], actual[1]))


if __name__ == "__main__":
    unittest.main()
