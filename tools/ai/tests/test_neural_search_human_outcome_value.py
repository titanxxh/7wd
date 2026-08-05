import unittest

import numpy as np
import torch

from tools.ai.neural_search.human_outcome_value import (
    evaluation_view,
    fit_simple_baselines,
    roc_auc,
    view_gates,
)
from tools.ai.neural_search.model import DenseResMlp
from tools.ai.probe_human_outcome_frozen_value import frozen_hidden


class HumanOutcomeValueTest(unittest.TestCase):
    def _balanced_arrays(self):
        target = []
        actor = []
        age = []
        for _ in range(16):
            for age_id in range(4):
                for actor_id in (0, 1):
                    for label in (-1.0, 1.0):
                        target.append(label)
                        actor.append(actor_id)
                        age.append(age_id)
        return (
            np.asarray(target),
            np.asarray(actor),
            np.asarray(age),
        )

    def test_auc_uses_average_tie_ranks(self):
        self.assertEqual(roc_auc([0.0, 0.0], [-1.0, 1.0]), 0.5)
        self.assertEqual(roc_auc([-1.0, 1.0], [-1.0, 1.0]), 1.0)

    def test_perfect_position_signal_passes_control_gates(self):
        target, actor, age = self._balanced_arrays()
        baselines = fit_simple_baselines(target, actor, age)
        view = evaluation_view(target * 0.4, target, actor, age, baselines)
        self.assertTrue(view_gates(view, audit=False)["passed"])

    def test_actor_only_signal_cannot_pass_subgroup_gates(self):
        target, actor, age = self._balanced_arrays()
        baselines = fit_simple_baselines(target, actor, age)
        prediction = np.where(actor == 0, 0.2, -0.2)
        gates = view_gates(
            evaluation_view(prediction, target, actor, age, baselines),
            audit=False,
        )
        self.assertFalse(gates["actor_0_auc"])
        self.assertFalse(gates["actor_1_auc"])
        self.assertFalse(gates["passed"])

    def test_manual_frozen_hidden_matches_model_forward(self):
        torch.manual_seed(7)
        model = DenseResMlp().eval()
        with torch.no_grad():
            model.value.weight.normal_(0.0, 0.01)
            model.value.bias.fill_(0.03)
        information = torch.randn(2, model.information_state_size)
        legal = torch.ones(2, model.action_count, dtype=torch.bool)
        with torch.inference_mode():
            hidden = frozen_hidden(model, information)
            logits, values = model(information, legal)
            self.assertTrue(torch.equal(model.policy(hidden), logits))
            self.assertTrue(
                torch.equal(
                    torch.tanh(model.value(hidden)).squeeze(-1), values
                )
            )


if __name__ == "__main__":
    unittest.main()
