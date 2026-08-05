import unittest

from tools.ai.neural_search.current_parent_on_policy_value import stage_a_gates


class CurrentParentOnPolicyValueTest(unittest.TestCase):
    @staticmethod
    def _view():
        candidate = {
            "mse": 0.8,
            "auc": 0.7,
            "standard_deviation": 0.3,
            "actors": {
                "0": {"mse": 0.8, "auc": 0.65},
                "1": {"mse": 0.8, "auc": 0.65},
            },
            "ages": {
                "0": {"mse": 0.98, "auc": 0.52},
                "1": {"mse": 0.95, "auc": 0.55},
                "2": {"mse": 0.85, "auc": 0.6},
                "3": {"mse": 0.7, "auc": 0.7},
            },
        }
        simple = {
            "mse": 1.0,
            "auc": 0.5,
            "actors": {
                "0": {"mse": 1.0, "auc": 0.5},
                "1": {"mse": 1.0, "auc": 0.5},
            },
            "ages": {
                str(age): {"mse": 1.0, "auc": 0.5} for age in range(4)
            },
        }
        return {
            "candidate": candidate,
            "simple": {"constant": simple},
            "best_simple_mse": 1.0,
            "best_simple_auc": 0.5,
        }

    def test_stage_a_gates_cover_fast_pair_screen(self):
        view = self._view()
        pair_gain = {"positive_pairs": 10, "mean_gain": 0.04}
        gates = stage_a_gates(
            macro=view, micro=view, pair_gain=pair_gain, integrity=True
        )
        self.assertTrue(gates["passed"])
        pair_gain["positive_pairs"] = 9
        failed = stage_a_gates(
            macro=view, micro=view, pair_gain=pair_gain, integrity=True
        )
        self.assertFalse(failed["positive_pairs"])
        self.assertFalse(failed["passed"])


if __name__ == "__main__":
    unittest.main()
