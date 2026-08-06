import hashlib
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.model import DenseResMlp, parameter_count
from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.regularized_pg import load_parent
from tools.ai.regularized_pg.experiment import compare_parent_runtime


ROOT = Path(__file__).resolve().parents[3]


class RegularizedPgExperimentTest(unittest.TestCase):
    def test_exact_raw_g4_parent_strict_loads_as_dense_resmlp(self):
        parent = load_parent(ROOT)

        self.assertIsInstance(parent.model, DenseResMlp)
        self.assertEqual(parameter_count(parent.model), 13_706_657)
        self.assertEqual(
            semantic_state_sha256(parent.model.state_dict()),
            "e4b30cf3b94a711faff32f46fb98f4694947ad57e2d31028e61962f231c54ba1",
        )
        self.assertEqual(
            hashlib.sha256(parent.policy_path.read_bytes()).hexdigest(),
            "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea",
        )
        self.assertEqual(
            parent.manifest["bundle_sha256"],
            "a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454",
        )
        self.assertEqual(
            parent.manifest["model"]["output"], "masked_policy_logits_actor_value"
        )

    @unittest.skipUnless(torch.cuda.is_available(), "formal parity requires CUDA")
    def test_parent_cpu_and_cuda_paths_meet_frozen_parity_tolerances(self):
        parent = load_parent(ROOT)
        cases = (
            (torch.zeros(18134, dtype=torch.int16), (0, 7, 4511)),
            (torch.ones(18134, dtype=torch.int16), (1, 2, 3, 4096)),
            (
                (torch.arange(18134, dtype=torch.int32) % 3 - 1).to(torch.int16),
                (11, 101, 1001, 2001, 3001, 4001),
            ),
        )

        report = compare_parent_runtime(parent, cases, cuda_device="cuda:0")

        self.assertEqual(report["case_count"], 3)
        self.assertLessEqual(
            report["scripted_cpu"]["maximum_legal_probability_error"], 1.0e-6
        )
        self.assertLessEqual(report["scripted_cpu"]["maximum_value_error"], 1.0e-6)
        self.assertEqual(report["scripted_cpu"]["argmax_mismatches"], 0)
        self.assertLessEqual(
            report["cpu_cuda"]["maximum_legal_probability_error"], 5.0e-6
        )
        self.assertLessEqual(report["cpu_cuda"]["maximum_value_error"], 1.0e-6)
        self.assertEqual(report["cpu_cuda"]["argmax_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
