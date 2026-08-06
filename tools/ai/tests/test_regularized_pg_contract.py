import unittest

from tools.ai.regularized_pg import frozen_contract


class RegularizedPgContractTest(unittest.TestCase):
    def test_frozen_contract_changes_only_regularization_coefficients(self):
        contract = frozen_contract()

        self.assertEqual(contract["contract_id"], "regularized-pg-v1")
        self.assertEqual(contract["training_seeds"], [20260714, 20260715, 20260716])
        self.assertEqual(
            contract["root_domains"],
            {
                "learner-regularized-pg-v1-calibration": [57344, 57360],
                "learner-regularized-pg-v1-development": [57360, 57424],
            },
        )
        self.assertEqual(
            contract["budget"],
            {
                "games_per_update": 256,
                "calibration_updates": 8,
                "development_updates": 32,
                "optimizer_epochs": 4,
                "minibatch_size": 1024,
            },
        )
        self.assertEqual(
            contract["diagnostic"],
            {
                "master_seed": 6073460653904297985,
                "value_probe_games": 64,
                "worker_identity_games": 16,
                "actor_workers": 8,
                "minimum_games_per_second": 4.0,
                "maximum_worker_rss_bytes": 16 * 1024**3,
                "maximum_cuda_allocation_bytes": 4 * 1024**3,
            },
        )
        self.assertEqual(
            [
                (arm["id"], arm["entropy_coefficient"], arm["reverse_kl_coefficient"])
                for arm in contract["arms"]
            ],
            [
                ("C01", 0.01, 0.0),
                ("H05", 0.05, 0.0),
                ("H10", 0.10, 0.0),
                ("K025", 0.01, 0.025),
                ("K050", 0.01, 0.05),
                ("HK", 0.05, 0.05),
            ],
        )
        common = {
            tuple(
                sorted(
                    (key, value)
                    for key, value in arm.items()
                    if key
                    not in {
                        "id",
                        "entropy_coefficient",
                        "reverse_kl_coefficient",
                        "conditional",
                    }
                )
            )
            for arm in contract["arms"]
        }
        self.assertEqual(
            common,
            {
                (
                    ("learning_rate", 0.0003),
                    ("max_gradient_norm", 0.5),
                    ("ppo_clip", 0.2),
                    ("value_coefficient", 0.5),
                )
            },
        )
        self.assertFalse(contract["arms"][0]["conditional"])
        self.assertTrue(contract["arms"][-1]["conditional"])

    def test_frozen_contract_identifies_exact_raw_g4_parent(self):
        parent = frozen_contract()["parent"]

        self.assertEqual(parent["raw_policy_id"], 3307946664679518717)
        self.assertEqual(
            parent["model_sha256"],
            "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea",
        )
        self.assertEqual(
            parent["model_state_sha256"],
            "e4b30cf3b94a711faff32f46fb98f4694947ad57e2d31028e61962f231c54ba1",
        )
        self.assertEqual(parent["architecture"], "dense-resmlp-v1")
        self.assertEqual(parent["parameter_count"], 13_706_657)


if __name__ == "__main__":
    unittest.main()
