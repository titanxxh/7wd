import unittest

from tools.ai.neural_search.runtime_freeze import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_V19_SCREEN_EVALUATION_SHA256,
    EXPECTED_V19_SCREEN_REPORT_SHA256,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    RuntimeFreezeError,
    validate_runtime_contracts,
    validate_v19_screen_boundary,
)


class RuntimeFreezeTest(unittest.TestCase):
    def test_freezes_all_fresh_root_domains(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-anchored-runtime-frozen-v1-screen", 55_168, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-anchored-runtime-frozen-v1-confirmation", 55_296, 32),
        )
        self.assertEqual(
            (
                REPLICATION_EVALUATION_SET,
                REPLICATION_ROOT_START,
                REPLICATION_ROOT_COUNT,
            ),
            ("learner-anchored-runtime-frozen-v1-replication", 55_424, 64),
        )

    def test_accepts_exact_v19_closed_boundary(self):
        report = {
            "contract_id": "rapid-v19-frozen-screen-report-v1",
            "report_sha256": EXPECTED_V19_SCREEN_REPORT_SHA256,
            "verdict": "NO-GO",
            "evidence": {
                "screen_report_sha256": EXPECTED_V19_SCREEN_EVALUATION_SHA256,
                "outcome_gate": False,
                "performance_and_resources": True,
                "confirmation_read": False,
                "replication_read": False,
            },
        }
        self.assertEqual(
            validate_v19_screen_boundary(report),
            EXPECTED_V19_SCREEN_REPORT_SHA256,
        )
        report["evidence"]["confirmation_read"] = True
        with self.assertRaisesRegex(RuntimeFreezeError, "boundary"):
            validate_v19_screen_boundary(report)

    def test_runtime_contract_preserves_identity_by_architecture(self):
        candidate = {
            "ok": True,
            "policy_hash": "candidate",
            "policy_id": "17",
            "runtime_model_transform": "torch-jit-freeze-v1",
        }
        parent = {
            "ok": True,
            "policy_hash": "parent",
            "policy_id": "23",
            "runtime_model_transform": "none-v1",
        }
        validate_runtime_contracts(
            candidate=candidate,
            parent=parent,
            candidate_bundle_sha256="candidate",
            candidate_policy_id="17",
            parent_bundle_sha256="parent",
            parent_policy_id="23",
        )
        candidate["policy_id"] = "18"
        with self.assertRaisesRegex(RuntimeFreezeError, "identity"):
            validate_runtime_contracts(
                candidate=candidate,
                parent=parent,
                candidate_bundle_sha256="candidate",
                candidate_policy_id="17",
                parent_bundle_sha256="parent",
                parent_policy_id="23",
            )


if __name__ == "__main__":
    unittest.main()
