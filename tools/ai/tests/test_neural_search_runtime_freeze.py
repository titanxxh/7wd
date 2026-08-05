import copy
import unittest

from tools.ai.neural_search.runtime_freeze import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_BENCHMARK_REPORT_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_CANDIDATE_POLICY_SHA256,
    EXPECTED_FORMAL_REPORT_SHA256,
    EXPECTED_FORMAL_SOURCE_COMMIT,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_POLICY_ID,
    EXPECTED_PARITY_REPORT_SHA256,
    EXPECTED_RUNNER_REPORT_SHA256,
    EXPECTED_RUNNER_SHA256,
    EXPECTED_RUNTIME_LOCK_SHA256,
    EXPECTED_V19_SCREEN_EVALUATION_SHA256,
    EXPECTED_V19_SCREEN_REPORT_SHA256,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    RuntimeFreezeError,
    STRENGTH_ROOT_DOMAINS,
    validate_formal_evidence,
    validate_runtime_contracts,
    validate_v19_screen_boundary,
)


class RuntimeFreezeTest(unittest.TestCase):
    def _formal_evidence(self):
        parity = {
            "report_sha256": EXPECTED_PARITY_REPORT_SHA256,
            "runtime_model_transform": "torch-jit-freeze-v1",
            "states": 8192,
            "logits_bit_exact": True,
            "value_bit_exact": True,
            "argmax_exact": True,
            "illegal_mask_exact": True,
            "maximum_absolute_error": 0.0,
        }
        benchmark = {
            "report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
            "passed": True,
            "raw": {"p95_ns": 16_000_000},
            "runtime_frozen": {"p95_ns": 4_000_000},
            "p95_speedup": 4.0,
            "samples_ns": {
                "raw": [16_000_000] * 256,
                "runtime_frozen": [4_000_000] * 256,
            },
        }
        candidate_runtime = {
            "ok": True,
            "policy_hash": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "runtime_model_transform": "torch-jit-freeze-v1",
        }
        parent_runtime = {
            "ok": True,
            "policy_hash": EXPECTED_PARENT_BUNDLE_SHA256,
            "policy_id": EXPECTED_PARENT_POLICY_ID,
            "runtime_model_transform": "none-v1",
        }
        domains = {
            evaluation_set: {
                "root_start": root_start,
                "root_count": root_count,
                "zero_count_rejected": True,
            }
            for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
        }
        runner = {
            "report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
            "runner_sha256": EXPECTED_RUNNER_SHA256,
            "runtime_contracts": {
                "candidate": candidate_runtime,
                "parent": parent_runtime,
            },
            "checks": {
                "bundle-contract": {"ok": True},
                "bundle-search-contract": {"ok": True},
                "bundle-route-parity": {"ok": True},
            },
            "root_domains": {"ok": True, "domains": domains},
        }
        runtime_lock = {
            "lock_sha256": EXPECTED_RUNTIME_LOCK_SHA256,
            "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "candidate_policy_sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
            "candidate_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "runtime_model_transform": "torch-jit-freeze-v1",
            "parity_report_sha256": EXPECTED_PARITY_REPORT_SHA256,
            "benchmark_report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
            "runner_report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
            "strength_status": "unread",
        }
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {
                "sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
                "architecture": "anchored-structured-residual-v1",
            },
            "search": {"id": "release-search-v1"},
        }
        parent = {
            "bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "policy_id": EXPECTED_PARENT_POLICY_ID,
        }
        isolation = {
            "new_logical_games_generated": False,
            "new_policy_saved": False,
            "replay_refetched": False,
            "selection_read": False,
            "strength_roots_read": False,
            "test_read": False,
            "training_run": False,
            "v18_game_payload_read": False,
            "v19_game_payload_read": False,
            "validation_read": False,
        }
        report = {
            "contract_id": (
                "rapid-v20-identity-preserving-runtime-freeze-report-v1"
            ),
            "run_contract_id": "rapid-v20-identity-preserving-runtime-freeze-v1",
            "report_sha256": EXPECTED_FORMAL_REPORT_SHA256,
            "source_commit": EXPECTED_FORMAL_SOURCE_COMMIT,
            "clean_worktree": True,
            "verdict": "GO",
            "runtime_lock": runtime_lock,
            "parity": parity,
            "benchmark": benchmark,
            "runner": runner,
            "isolation": isolation,
            "inputs": {
                "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "candidate_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
                "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                "runner_sha256": EXPECTED_RUNNER_SHA256,
                "v19_screen_report_sha256": EXPECTED_V19_SCREEN_REPORT_SHA256,
            },
            "runtime": {"deadline_passed": True, "peak_rss_passed": True},
        }
        return {
            "report": report,
            "runtime_lock": runtime_lock,
            "parity": parity,
            "benchmark": benchmark,
            "runner_report": runner,
            "parent_bundle": parent,
            "candidate_bundle": candidate,
        }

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

    def test_accepts_exact_formal_evidence(self):
        result = validate_formal_evidence(**self._formal_evidence())
        self.assertEqual(
            result["candidate_bundle_sha256"],
            EXPECTED_CANDIDATE_BUNDLE_SHA256,
        )
        self.assertEqual(
            result["formal_report_sha256"], EXPECTED_FORMAL_REPORT_SHA256
        )

    def test_rejects_any_formal_identity_drift(self):
        evidence = copy.deepcopy(self._formal_evidence())
        evidence["runner_report"]["runtime_contracts"]["candidate"][
            "policy_id"
        ] = "0"
        evidence["report"]["runner"] = evidence["runner_report"]
        with self.assertRaisesRegex(RuntimeFreezeError, "identity"):
            validate_formal_evidence(**evidence)


if __name__ == "__main__":
    unittest.main()
