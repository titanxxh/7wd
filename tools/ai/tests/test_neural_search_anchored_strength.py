import copy
import unittest

from tools.ai.neural_search.anchored_strength import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_AUDIT_PREFERENCE_SHA256,
    EXPECTED_AUDIT_REPORT_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_LOCK_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_MODEL_STATE_SHA256,
    EXPECTED_OFFLINE_REPORT_SHA256,
    EXPECTED_OFFLINE_SOURCE_COMMIT,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_STATE_SHA256,
    EXPECTED_PROTOTYPE_REPORT_SHA256,
    EXPECTED_RUNNER_SHA256,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    AnchoredStrengthError,
    qualification_verdict,
    screen_passes,
    validate_offline_evidence,
)


def summary(overall, seat_zero, seat_one):
    return {
        "summary": {
            "paired_mean_score": overall,
            "by_seat": {
                "0": {"mean_score": seat_zero},
                "1": {"mean_score": seat_one},
            },
        }
    }


def one_step_report(scores, opponent_hash="one-step"):
    return {
        "opponent_policy_hash": opponent_hash,
        "games": [
            {
                "root_seed": root,
                "candidate_seat": seat,
                "candidate_score": score,
            }
            for (root, seat), score in sorted(scores.items())
        ],
    }


class AnchoredStrengthTest(unittest.TestCase):
    def _evidence(self):
        candidate_lock = {
            "lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
            "candidate_model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "prototype_report_sha256": EXPECTED_PROTOTYPE_REPORT_SHA256,
            "source_commit": EXPECTED_OFFLINE_SOURCE_COMMIT,
            "selected_update": 64,
        }
        audit_report = {
            "report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
            "preference_manifest_sha256": EXPECTED_AUDIT_PREFERENCE_SHA256,
            "reproducible": True,
            "samples": {"bga": 2048, "preference": 2048},
            "gates": [{"passed": True}, {"passed": True}],
        }
        checkpoint = {
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
            "audit_report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
            "model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "parent_state_sha256": EXPECTED_PARENT_STATE_SHA256,
        }
        parent = {"bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256}
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {"architecture": "anchored-structured-residual-v1"},
            "training": {
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "run_seed": 20260805,
            },
            "search": {"id": "release-search-v1"},
        }
        report = {
            "contract_id": "rapid-v18-anchored-formal-offline-report-v1",
            "report_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
            "source_commit": EXPECTED_OFFLINE_SOURCE_COMMIT,
            "clean_worktree": True,
            "verdict": "GO",
            "isolation": {
                "replay_refetched": False,
                "new_logical_games_generated": False,
                "strength_roots_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_read": False,
            },
            "inputs": {
                "runner_sha256": EXPECTED_RUNNER_SHA256,
                "prototype_report_sha256": EXPECTED_PROTOTYPE_REPORT_SHA256,
            },
            "candidate_lock": candidate_lock,
            "audit": audit_report,
            "bundle": candidate,
            "verification": {
                "parity": {
                    "states": 8192,
                    "logits_bit_exact": True,
                    "value_bit_exact": True,
                    "argmax_exact": True,
                    "illegal_mask_exact": True,
                    "maximum_absolute_error": 0.0,
                },
                "runner_checks": {
                    "bundle-contract": {"ok": True},
                    "bundle-search-contract": {"ok": True},
                    "bundle-route-parity": {"ok": True},
                },
                "root_domains": {
                    "ok": True,
                    "domains": {
                        "learner-anchored-structured-v1-screen": {
                            "root_start": 54_400,
                            "root_count": 16,
                            "zero_count_rejected": True,
                        },
                        "learner-anchored-structured-v1-confirmation": {
                            "root_start": 54_528,
                            "root_count": 32,
                            "zero_count_rejected": True,
                        },
                        "learner-anchored-structured-v1-replication": {
                            "root_start": 54_656,
                            "root_count": 64,
                            "zero_count_rejected": True,
                        },
                    },
                },
            },
        }
        return {
            "report": report,
            "candidate_lock": candidate_lock,
            "audit_report": audit_report,
            "checkpoint": checkpoint,
            "parent_bundle": parent,
            "candidate_bundle": candidate,
        }

    def test_freezes_all_fresh_root_domains(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-anchored-structured-v1-screen", 54_400, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-anchored-structured-v1-confirmation", 54_528, 32),
        )
        self.assertEqual(
            (
                REPLICATION_EVALUATION_SET,
                REPLICATION_ROOT_START,
                REPLICATION_ROOT_COUNT,
            ),
            ("learner-anchored-structured-v1-replication", 54_656, 64),
        )

    def test_screen_requires_overall_and_both_seats(self):
        self.assertTrue(screen_passes(summary(0.5625, 0.5, 0.5)))
        self.assertFalse(screen_passes(summary(0.546875, 0.5, 0.59375)))
        self.assertFalse(screen_passes(summary(0.5625, 0.4375, 0.6875)))
        with self.assertRaisesRegex(AnchoredStrengthError, "summary"):
            screen_passes({"summary": {}})

    def test_confirmation_requires_direct_and_paired_one_step_gates(self):
        baseline = one_step_report(
            {(1, 0): 0.0, (1, 1): 1.0, (2, 0): 1.0, (2, 1): 0.0}
        )
        candidate = one_step_report(
            {(1, 0): 0.0, (1, 1): 1.0, (2, 0): 1.0, (2, 1): 0.0}
        )
        verdict = qualification_verdict(
            direct=summary(0.515625, 0.46875, 0.46875),
            parent_vs_one_step=baseline,
            candidate_vs_one_step=candidate,
        )
        self.assertEqual(verdict.verdict, "GO")
        weak = qualification_verdict(
            direct=summary(0.5, 0.46875, 0.53125),
            parent_vs_one_step=baseline,
            candidate_vs_one_step=candidate,
        )
        self.assertEqual(weak.verdict, "NO-GO")
        candidate["games"][0]["candidate_score"] = 0.0
        candidate["games"][2]["candidate_score"] = 0.0
        weak = qualification_verdict(
            direct=summary(0.515625, 0.46875, 0.46875),
            parent_vs_one_step=baseline,
            candidate_vs_one_step=candidate,
        )
        self.assertEqual(weak.verdict, "NO-GO")

    def test_accepts_exact_formal_offline_evidence(self):
        result = validate_offline_evidence(**self._evidence())
        self.assertEqual(
            result["candidate_bundle_sha256"], EXPECTED_CANDIDATE_BUNDLE_SHA256
        )
        self.assertEqual(
            result["offline_report_sha256"], EXPECTED_OFFLINE_REPORT_SHA256
        )

    def test_rejects_any_offline_identity_drift(self):
        evidence = copy.deepcopy(self._evidence())
        evidence["audit_report"]["gates"][1]["passed"] = False
        evidence["report"]["audit"] = evidence["audit_report"]
        with self.assertRaisesRegex(AnchoredStrengthError, "identity"):
            validate_offline_evidence(**evidence)


if __name__ == "__main__":
    unittest.main()
