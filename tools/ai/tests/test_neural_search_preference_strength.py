import copy
import unittest

from tools.ai.neural_search.preference_strength import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_AUDIT_REPORT_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_LOCK_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_MODEL_STATE_SHA256,
    EXPECTED_OFFLINE_REPORT_SHA256,
    EXPECTED_OFFLINE_RUN_MANIFEST_SHA256,
    EXPECTED_OFFLINE_SOURCE_COMMIT,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_SELECTION_REPORT_SHA256,
    EXPECTED_TRAINING_REPORT_SHA256,
    EXPECTED_VALUE_STATE_SHA256,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    PreferenceStrengthError,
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


class PreferenceStrengthTest(unittest.TestCase):
    def _evidence(self):
        run_manifest = {
            "manifest_sha256": EXPECTED_OFFLINE_RUN_MANIFEST_SHA256,
            "source_commit": EXPECTED_OFFLINE_SOURCE_COMMIT,
            "clean_worktree": True,
            "isolation": {
                "strength_roots_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        report = {
            "report_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
            "run_manifest_sha256": EXPECTED_OFFLINE_RUN_MANIFEST_SHA256,
            "verdict": "GO",
            "evidence": {
                "strength_roots_read": False,
                "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
                "audit_report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
                "selection_report_sha256": EXPECTED_SELECTION_REPORT_SHA256,
                "training_report_sha256": EXPECTED_TRAINING_REPORT_SHA256,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            },
        }
        candidate_lock = {
            "lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "value_state_sha256": EXPECTED_VALUE_STATE_SHA256,
            "audit_status": "unread",
            "strength_status": "unread",
        }
        audit_report = {
            "report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
            "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "qualification_gates": {"passed": True},
            "reproducibility": {"audit_repetitions": 2, "identical": True},
        }
        checkpoint = {
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "value_state_sha256": EXPECTED_VALUE_STATE_SHA256,
            "selected_update": 16,
            "selected_alpha": 0.5,
        }
        parent = {"bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256}
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "training": {"checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256},
            "search": {"id": "release-search-v1"},
        }
        return {
            "run_manifest": run_manifest,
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
            ("learner-one-step-preference-v1-screen", 53_632, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-one-step-preference-v1-confirmation", 53_760, 32),
        )
        self.assertEqual(
            (
                REPLICATION_EVALUATION_SET,
                REPLICATION_ROOT_START,
                REPLICATION_ROOT_COUNT,
            ),
            ("learner-one-step-preference-v1-replication", 53_888, 64),
        )

    def test_screen_uses_the_stricter_preference_gate(self):
        self.assertTrue(screen_passes(summary(0.5625, 0.5, 0.5)))
        self.assertFalse(screen_passes(summary(0.546875, 0.5, 0.59375)))
        self.assertFalse(screen_passes(summary(0.5625, 0.4375, 0.6875)))

    def test_screen_rejects_invalid_shape(self):
        with self.assertRaisesRegex(PreferenceStrengthError, "summary"):
            screen_passes({"summary": {}})

    def test_accepts_exact_offline_go_evidence(self):
        result = validate_offline_evidence(**self._evidence())
        self.assertEqual(
            result["candidate_bundle_sha256"], EXPECTED_CANDIDATE_BUNDLE_SHA256
        )
        self.assertEqual(
            result["offline_report_sha256"], EXPECTED_OFFLINE_REPORT_SHA256
        )

    def test_rejects_any_offline_identity_drift(self):
        evidence = copy.deepcopy(self._evidence())
        evidence["audit_report"]["qualification_gates"]["passed"] = False
        with self.assertRaisesRegex(PreferenceStrengthError, "identity"):
            validate_offline_evidence(**evidence)


if __name__ == "__main__":
    unittest.main()
