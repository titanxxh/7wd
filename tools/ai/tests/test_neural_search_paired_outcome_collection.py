import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.paired_outcome_collection import (
    COLLECTION_TOKEN,
    GAME_COUNT,
    PAIR_COUNT,
    root_collision_proof,
    root_schedule,
    validate_candidate_lock,
)
from tools.ai.neural_search.paired_outcome_policy import (
    CANDIDATE_LOCK_CONTRACT_ID,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_DEMONSTRATION_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_V27_MANIFEST_SHA256,
    sealed_payload,
    sha256_file,
)
from tools.ai.neural_search.selfplay import derive_self_play_root


class PairedOutcomeCollectionTest(unittest.TestCase):
    def test_audit_schedule_is_symmetric_and_frozen(self):
        schedule = root_schedule()
        self.assertEqual(len(schedule), GAME_COUNT)
        for pair in range(PAIR_COUNT):
            rows = [item for item in schedule if item[0] == pair]
            self.assertEqual([item[1] for item in rows], [0, 1])
            self.assertEqual(rows[0][2], rows[1][2])
            self.assertEqual(
                rows[0][2],
                derive_self_play_root(COLLECTION_TOKEN, pair, run_seed=20260805),
            )

    def test_audit_roots_are_disjoint_from_all_frozen_domains(self):
        proof = root_collision_proof()
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["audit_historical_intersection"], 0)
        self.assertEqual(proof["audit_token_27_intersection"], 0)
        self.assertEqual(proof["audit_token_28_intersection"], 0)
        self.assertEqual(proof["reserved_evaluation_intersection"], 0)

    def test_candidate_lock_must_be_private_sealed_and_same_commit(self):
        with tempfile.TemporaryDirectory() as temporary:
            policy = Path(temporary) / "policy.ts"
            descriptor = os.open(
                policy, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            with os.fdopen(descriptor, "wb") as target:
                target.write(b"fixture-policy")
            lock = sealed_payload(
                {
                    "contract_id": CANDIDATE_LOCK_CONTRACT_ID,
                    "schema_version": 1,
                    "source_commit": "abc123",
                    "run_seed": 20260805,
                    "selected_update": 16,
                    "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                    "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
                    "v27_collection_sha256": EXPECTED_V27_MANIFEST_SHA256,
                    "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
                    "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
                    "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
                    "candidate_file": "policy.ts",
                    "candidate_policy_sha256": sha256_file(policy),
                    "candidate_scope": (
                        "private-provisional-audit-only-not-a-bundle"
                    ),
                    "regression_gates": {"passed": True},
                    "reproducible": True,
                },
                "candidate_lock_sha256",
            )
            path = Path(temporary) / "candidate-lock.json"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                json.dump(lock, target, sort_keys=True)
            loaded, file_sha256 = validate_candidate_lock(
                path, source_commit="abc123"
            )
            self.assertEqual(loaded, lock)
            self.assertEqual(len(file_sha256), 64)
            with self.assertRaises(RuntimeError):
                validate_candidate_lock(path, source_commit="different")


if __name__ == "__main__":
    unittest.main()
