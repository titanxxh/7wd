import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.bundle import (
    ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
    BELIEF_PROPOSAL_CONTRACT,
    BUNDLE_SCHEMA_VERSION,
    BundleError,
    HEURISTIC_LEAF_SEARCH_CONTRACT,
    RAPID_SEARCH_CONTRACT,
    RNG_CONTRACT,
    SEARCH_CONTRACT,
    TARGET_CONTRACT,
    create_manifest,
    load_bundle,
    validate_manifest,
    write_manifest,
)
from tools.ai.ppo import evaluation


ZEROS = "0" * 64
ONES = "1" * 64


class NeuralSearchBundleTest(unittest.TestCase):
    def _bundle(self):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        model = root / "policy.ts"
        model.write_bytes(b"deterministic fixture model")
        manifest = create_manifest(
            model,
            generation=96,
            run_seed=20260803,
            checkpoint_sha256=ZEROS,
            training_mix_sha256=ONES,
        )
        write_manifest(root, manifest)
        return temporary, root, manifest

    def test_round_trip_derives_identity_from_canonical_manifest(self):
        temporary, root, manifest = self._bundle()
        self.addCleanup(temporary.cleanup)

        loaded = load_bundle(root)

        self.assertEqual(loaded, manifest)
        self.assertEqual(
            loaded["policy_id"], str(int(loaded["bundle_sha256"][:16], 16))
        )
        self.assertEqual(loaded["training"]["generation"], 96)
        self.assertEqual(loaded["schema_version"], BUNDLE_SCHEMA_VERSION)
        self.assertEqual(loaded["search"]["id"], "release-search-v1")
        self.assertEqual(loaded["belief_proposal"], BELIEF_PROPOSAL_CONTRACT)
        self.assertEqual(loaded["rng"], RNG_CONTRACT)
        self.assertEqual(loaded["targets"], TARGET_CONTRACT)
        self.assertEqual(len(loaded["contracts"]["rules_contract_sha256"]), 64)
        self.assertEqual(RAPID_SEARCH_CONTRACT["id"], "rapid-search-v1")
        self.assertEqual(
            {key: value for key, value in RAPID_SEARCH_CONTRACT.items() if key != "id"},
            {key: value for key, value in SEARCH_CONTRACT.items() if key != "id"},
        )

    def test_model_tampering_is_rejected(self):
        temporary, root, _ = self._bundle()
        self.addCleanup(temporary.cleanup)
        (root / "policy.ts").write_bytes(b"tampered")

        with self.assertRaisesRegex(BundleError, "model SHA256"):
            load_bundle(root)

    def test_anchored_structured_model_uses_the_same_bundle_seam(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        model = root / "policy.ts"
        model.write_bytes(b"deterministic anchored structured model")
        manifest = create_manifest(
            model,
            generation=1,
            run_seed=20260805,
            checkpoint_sha256=ZEROS,
            training_mix_sha256=ONES,
            model_architecture=ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
        )
        write_manifest(root, manifest)

        loaded = load_bundle(root)
        self.assertEqual(
            loaded["model"]["architecture"],
            "anchored-structured-residual-v1",
        )

        with self.assertRaisesRegex(BundleError, "architecture"):
            create_manifest(
                model,
                generation=1,
                run_seed=20260805,
                checkpoint_sha256=ZEROS,
                training_mix_sha256=ONES,
                model_architecture="unknown-model-v1",
            )

    def test_unknown_field_and_contract_drift_are_rejected(self):
        temporary, _, manifest = self._bundle()
        self.addCleanup(temporary.cleanup)
        unknown = copy.deepcopy(manifest)
        unknown["fallback"] = "one_step:v1"
        with self.assertRaisesRegex(BundleError, "manifest fields"):
            validate_manifest(unknown)

        drifted = copy.deepcopy(manifest)
        drifted["search"]["simulations"] = 128
        with self.assertRaisesRegex(BundleError, "search contract"):
            validate_manifest(drifted)

        unknown_search = copy.deepcopy(manifest)
        unknown_search["search"]["id"] = "release-search-unknown-v1"
        with self.assertRaisesRegex(BundleError, "search contract"):
            validate_manifest(unknown_search)

        target_drift = copy.deepcopy(manifest)
        target_drift["targets"]["belief"] = "policy-conditioned"
        with self.assertRaisesRegex(BundleError, "targets contract"):
            validate_manifest(target_drift)

    def test_heuristic_leaf_search_contract_round_trip_is_exact(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        model = root / "policy.ts"
        model.write_bytes(b"deterministic heuristic leaf model")
        manifest = create_manifest(
            model,
            generation=1,
            run_seed=20260803,
            checkpoint_sha256=ZEROS,
            training_mix_sha256=ONES,
            search_contract=HEURISTIC_LEAF_SEARCH_CONTRACT,
        )
        write_manifest(root, manifest)

        loaded = load_bundle(root)

        self.assertEqual(loaded["search"], HEURISTIC_LEAF_SEARCH_CONTRACT)
        self.assertEqual(loaded["search"]["leaf_scale"], 8192)
        self.assertEqual(
            loaded["search"]["neural_actor_value"],
            "disabled-for-search-backup",
        )

        wrong_scale = copy.deepcopy(loaded)
        wrong_scale["search"]["leaf_scale"] = 7168
        with self.assertRaisesRegex(BundleError, "search contract"):
            validate_manifest(wrong_scale)

        extra = copy.deepcopy(loaded)
        extra["search"]["top_k"] = 2
        with self.assertRaisesRegex(BundleError, "search fields"):
            validate_manifest(extra)

    def test_manifest_is_written_once(self):
        temporary, root, manifest = self._bundle()
        self.addCleanup(temporary.cleanup)
        payload = json.loads((root / "manifest.json").read_text())
        self.assertEqual(payload, manifest)

        with self.assertRaises(FileExistsError):
            write_manifest(root, manifest)

    def test_evaluation_adapter_uses_bundle_identity_and_argument(self):
        temporary, root, manifest = self._bundle()
        self.addCleanup(temporary.cleanup)

        token = evaluation._policy_argument(root, None, "candidate")

        self.assertEqual(token, str(root.resolve()))
        self.assertEqual(
            evaluation._policy_artifact_sha256(token, "candidate"),
            manifest["bundle_sha256"],
        )
        self.assertEqual(
            evaluation._expected_policy_kind(token),
            "neural_search_deterministic",
        )
        self.assertEqual(
            evaluation._policy_command("candidate", token, None),
            ["--candidate-bundle", token],
        )
        payload = {
            "candidate_id": int(manifest["policy_id"]),
            "candidate_token": token,
            "candidate_policy_hash": manifest["bundle_sha256"],
            "candidate_policy_kind": "neural_search_deterministic",
            "candidate_policy_contract_sha256": manifest["bundle_sha256"],
            "candidate_policy_canonical_bytes": None,
        }
        metadata = evaluation._policy_metadata(
            payload, "candidate", token, int(manifest["policy_id"])
        )
        self.assertEqual(metadata["policy_hash"], manifest["bundle_sha256"])

    def test_neural_evaluation_root_domains_are_frozen(self):
        expected = {
            "rapid-trend": (50000, 50032),
            "rapid-confirmation": (50128, 50192),
            "learner-ablation-v1-screen": (50256, 50272),
            "learner-ablation-v1-confirmation": (50384, 50416),
            "learner-ablation-v2-screen": (50512, 50528),
            "learner-ablation-v2-confirmation": (50640, 50672),
            "learner-replication-v1": (50800, 50864),
            "learner-recovery-v1-screen": (50928, 50944),
            "learner-recovery-v1-confirmation": (51056, 51088),
            "learner-recovery-v2-screen": (51200, 51216),
            "learner-recovery-v2-confirmation": (51328, 51360),
            "learner-multigeneration-v1-confirmation": (51456, 51488),
            "learner-multigeneration-v2-confirmation": (51584, 51616),
            "learner-multigeneration-replication-v1": (51712, 51776),
            "learner-success-conditioning-v1-screen": (51840, 51856),
            "learner-success-conditioning-v1-confirmation": (51968, 52000),
            "learner-one-step-dagger-v1-screen": (52096, 52112),
            "learner-one-step-dagger-v1-confirmation": (52224, 52256),
            "learner-one-step-crossfit-v1-screen": (52352, 52368),
            "learner-one-step-crossfit-v1-confirmation": (52480, 52512),
            "learner-one-step-halfstep-v1-screen": (52608, 52624),
            "learner-one-step-halfstep-v1-confirmation": (52736, 52768),
            "learner-seat-router-v1-screen": (52864, 52880),
            "learner-seat-router-v1-confirmation": (52992, 53024),
            "learner-residual-composition-v1-screen": (53120, 53136),
            "learner-residual-composition-v1-confirmation": (53248, 53280),
            "learner-neural-prior-heuristic-leaf-v1-screen": (53376, 53392),
            "learner-neural-prior-heuristic-leaf-v1-confirmation": (
                53504,
                53536,
            ),
            "learner-one-step-preference-v1-screen": (53632, 53648),
            "learner-one-step-preference-v1-confirmation": (53760, 53792),
            "learner-one-step-preference-v1-replication": (53888, 53952),
            "learner-public-age-router-v1-screen": (54016, 54032),
            "learner-public-age-router-v1-confirmation": (54144, 54176),
            "learner-public-age-router-v1-replication": (54272, 54336),
            "learner-anchored-structured-v1-screen": (54400, 54416),
            "learner-anchored-structured-v1-confirmation": (54528, 54560),
            "learner-anchored-structured-v1-replication": (54656, 54720),
            "learner-anchored-frozen-v1-screen": (54784, 54800),
            "learner-anchored-frozen-v1-confirmation": (54912, 54944),
            "learner-anchored-frozen-v1-replication": (55040, 55104),
            "learner-anchored-runtime-frozen-v1-screen": (55168, 55184),
            "learner-anchored-runtime-frozen-v1-confirmation": (55296, 55328),
            "learner-anchored-runtime-frozen-v1-replication": (55424, 55488),
            "learner-population-crossplay-v1-development": (57216, 57280),
            "learner-population-crossplay-v1-confirmation": (57280, 57344),
            "learner-regularized-pg-v1-calibration": (57344, 57360),
            "learner-regularized-pg-v1-development": (57360, 57424),
            "selection": (60000, 60512),
            "neural-validation": (60512, 61536),
            "test-v1": (40000, 48192),
        }
        for name, domain in expected.items():
            with self.subTest(name=name):
                self.assertEqual(evaluation.ROOT_DOMAINS[name], domain)
                evaluation._validate_roots(name, domain[0], domain[1] - domain[0])
                with self.assertRaises(evaluation.EvaluationError):
                    evaluation._validate_roots(name, domain[0] - 1, 1)


if __name__ == "__main__":
    unittest.main()
