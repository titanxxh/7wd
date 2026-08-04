import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ai.neural_search.bundle import (
    HEURISTIC_LEAF_SEARCH_CONTRACT,
    SEARCH_CONTRACT,
)
from tools.ai.neural_search.heuristic_leaf import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_SOURCE_BUNDLE_SHA256,
    EXPECTED_SOURCE_CHECKPOINT_SHA256,
    EXPECTED_SOURCE_MODEL_FILE_SHA256,
    EXPECTED_SOURCE_TRAINING_MIX_SHA256,
    HeuristicLeafError,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    construct_heuristic_leaf_manifest,
    create_derivation_record,
    publish_heuristic_leaf_bundle,
)
from tools.ai.run_neural_search_heuristic_leaf import (
    SEARCH_CONTRACT_ID,
    validate_qualification_reports,
)


class HeuristicLeafTest(unittest.TestCase):
    def _source(self):
        return {
            "manifest": {
                "bundle_sha256": EXPECTED_SOURCE_BUNDLE_SHA256,
                "model": {"sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256},
                "search": SEARCH_CONTRACT,
                "training": {
                    "generation": 1,
                    "run_seed": 20260803,
                    "checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
                    "training_mix_sha256": EXPECTED_SOURCE_TRAINING_MIX_SHA256,
                },
            },
            "model_path": Path("/source/policy.ts"),
            "model_state_sha256": "e" * 64,
            "value_state_sha256": "2" * 64,
        }

    @mock.patch(
        "tools.ai.neural_search.heuristic_leaf.validate_source_bundle"
    )
    @mock.patch("tools.ai.neural_search.heuristic_leaf.create_manifest")
    def test_derives_only_the_frozen_search_contract(
        self, create_manifest, validate_source
    ):
        validate_source.return_value = self._source()
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {"sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256},
            "search": HEURISTIC_LEAF_SEARCH_CONTRACT,
        }
        create_manifest.return_value = candidate

        result = construct_heuristic_leaf_manifest(Path("/source"))

        self.assertIs(result, candidate)
        create_manifest.assert_called_once_with(
            Path("/source/policy.ts"),
            generation=1,
            run_seed=20260803,
            checkpoint_sha256=EXPECTED_SOURCE_CHECKPOINT_SHA256,
            training_mix_sha256=EXPECTED_SOURCE_TRAINING_MIX_SHA256,
            search_contract=HEURISTIC_LEAF_SEARCH_CONTRACT,
        )

    @mock.patch(
        "tools.ai.neural_search.heuristic_leaf.validate_source_bundle"
    )
    @mock.patch("tools.ai.neural_search.heuristic_leaf.create_manifest")
    def test_rejects_candidate_identity_drift(
        self, create_manifest, validate_source
    ):
        validate_source.return_value = self._source()
        create_manifest.return_value = {
            "bundle_sha256": "0" * 64,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {"sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256},
            "search": HEURISTIC_LEAF_SEARCH_CONTRACT,
        }

        with self.assertRaisesRegex(HeuristicLeafError, "candidate identity"):
            construct_heuristic_leaf_manifest(Path("/source"))

    @mock.patch(
        "tools.ai.neural_search.heuristic_leaf.validate_source_bundle"
    )
    def test_derivation_record_freezes_fresh_roots(self, validate_source):
        validate_source.return_value = self._source()
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {"sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256},
            "search": HEURISTIC_LEAF_SEARCH_CONTRACT,
        }

        record = create_derivation_record(Path("/source"), candidate)

        self.assertEqual(
            record["root_domains"][SCREEN_EVALUATION_SET],
            [SCREEN_ROOT_START, SCREEN_ROOT_START + SCREEN_ROOT_COUNT],
        )
        self.assertEqual(
            record["root_domains"][CONFIRMATION_EVALUATION_SET],
            [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        )
        self.assertTrue(record["model_bytes_reused"])
        self.assertFalse(record["model_reexported"])
        self.assertFalse(record["model_retrained"])
        self.assertEqual(len(record["record_sha256"]), 64)

    @mock.patch(
        "tools.ai.neural_search.heuristic_leaf.construct_heuristic_leaf_manifest"
    )
    @mock.patch("tools.ai.neural_search.heuristic_leaf.load_bundle")
    def test_publish_copies_model_bytes_without_reexport(
        self, load_bundle, construct
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source"
        output = root / "candidate"
        source.mkdir()
        (source / "policy.ts").write_bytes(b"frozen-v6-model")
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
        }
        construct.return_value = candidate
        load_bundle.return_value = candidate

        with mock.patch(
            "tools.ai.neural_search.heuristic_leaf.write_manifest"
        ) as write_manifest:
            result = publish_heuristic_leaf_bundle(
                source_bundle=source, output=output
            )

        self.assertEqual(result, candidate)
        self.assertEqual((output / "policy.ts").read_bytes(), b"frozen-v6-model")
        write_manifest.assert_called_once()

    @mock.patch(
        "tools.ai.neural_search.heuristic_leaf.validate_source_bundle"
    )
    def test_construction_identity_rejects_search_drift(self, validate_source):
        validate_source.return_value = self._source()
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {"sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256},
            "search": copy.deepcopy(HEURISTIC_LEAF_SEARCH_CONTRACT),
        }
        candidate["search"]["leaf_scale"] = 7168

        with self.assertRaisesRegex(HeuristicLeafError, "construction identity"):
            create_derivation_record(Path("/source"), candidate)

    def test_qualification_requires_exact_heuristic_leaf_route_parity(self):
        trace = {
            "action": 106,
            "search_contract": SEARCH_CONTRACT_ID,
            "leaf_evaluation": "player-zero-tanh-difference-v1",
            "leaf_scale": 8192,
            "heuristic_leaf_evaluations": 255,
            "terminal_leaf_evaluations": 1,
            "neural_leaf_evaluations": 0,
            "maximum_choice_depth": 8,
            "root_actions": [
                {"action": 106, "visits": 128, "value_mean": 0.25},
                {"action": 197, "visits": 128, "value_mean": -0.25},
            ],
        }
        source = {
            "ok": True,
            "policy_hash": EXPECTED_SOURCE_BUNDLE_SHA256,
            "search_contract": "release-search-v1",
        }
        candidate = {
            "ok": True,
            "policy_hash": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "search_contract": SEARCH_CONTRACT_ID,
            "generation": 1,
            "run_seed": 20260803,
        }
        search = {
            "ok": True,
            "action": 106,
            "legal_actions": [106, 197],
            "trace": trace,
        }
        parity = {
            "ok": True,
            "action": 106,
            "parallel_decisions": 1,
            "sequential_decisions": 1,
            "visits": 256,
            "trace": copy.deepcopy(trace),
        }

        gates = validate_qualification_reports(
            source_contract=source,
            candidate_contract=candidate,
            search=search,
            parity=parity,
        )

        self.assertTrue(gates["parallel_sequential_exact"])
        self.assertEqual(gates["heuristic_leaf_evaluations"], 255)
        self.assertEqual(gates["neural_leaf_evaluations"], 0)

        parity["trace"]["root_actions"][0]["visits"] = 127
        with self.assertRaisesRegex(HeuristicLeafError, "qualification gates"):
            validate_qualification_reports(
                source_contract=source,
                candidate_contract=candidate,
                search=search,
                parity=parity,
            )


if __name__ == "__main__":
    unittest.main()
