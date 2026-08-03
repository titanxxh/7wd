import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.bundle import (
    BundleError,
    create_manifest,
    load_bundle,
    validate_manifest,
    write_manifest,
)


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
        self.assertEqual(loaded["search"]["id"], "release-search-v1")

    def test_model_tampering_is_rejected(self):
        temporary, root, _ = self._bundle()
        self.addCleanup(temporary.cleanup)
        (root / "policy.ts").write_bytes(b"tampered")

        with self.assertRaisesRegex(BundleError, "model SHA256"):
            load_bundle(root)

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

    def test_manifest_is_written_once(self):
        temporary, root, manifest = self._bundle()
        self.addCleanup(temporary.cleanup)
        payload = json.loads((root / "manifest.json").read_text())
        self.assertEqual(payload, manifest)

        with self.assertRaises(FileExistsError):
            write_manifest(root, manifest)


if __name__ == "__main__":
    unittest.main()
