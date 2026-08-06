import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from tools.ai.regularized_pg import run_stage
from tools.ai.regularized_pg.artifacts import (
    RegularizedArtifactError,
    prepare_empty_preflight_root,
    seal_payload,
    validate_sealed_payload,
    write_private_json_once,
)


class RegularizedPgArtifactTest(unittest.TestCase):
    def test_public_stage_interface_rejects_unknown_stage_before_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "unknown regularized PG stage"):
                run_stage("selection", root, root / "build")
            self.assertEqual(list(root.iterdir()), [])

    def test_preflight_accepts_only_exact_owned_empty_private_root(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            output = repository / "artifacts/ai-training/regularized-pg-v1"
            output.mkdir(parents=True, mode=0o700)

            self.assertEqual(prepare_empty_preflight_root(repository), output)

            (output / "unexpected").write_text("data")
            with self.assertRaisesRegex(RegularizedArtifactError, "must be empty"):
                prepare_empty_preflight_root(repository)

    def test_preflight_rejects_public_or_symlink_root(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            output = repository / "artifacts/ai-training/regularized-pg-v1"
            output.mkdir(parents=True, mode=0o755)
            with self.assertRaisesRegex(RegularizedArtifactError, "mode 0700"):
                prepare_empty_preflight_root(repository)

            output.rmdir()
            private = repository / "private"
            private.mkdir(mode=0o700)
            output.symlink_to(private, target_is_directory=True)
            with self.assertRaisesRegex(RegularizedArtifactError, "symlink"):
                prepare_empty_preflight_root(repository)

    def test_sealed_private_json_is_write_once_and_revalidated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.chmod(0o700)
            target = root / "runtime/report.json"
            payload = seal_payload({"contract_id": "fixture-v1", "value": 7})

            write_private_json_once(root, target, payload)

            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(target.parent.stat().st_mode), 0o700)
            self.assertEqual(
                validate_sealed_payload(json.loads(target.read_text())), payload
            )
            with self.assertRaisesRegex(RegularizedArtifactError, "already exists"):
                write_private_json_once(root, target, payload)
            tampered = dict(payload)
            tampered["value"] = 8
            with self.assertRaisesRegex(RegularizedArtifactError, "hash mismatch"):
                validate_sealed_payload(tampered)

    def test_private_writer_rejects_parent_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "root"
            root.mkdir(mode=0o700)
            escaped = root / "nested/../../escaped.json"

            with self.assertRaisesRegex(RegularizedArtifactError, "escapes"):
                write_private_json_once(root, escaped, {"value": 1})

            self.assertFalse((root.parent / "escaped.json").exists())


if __name__ == "__main__":
    unittest.main()
