"""The compose step that installs the formal S2 update 704 actor for local play."""
import hashlib
import importlib.util
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[3] / "local" / "docker" / "install_s2_actor.py"


def load_script():
    spec = importlib.util.spec_from_file_location("install_s2_actor", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InstallS2ActorTest(unittest.TestCase):
    def setUp(self):
        self.script = load_script()
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.source = root / "source" / "actor-00704.ts"
        self.source.parent.mkdir()
        self.source.write_bytes(b"stand-in for the formal export")
        self.formal = hashlib.sha256(b"stand-in for the formal export").hexdigest()
        self.output = root / "models" / "s2-704" / "actor-00704.ts"
        self.status_file = self.output.with_suffix(".status.json")

    def tearDown(self):
        self.directory.cleanup()

    def run_script(self, source=None):
        argv = ["install_s2_actor.py", "--source", str(source or self.source), "--output", str(self.output)]
        with mock.patch.object(self.script, "ACTOR_SHA256", self.formal), mock.patch.object(sys, "argv", argv), \
                mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.script.main()  # never raises: a problem only disables 704
        return json.loads(self.status_file.read_text())

    def test_copies_the_verified_file_unchanged_and_read_only(self):
        status = self.run_script()
        self.assertEqual((status["ok"], status["installed_now"], status["source_verified_now"]), (True, True, True))
        self.assertEqual(self.output.read_bytes(), self.source.read_bytes())
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o444)
        self.assertEqual(status["actor_sha256"], self.formal)
        self.assertFalse(list(self.output.parent.glob(".*.tmp")))
        self.assertFalse(self.run_script()["installed_now"])

    def test_refuses_a_source_with_another_hash(self):
        other = self.source.with_name("other.ts")
        other.write_bytes(b"a different actor")
        status = self.run_script(other)
        self.assertFalse(status["ok"])
        self.assertIn(f"expected {self.formal}", status["reason"])
        self.assertFalse(self.output.exists())

    def test_reports_a_missing_source(self):
        status = self.run_script(self.source.with_name("missing.ts"))
        self.assertFalse(status["ok"])
        self.assertIn("not found", status["reason"])

    def test_keeps_an_installed_formal_copy_when_the_source_disappears(self):
        self.run_script()
        self.source.unlink()
        status = self.run_script()
        self.assertTrue(status["ok"])
        self.assertFalse(status["source_verified_now"])
        self.assertIn("keeping the installed actor", status["note"])

    def test_replaces_a_changed_installed_copy_from_the_source(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"tampered")
        status = self.run_script()
        self.assertTrue(status["installed_now"])
        self.assertEqual(self.output.read_bytes(), self.source.read_bytes())

    def test_the_script_pins_the_formal_704_export(self):
        formal = "3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b"
        self.assertEqual(self.script.ACTOR_SHA256, formal)
        self.assertEqual(self.script.UPDATE, 704)
        session = (SCRIPT.parents[1] / "ai-session.mjs").read_text()
        self.assertIn(f"s2Update704ActorSha256 =\n  '{formal}';", session)

    def test_an_unexpected_error_is_recorded_and_never_raised(self):
        with mock.patch.object(self.script.shutil, "copyfile", side_effect=OSError("disk full")):
            status = self.run_script()
        self.assertFalse(status["ok"])
        self.assertIn("OSError: disk full", status["reason"])
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.output.parent.glob(".*.tmp")))

    def test_a_changed_copy_without_a_source_is_not_used(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"tampered")
        status = self.run_script(self.source.with_name("missing.ts"))
        self.assertFalse(status["ok"])


if __name__ == "__main__":
    unittest.main()
