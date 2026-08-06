import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from tools.ai.run_regularized_pg import _build_root, parser


class RunRegularizedPgTest(unittest.TestCase):
    def test_cli_has_no_redirectable_output_or_hyperparameter_flags(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parser().parse_args(
                    [
                        "--stage",
                        "preflight",
                        "--runner",
                        "/build/duel_evaluation_runner",
                        "--protocol-test",
                        "/build/duel_evaluation_protocol_test",
                        "--output",
                        "/tmp/redirected",
                    ]
                )

    def test_cli_accepts_only_canonical_same_tree_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            runner = build / "duel_evaluation_runner"
            protocol = build / "duel_evaluation_protocol_test"
            runner.write_bytes(b"runner")
            protocol.write_bytes(b"protocol")

            self.assertEqual(_build_root(runner, protocol), build)

            moved = build / "nested/duel_evaluation_protocol_test"
            moved.parent.mkdir()
            moved.write_bytes(b"protocol")
            with self.assertRaisesRegex(RuntimeError, "same-tree siblings"):
                _build_root(runner, moved)


if __name__ == "__main__":
    unittest.main()
