import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.ai.deep_cfr.cell import (
    CellError,
    collect_cell_runtime,
    load_duel_cell,
    run_duel_cell,
)
from tools.ai.deep_cfr.solver import DeepCfrConfig


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path("/tmp/seven-wonders-duel-clang")


class DeepCfrCellTest(unittest.TestCase):
    def test_cell_rejects_unregistered_fixture_and_seed(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = DeepCfrConfig(
            iterations=1,
            traversals=1,
            advantage_train_steps=1,
            strategy_train_steps=1,
            advantage_batch_size=None,
            strategy_batch_size=None,
            advantage_capacity=256,
            strategy_capacity=256,
            torch_threads=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(CellError, "fixture"):
                run_duel_cell("unknown", 11, config, root / "fixture", runtime)
            with self.assertRaisesRegex(CellError, "seed"):
                run_duel_cell(
                    "private_conspiracy",
                    1,
                    config,
                    root / "seed",
                    runtime,
                )

    def test_private_conspiracy_cell_is_atomic_complete_and_replayable(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = DeepCfrConfig(
            iterations=1,
            traversals=2,
            advantage_train_steps=1,
            strategy_train_steps=1,
            advantage_batch_size=None,
            strategy_batch_size=None,
            advantage_capacity=256,
            strategy_capacity=256,
            torch_threads=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_path = root / "first"
            replay_path = root / "replay"
            first = run_duel_cell(
                "private_conspiracy", 11, config, first_path, runtime
            )
            replay = run_duel_cell(
                "private_conspiracy", 11, config, replay_path, runtime
            )

            self.assertEqual(
                first.manifest["policy_sha256"],
                replay.manifest["policy_sha256"],
            )
            self.assertEqual(
                first.manifest["algorithm_metrics_sha256"],
                replay.manifest["algorithm_metrics_sha256"],
            )
            loaded = load_duel_cell(first_path, runtime)
            self.assertEqual(loaded.manifest, first.manifest)
            self.assertEqual(
                sorted(loaded.manifest["files"]),
                [
                    "advantage-player-0.pt",
                    "advantage-player-1.pt",
                    "metrics.json",
                    "policy.json",
                    "strategy.pt",
                ],
            )
            evaluation = loaded.metrics["evaluation"]
            self.assertAlmostEqual(
                evaluation["nash_conv"],
                2.0 * evaluation["exploitability"],
                places=12,
            )
            self.assertAlmostEqual(
                loaded.metrics["references"]["uniform_exploitability"],
                0.254184704185,
                places=12,
            )
            self.assertAlmostEqual(
                loaded.metrics["references"][
                    "tabular_mccfr_median_exploitability"
                ],
                0.000000000003,
                places=12,
            )
            self.assertEqual(
                loaded.metrics["policy"]["information_sets"],
                len(loaded.policy["entries"]),
            )
            execution = loaded.manifest["execution"]
            self.assertEqual(execution["paused_wall_seconds"], 0.0)
            self.assertAlmostEqual(
                execution["active_wall_seconds"],
                execution["elapsed_wall_seconds"],
                places=6,
            )
            self.assertEqual(
                execution["completed_traversals"],
                loaded.metrics["training"]["completed_traversals"],
            )
            self.assertEqual(
                execution["visited_nodes"],
                loaded.metrics["training"]["visited_nodes"],
            )
            self.assertEqual(execution["cpu_affinity"], list(range(24)))
            self.assertEqual(execution["torch_threads"], 1)
            for entry in loaded.policy["entries"]:
                self.assertAlmostEqual(
                    sum(probability for _, probability in entry["actions"]),
                    1.0,
                    places=6,
                )

            partial = root / "partial"
            partial.mkdir()
            (partial / "manifest.json").write_text("{}")
            with self.assertRaises(CellError):
                load_duel_cell(partial, runtime)

            corrupt = root / "corrupt"
            shutil.copytree(first_path, corrupt)
            (corrupt / "metrics.json").write_text(
                json.dumps({"corrupt": True})
            )
            with self.assertRaisesRegex(CellError, "content hash"):
                load_duel_cell(corrupt, runtime)


if __name__ == "__main__":
    unittest.main()
