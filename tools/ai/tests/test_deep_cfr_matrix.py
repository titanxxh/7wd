import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.ai.deep_cfr.cell import CellError, collect_cell_runtime
from tools.ai.deep_cfr.matrix import (
    MATRIX_FIXTURES,
    MatrixError,
    matrix_cell_path,
    run_matrix,
)
from tools.ai.deep_cfr.solver import DeepCfrConfig, SOLVER_SEEDS


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path("/tmp/seven-wonders-duel-clang")


def matrix_config(iterations=1):
    return DeepCfrConfig(
        iterations=iterations,
        traversals=2,
        advantage_train_steps=1,
        strategy_train_steps=1,
        advantage_batch_size=None,
        strategy_batch_size=None,
        advantage_capacity=256,
        strategy_capacity=256,
        torch_threads=24,
    )


class TinyCellStore:
    def __init__(self):
        self.calls = []
        self.active = 0
        self.maximum_active = 0
        self.fail_at = None

    def run(self, fixture, seed, config, target, runtime, pause_reader=None):
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        self.calls.append((fixture, seed))
        try:
            if (fixture, seed) == self.fail_at:
                raise RuntimeError("injected cell failure")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.tmp")
            temporary.mkdir()
            manifest = {
                "cell_id": "c" * 64,
                "complete": True,
                "policy_sha256": "a" * 64,
                "algorithm_metrics_sha256": "b" * 64,
                "execution": {
                    "elapsed_wall_seconds": 2.0,
                    "paused_wall_seconds": 0.0,
                    "active_wall_seconds": 2.0,
                    "completed_traversals": 4,
                    "visited_nodes": 40,
                    "completed_traversals_per_second": 2.0,
                    "visited_nodes_per_second": 20.0,
                    "peak_rss_kb": 1024,
                    "cpu_affinity": list(range(24)),
                    "torch_threads": config.torch_threads,
                },
            }
            (temporary / "manifest.json").write_text(json.dumps(manifest))
            os.replace(temporary, target)
            return SimpleNamespace(manifest=manifest)
        finally:
            self.active -= 1

    def load(self, target, runtime):
        try:
            manifest = json.loads((target / "manifest.json").read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise CellError("invalid tiny cell") from error
        if manifest.get("complete") is not True:
            raise CellError("invalid tiny cell")
        return SimpleNamespace(manifest=manifest)


class StopAfterFirstControl:
    def __init__(self):
        self.started = False
        self.finished = False

    def start(self, run_id):
        self.started = True

    def set_active_cell(self, relative_path):
        pass

    def paused_seconds(self):
        return 0.0

    def stop_after_cell_requested(self):
        return True

    def finish(self):
        self.finished = True


class DeepCfrMatrixTest(unittest.TestCase):
    def test_stop_after_cell_exits_after_commit_and_then_resumes(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = matrix_config()
        expected = [
            (fixture, seed)
            for fixture in MATRIX_FIXTURES
            for seed in SOLVER_SEEDS
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_store = TinyCellStore()
            control = StopAfterFirstControl()
            stopped = run_matrix(
                root,
                config,
                runtime,
                cell_runner=first_store.run,
                cell_loader=first_store.load,
                control=control,
            )

            self.assertEqual(first_store.calls, expected[:1])
            self.assertEqual(stopped["status"], "stopped_after_cell")
            self.assertTrue(control.started)
            self.assertTrue(control.finished)
            self.assertTrue(
                matrix_cell_path(root, *expected[0]).is_dir()
            )

            resumed_store = TinyCellStore()
            resumed = run_matrix(
                root,
                config,
                runtime,
                cell_runner=resumed_store.run,
                cell_loader=resumed_store.load,
            )
            self.assertEqual(resumed_store.calls, expected[1:])
            self.assertEqual(resumed["status"], "complete")

    def test_matrix_rejects_a_second_coordinator_for_the_same_root(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = matrix_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = TinyCellStore()
            nested_rejections = []

            def fail_if_called(*arguments, **keywords):
                raise AssertionError("nested coordinator ran")

            def run_with_nested_attempt(*arguments, **keywords):
                if not nested_rejections:
                    try:
                        run_matrix(
                            root,
                            config,
                            runtime,
                            cell_runner=fail_if_called,
                            cell_loader=store.load,
                        )
                    except MatrixError as error:
                        nested_rejections.append(str(error))
                return store.run(*arguments, **keywords)

            result = run_matrix(
                root,
                config,
                runtime,
                cell_runner=run_with_nested_attempt,
                cell_loader=store.load,
            )

            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(nested_rejections), 1)
            self.assertIn("already running", nested_rejections[0])

    def test_interrupted_matrix_resumes_after_the_last_complete_cell(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = matrix_config()
        expected = [
            (fixture, seed)
            for fixture in MATRIX_FIXTURES
            for seed in SOLVER_SEEDS
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            interrupted = TinyCellStore()
            interrupted.fail_at = expected[5]
            with self.assertRaisesRegex(RuntimeError, "injected"):
                run_matrix(
                    root,
                    config,
                    runtime,
                    cell_runner=interrupted.run,
                    cell_loader=interrupted.load,
                )
            failed = json.loads((root / "progress.json").read_text())
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["summary"]["completed_cells"], 5)

            resumed = TinyCellStore()
            result = run_matrix(
                root,
                config,
                runtime,
                cell_runner=resumed.run,
                cell_loader=resumed.load,
            )
            self.assertEqual(resumed.calls, expected[5:])
            self.assertEqual(result["status"], "complete")

    def test_matrix_is_serial_recoverable_and_configuration_locked(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        config = matrix_config()
        expected = [
            (fixture, seed)
            for fixture in MATRIX_FIXTURES
            for seed in SOLVER_SEEDS
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = TinyCellStore()
            first = run_matrix(
                root,
                config,
                runtime,
                cell_runner=store.run,
                cell_loader=store.load,
            )

            self.assertEqual(store.calls, expected)
            self.assertEqual(store.maximum_active, 1)
            self.assertEqual(first["status"], "complete")
            self.assertEqual(first["summary"]["completed_cells"], 20)
            self.assertEqual(first["summary"]["completed_traversals"], 80)
            plan = json.loads((root / "plan.json").read_text())
            self.assertRegex(plan["config_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(
                plan["random_streams"]["derivation"], "splitmix64_v1"
            )
            self.assertEqual(
                plan["schedule"],
                [
                    {
                        "index": index,
                        "fixture": fixture,
                        "seed": seed,
                        "relative_path": (
                            f"cells/{fixture}/seed-{seed}"
                        ),
                    }
                    for index, (fixture, seed) in enumerate(expected)
                ],
            )
            self.assertEqual(
                {
                    (
                        cell["policy_sha256"],
                        cell["algorithm_metrics_sha256"],
                    )
                    for cell in first["cells"].values()
                },
                {("a" * 64, "b" * 64)},
            )

            store.calls.clear()
            resumed = run_matrix(
                root,
                config,
                runtime,
                cell_runner=store.run,
                cell_loader=store.load,
            )
            self.assertEqual(store.calls, [])
            self.assertEqual(resumed["summary"]["completed_cells"], 20)

            damaged = matrix_cell_path(
                root, "private_conspiracy", 37
            )
            (damaged / "manifest.json").write_text("{}")
            store.calls.clear()
            recovered = run_matrix(
                root,
                config,
                runtime,
                cell_runner=store.run,
                cell_loader=store.load,
            )
            self.assertEqual(store.calls, [("private_conspiracy", 37)])
            self.assertEqual(recovered["summary"]["completed_cells"], 20)
            self.assertTrue(
                any(
                    path.name.startswith("seed-37.invalid-")
                    for path in damaged.parent.iterdir()
                )
            )

            changed = matrix_config(iterations=2)
            with self.assertRaisesRegex(MatrixError, "plan"):
                run_matrix(
                    root,
                    changed,
                    runtime,
                    cell_runner=store.run,
                    cell_loader=store.load,
                )


if __name__ == "__main__":
    unittest.main()
