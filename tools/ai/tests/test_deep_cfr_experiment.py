import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.deep_cfr.experiment import (
    ExperimentError,
    FROZEN_CONFIG_PATH,
    load_matrix_summary,
    load_frozen_config,
    render_stage4b_report,
    summarize_matrix_cells,
)
from tools.ai.deep_cfr.cell import STAGE3_REFERENCES
from tools.ai.deep_cfr.matrix import MATRIX_FIXTURES
from tools.ai.deep_cfr.solver import SOLVER_SEEDS


class DeepCfrExperimentTest(unittest.TestCase):
    def test_matrix_summary_validates_cell_artifact_hashes(self):
        frozen = load_frozen_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schedule = []
            progress_cells = {}
            for index, (fixture, seed) in enumerate(
                (fixture, seed)
                for fixture in MATRIX_FIXTURES
                for seed in SOLVER_SEEDS
            ):
                relative = f"cells/{fixture}/seed-{seed}"
                schedule.append(
                    {
                        "index": index,
                        "fixture": fixture,
                        "seed": seed,
                        "relative_path": relative,
                    }
                )
                reference = STAGE3_REFERENCES[fixture]
                exploitability = min(
                    0.01, reference["uniform_exploitability"] * 0.1
                )
                metrics = {
                    "fixture": fixture,
                    "seed": seed,
                    "evaluation": {
                        "exploitability": exploitability,
                        "nash_conv": 2.0 * exploitability,
                    },
                    "references": reference,
                }
                metrics_hash = hashlib.sha256(
                    json.dumps(
                        metrics,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                execution = {
                    "active_wall_seconds": 1.0,
                    "paused_wall_seconds": 0.0,
                    "peak_rss_kb": 1024,
                }
                target = root / relative
                target.mkdir(parents=True)
                (target / "metrics.json").write_text(
                    json.dumps(metrics)
                )
                (target / "manifest.json").write_text(
                    json.dumps(
                        {
                            "fixture": fixture,
                            "seed": seed,
                            "config": json.loads(
                                FROZEN_CONFIG_PATH.read_text()
                            )["config"],
                            "policy_sha256": "a" * 64,
                            "algorithm_metrics_sha256": metrics_hash,
                            "execution": execution,
                        }
                    )
                )
                progress_cells[f"{fixture}/seed-{seed}"] = {
                    "relative_path": relative,
                    "policy_sha256": "a" * 64,
                    "algorithm_metrics_sha256": metrics_hash,
                    "execution": execution,
                }
            (root / "plan.json").write_text(
                json.dumps(
                    {
                        "plan_id": "f" * 64,
                        "config_sha256": frozen.config_sha256,
                        "schedule": schedule,
                    }
                )
            )
            (root / "progress.json").write_text(
                json.dumps(
                    {
                        "plan_id": "f" * 64,
                        "status": "complete",
                        "cells": progress_cells,
                    }
                )
            )

            summary = load_matrix_summary(root, frozen)
            self.assertEqual(summary["execution_status"], "complete")
            self.assertEqual(summary["diagnostic_status"], "passed")

            damaged = (
                root
                / "cells/private_conspiracy/seed-11/metrics.json"
            )
            damaged.write_text("{}")
            with self.assertRaisesRegex(ExperimentError, "hash"):
                load_matrix_summary(root, frozen)

    def test_frozen_candidate_configuration_is_canonical(self):
        frozen = load_frozen_config()

        self.assertEqual(frozen.path, FROZEN_CONFIG_PATH)
        self.assertEqual(
            frozen.config_sha256,
            "e66dad262433f6bb46c18c3ef2cee9c951885083148250820b6162d069243521",
        )
        self.assertEqual(frozen.config.iterations, 10)
        self.assertEqual(frozen.config.traversals, 16)
        self.assertEqual(frozen.config.advantage_train_steps, 20)
        self.assertEqual(frozen.config.strategy_train_steps, 500)
        self.assertIsNone(frozen.config.advantage_batch_size)
        self.assertEqual(frozen.config.strategy_batch_size, 256)
        self.assertEqual(frozen.config.advantage_capacity, 20000)
        self.assertEqual(frozen.config.strategy_capacity, 50000)
        self.assertEqual(frozen.config.torch_threads, 24)

    def test_matrix_summary_separates_execution_from_diagnostics(self):
        cells = []
        for fixture in MATRIX_FIXTURES:
            reference = STAGE3_REFERENCES[fixture]
            exploitability = min(
                0.01, reference["uniform_exploitability"] * 0.1
            )
            for seed in SOLVER_SEEDS:
                cells.append(
                    {
                        "fixture": fixture,
                        "seed": seed,
                        "exploitability": exploitability,
                        "nash_conv": 2.0 * exploitability,
                        "uniform_exploitability": reference[
                            "uniform_exploitability"
                        ],
                        "tabular_mccfr_median_exploitability": reference[
                            "tabular_mccfr_median_exploitability"
                        ],
                        "policy_sha256": "a" * 64,
                        "algorithm_metrics_sha256": "b" * 64,
                        "active_wall_seconds": 1.0,
                        "paused_wall_seconds": 0.0,
                        "peak_rss_kb": 1024,
                    }
                )

        passed = summarize_matrix_cells(cells, matrix_complete=True)
        self.assertEqual(passed["execution_status"], "complete")
        self.assertEqual(passed["diagnostic_status"], "passed")

        for cell in cells:
            if cell["fixture"] == "private_conspiracy":
                cell["exploitability"] = 0.06
                cell["nash_conv"] = 0.12
        failed = summarize_matrix_cells(cells, matrix_complete=True)
        self.assertEqual(failed["execution_status"], "complete")
        self.assertEqual(failed["diagnostic_status"], "failed")
        self.assertFalse(failed["fixtures"]["private_conspiracy"]["passed"])

        report = render_stage4b_report(
            failed,
            smoke={"kuhn_median_exploitability": 0.019},
            calibration={"config_sha256": "c" * 64},
            gates={"before": "passed", "after": "passed"},
        )
        self.assertIn("execution_status: complete", report)
        self.assertIn("diagnostic_status: failed", report)
        self.assertIn("不代表完整游戏强度提升", report)


if __name__ == "__main__":
    unittest.main()
