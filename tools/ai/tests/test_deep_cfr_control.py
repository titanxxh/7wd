import json
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tools.ai.deep_cfr.cell import (
    collect_cell_runtime,
    load_duel_cell,
    run_duel_cell,
)
from tools.ai.deep_cfr.control import (
    ControlError,
    TrainingControl,
    control_action,
    ensure_training_process_group,
)
from tools.ai.deep_cfr.solver import DeepCfrConfig


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path("/tmp/seven-wonders-duel-clang")
RUN_ID = "d" * 64


def cell_config():
    return DeepCfrConfig(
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


def controlled_cell_worker(run_root, output, runtime):
    ensure_training_process_group()
    control = TrainingControl(run_root)
    control.start(RUN_ID)
    try:
        run_duel_cell(
            "private_conspiracy",
            11,
            cell_config(),
            output,
            runtime,
            pause_reader=control.paused_seconds,
        )
    finally:
        control.finish()


def cpu_ticks(pid):
    text = Path(f"/proc/{pid}/stat").read_text()
    fields = text[text.rfind(")") + 2 :].split()
    return int(fields[11]) + int(fields[12])


class DeepCfrControlTest(unittest.TestCase):
    def test_pause_resume_is_safe_idle_and_algorithmically_transparent(self):
        runtime = collect_cell_runtime(ROOT, BUILD_DIR)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = run_duel_cell(
                "private_conspiracy",
                11,
                cell_config(),
                root / "baseline",
                runtime,
            )
            run_root = root / "controlled-run"
            run_root.mkdir()
            (run_root / "plan.json").write_text(
                json.dumps({"plan_id": RUN_ID})
            )
            process = multiprocessing.get_context("spawn").Process(
                target=controlled_cell_worker,
                args=(run_root, root / "controlled", runtime),
            )
            process.start()
            try:
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    status = control_action(run_root, "status")
                    if status["status"] == "running":
                        break
                    time.sleep(0.02)
                else:
                    self.fail("controlled cell did not become ready")

                paused = control_action(run_root, "pause")
                repeated_pause = control_action(run_root, "pause")
                self.assertEqual(paused["status"], "paused")
                self.assertEqual(
                    repeated_pause["pause_count"], paused["pause_count"]
                )
                before = cpu_ticks(process.pid)
                time.sleep(0.25)
                after = cpu_ticks(process.pid)
                self.assertEqual(after, before)

                stop_requested = control_action(
                    run_root, "stop-after-cell"
                )
                self.assertEqual(stop_requested["status"], "paused")
                self.assertTrue(
                    stop_requested["stop_after_cell_requested"]
                )
                resumed = control_action(run_root, "resume")
                repeated_resume = control_action(run_root, "resume")
                self.assertEqual(resumed["status"], "stop_after_cell")
                self.assertEqual(
                    repeated_resume["paused_wall_seconds"],
                    resumed["paused_wall_seconds"],
                )

                process.join(120)
                self.assertEqual(process.exitcode, 0)
            finally:
                if process.is_alive():
                    try:
                        os.killpg(process.pid, signal.SIGCONT)
                    except ProcessLookupError:
                        pass
                    process.terminate()
                    process.join(10)

            controlled = load_duel_cell(root / "controlled", runtime)
            self.assertEqual(
                controlled.manifest["policy_sha256"],
                baseline.manifest["policy_sha256"],
            )
            self.assertEqual(
                controlled.manifest["algorithm_metrics_sha256"],
                baseline.manifest["algorithm_metrics_sha256"],
            )
            self.assertGreater(
                controlled.manifest["execution"]["paused_wall_seconds"],
                0.2,
            )
            self.assertAlmostEqual(
                controlled.manifest["execution"]["active_wall_seconds"],
                (
                    controlled.manifest["execution"][
                        "elapsed_wall_seconds"
                    ]
                    - controlled.manifest["execution"][
                        "paused_wall_seconds"
                    ]
                ),
                places=6,
            )
            self.assertEqual(
                control_action(run_root, "status")["status"], "idle"
            )
            cli_status = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.ai.deep_cfr.control",
                    "--run-root",
                    str(run_root),
                    "status",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                json.loads(cli_status.stdout)["status"], "idle"
            )

            stale = json.loads(
                (run_root / "control.json").read_text()
            )
            stale.update(
                {
                    "status": "running",
                    "leader_pid": os.getpid(),
                    "leader_start_time_ticks": 0,
                    "pgid": os.getpgrp(),
                }
            )
            (run_root / "control.json").write_text(json.dumps(stale))
            self.assertEqual(
                control_action(run_root, "status")["status"], "stale"
            )
            with self.assertRaisesRegex(ControlError, "stale"):
                control_action(run_root, "pause")


if __name__ == "__main__":
    unittest.main()
