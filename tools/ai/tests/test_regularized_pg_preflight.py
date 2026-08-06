import os
import tempfile
import unittest
from pathlib import Path


BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))
import sys

sys.path.insert(0, str(BUILD_DIR / "open_spiel-build/python"))

import pyspiel
import torch

from tools.ai.ppo.rollout import (
    PolicyAssignment,
    RolloutTask,
    UniformPolicy,
    collect_game,
)
from tools.ai.regularized_pg import load_parent, run_stage
from tools.ai.regularized_pg.preflight import (
    RegularizedPreflightError,
    run_deterministic_resume_probe,
    validate_value_probe,
    write_value_probe,
)


class RegularizedPgPreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("seven_wonders_duel")

    def test_value_probe_round_trip_binds_every_decision_field(self):
        policy = UniformPolicy()
        assignment = PolicyAssignment(17, policy, True)
        trajectory = collect_game(
            self.game,
            RolloutTask(0, 3, (assignment, assignment)),
            master_seed=0x5449444941470001,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            output.chmod(0o700)

            manifest = write_value_probe(output, (trajectory,))
            validated = validate_value_probe(output)

            self.assertEqual(validated, manifest)
            self.assertEqual(manifest["contract_id"], "regularized-pg-value-probe-v1")
            self.assertEqual(manifest["complete_games"], 1)
            self.assertEqual(manifest["decisions"], len(trajectory.decisions))
            self.assertEqual(manifest["task_ids"], [[0, 3]])
            self.assertEqual(
                (output / "runtime/value-probe.npz").stat().st_mode & 0o777, 0o600
            )
            self.assertEqual(
                (output / "runtime/value-probe-manifest.json").stat().st_mode & 0o777,
                0o600,
            )

            with (output / "runtime/value-probe.npz").open("ab") as target:
                target.write(b"tamper")
            with self.assertRaisesRegex(RegularizedPreflightError, "data hash"):
                validate_value_probe(output)

    def test_public_preflight_rejects_nonempty_formal_root_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            output = repository / "artifacts/ai-training/regularized-pg-v1"
            output.mkdir(parents=True, mode=0o700)
            marker = output / "unexpected"
            marker.write_text("preserve")

            with self.assertRaisesRegex(RuntimeError, "must be empty"):
                run_stage("preflight", repository, repository / "build")

            self.assertEqual(marker.read_text(), "preserve")

    @unittest.skipUnless(torch.cuda.is_available(), "formal resume probe requires CUDA")
    def test_discarded_cuda_resume_probe_has_exact_final_checkpoint_identity(self):
        parent = load_parent(Path(__file__).resolve().parents[3])
        runtime = {
            "contract_id": "fixture-runtime-v1",
            "source_commit": "a" * 40,
        }
        with tempfile.TemporaryDirectory() as directory:
            working = Path(directory)
            working.chmod(0o700)

            report = run_deterministic_resume_probe(
                parent,
                runtime,
                working,
                device="cuda:0",
            )

        self.assertEqual(
            report["update_zero_policy_sha256"],
            "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea",
        )
        self.assertEqual(
            report["continuous_model_state_sha256"],
            report["resumed_model_state_sha256"],
        )
        self.assertEqual(
            report["continuous_optimizer_sha256"], report["resumed_optimizer_sha256"]
        )
        self.assertEqual(report["continuous_metric"], report["resumed_metric"])
        self.assertEqual(
            report["continuous_checkpoint_id"], report["resumed_checkpoint_id"]
        )
        self.assertLess(report["peak_cuda_allocation_bytes"], 4 * 1024**3)


if __name__ == "__main__":
    unittest.main()
