import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.ppo.rollout import Decision, GameTrajectory
from tools.ai.regularized_pg import load_parent
from tools.ai.regularized_pg.checkpoint import (
    load_regularized_checkpoint,
    save_regularized_checkpoint,
)
from tools.ai.regularized_pg.learner import DenseRegularizedPpoLearner


ROOT = Path(__file__).resolve().parents[3]
RUNTIME = {
    "source_commit": "a" * 40,
    "image_id": "sha256:" + "b" * 64,
    "package_inventory_sha256": "c" * 64,
}
RUN_IDENTITY = {
    "contract_id": "regularized-pg-run-identity-v1",
    "output_root": "/workspace/7wd/artifacts/ai-training/regularized-pg-v1",
    "plan_sha256": "f" * 64,
}


def _canonical_sha256(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _trajectory(game_id):
    old_logs = (math.log(0.5), math.log(0.5))

    def decision(player, action, target):
        return Decision(
            information_state=torch.zeros(18134, dtype=torch.int16),
            legal_actions=(0, 1),
            action=action,
            old_log_probability=old_logs[action],
            old_value=0.0,
            acting_player=player,
            phase=9,
            age=0,
            policy_id=3307946664679518717,
            game_id=game_id,
            decision_index=player,
            target_return=target,
            old_legal_log_probabilities=old_logs,
        )

    return GameTrajectory(
        task_id=(0, game_id),
        game_id=game_id,
        decisions=(decision(0, 0, 1.0), decision(1, 1, -1.0)),
        returns=(1.0, -1.0),
        terminal_reason="civilian",
        transcript=(),
        chance_count=0,
        player_decision_count=2,
    )


class RegularizedPgCheckpointTest(unittest.TestCase):
    def assert_nested_equal(self, left, right):
        self.assertIs(type(left), type(right))
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for left_value, right_value in zip(left, right, strict=True):
                self.assert_nested_equal(left_value, right_value)
        else:
            self.assertEqual(left, right)

    def test_update_zero_round_trip_preserves_exact_parent_export(self):
        parent = load_parent(ROOT)
        learner = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="C01",
            master_seed=20260714,
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update-000000"

            manifest = save_regularized_checkpoint(
                learner,
                checkpoint,
                runtime=RUNTIME,
                parent_policy_path=parent.policy_path,
                metrics_prefix_sha256="d" * 64,
                last_rollout_manifest=[],
                run_identity=RUN_IDENTITY,
            )
            restored = load_regularized_checkpoint(
                checkpoint,
                runtime=RUNTIME,
                device="cpu",
                expected_arm_id="C01",
                expected_master_seed=20260714,
                expected_metrics_prefix_sha256="d" * 64,
                expected_last_rollout_manifest_sha256=(
                    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
                ),
                expected_run_identity=RUN_IDENTITY,
            )

            self.assertEqual(checkpoint.stat().st_mode & 0o777, 0o700)
            for path in checkpoint.iterdir():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(manifest["update"], 0)
            self.assertEqual(manifest["arm_id"], "C01")
            self.assertEqual(manifest["history_pool"], {"policies": []})
            self.assertEqual(
                manifest["last_rollout_manifest_sha256"],
                "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
            )
            self.assertEqual(
                hashlib.sha256((checkpoint / "policy.ts").read_bytes()).hexdigest(),
                "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea",
            )
            self.assertEqual(restored.update_index, 0)
            self.assertEqual(restored.complete_games, 0)
            self.assertEqual(restored.current_policy_decisions, 0)
            self.assertEqual(restored.arm["id"], "C01")
            self.assertEqual(restored.master_seed, 20260714)
            self.assertEqual(
                semantic_state_sha256(restored.model.state_dict()),
                "e4b30cf3b94a711faff32f46fb98f4694947ad57e2d31028e61962f231c54ba1",
            )

    def test_resume_rejects_cross_arm_identity(self):
        parent = load_parent(ROOT)
        learner = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="C01",
            master_seed=20260714,
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update-000000"
            save_regularized_checkpoint(
                learner,
                checkpoint,
                runtime=RUNTIME,
                parent_policy_path=parent.policy_path,
                metrics_prefix_sha256="d" * 64,
                last_rollout_manifest=[],
                run_identity=RUN_IDENTITY,
            )

            with self.assertRaisesRegex(RuntimeError, "resume identity differs"):
                load_regularized_checkpoint(
                    checkpoint,
                    runtime=RUNTIME,
                    device="cpu",
                    expected_arm_id="H05",
                    expected_master_seed=20260714,
                    expected_metrics_prefix_sha256="d" * 64,
                    expected_last_rollout_manifest_sha256=(
                        "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
                    ),
                    expected_run_identity=RUN_IDENTITY,
                )
            with self.assertRaisesRegex(RuntimeError, "resume identity differs"):
                load_regularized_checkpoint(
                    checkpoint,
                    runtime=RUNTIME,
                    device="cpu",
                    expected_arm_id="C01",
                    expected_master_seed=20260715,
                    expected_metrics_prefix_sha256="d" * 64,
                    expected_last_rollout_manifest_sha256=_canonical_sha256([]),
                    expected_run_identity=RUN_IDENTITY,
                )

    def test_resume_matches_uninterrupted_next_update_exactly(self):
        parent = load_parent(ROOT)
        uninterrupted = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="K025",
            master_seed=20260714,
            device="cpu",
        )
        interrupted = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="K025",
            master_seed=20260714,
            device="cpu",
        )
        first_batch = (_trajectory(11),)
        second_batch = (_trajectory(12),)
        self.assertEqual(
            uninterrupted.update(first_batch), interrupted.update(first_batch)
        )
        last_rollout_manifest = [{"game_id": 11, "task_id": [0, 11]}]

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update-000001"
            save_regularized_checkpoint(
                interrupted,
                checkpoint,
                runtime=RUNTIME,
                metrics_prefix_sha256="e" * 64,
                last_rollout_manifest=last_rollout_manifest,
                run_identity=RUN_IDENTITY,
            )
            restored = load_regularized_checkpoint(
                checkpoint,
                runtime=RUNTIME,
                device="cpu",
                expected_arm_id="K025",
                expected_master_seed=20260714,
                expected_metrics_prefix_sha256="e" * 64,
                expected_last_rollout_manifest_sha256=_canonical_sha256(
                    last_rollout_manifest
                ),
                expected_run_identity=RUN_IDENTITY,
            )

        expected_metric = uninterrupted.update(second_batch)
        actual_metric = restored.update(second_batch)

        self.assertEqual(actual_metric, expected_metric)
        self.assertEqual(restored.last_rollout_manifest, last_rollout_manifest)
        self.assert_nested_equal(
            restored.model.state_dict(), uninterrupted.model.state_dict()
        )
        self.assert_nested_equal(
            restored.optimizer.state_dict(), uninterrupted.optimizer.state_dict()
        )

    def test_resume_rejects_checkpoint_from_another_output_root(self):
        parent = load_parent(ROOT)
        learner = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="C01",
            master_seed=20260714,
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update-000000"
            save_regularized_checkpoint(
                learner,
                checkpoint,
                runtime=RUNTIME,
                parent_policy_path=parent.policy_path,
                metrics_prefix_sha256="d" * 64,
                last_rollout_manifest=[],
                run_identity=RUN_IDENTITY,
            )
            other_root = {
                **RUN_IDENTITY,
                "output_root": "/workspace/7wd/artifacts/ai-training/other",
            }

            with self.assertRaisesRegex(RuntimeError, "resume identity differs"):
                load_regularized_checkpoint(
                    checkpoint,
                    runtime=RUNTIME,
                    device="cpu",
                    expected_arm_id="C01",
                    expected_master_seed=20260714,
                    expected_metrics_prefix_sha256="d" * 64,
                    expected_last_rollout_manifest_sha256=_canonical_sha256([]),
                    expected_run_identity=other_root,
                )

    def test_load_rejects_extra_checkpoint_file(self):
        parent = load_parent(ROOT)
        learner = DenseRegularizedPpoLearner(
            parent.model,
            arm_id="C01",
            master_seed=20260714,
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update-000000"
            save_regularized_checkpoint(
                learner,
                checkpoint,
                runtime=RUNTIME,
                parent_policy_path=parent.policy_path,
                metrics_prefix_sha256="d" * 64,
                last_rollout_manifest=[],
                run_identity=RUN_IDENTITY,
            )
            (checkpoint / "unexpected").write_text("extra")

            with self.assertRaisesRegex(RuntimeError, "inventory differs"):
                load_regularized_checkpoint(
                    checkpoint,
                    runtime=RUNTIME,
                    device="cpu",
                    expected_arm_id="C01",
                    expected_master_seed=20260714,
                    expected_metrics_prefix_sha256="d" * 64,
                    expected_last_rollout_manifest_sha256=_canonical_sha256([]),
                    expected_run_identity=RUN_IDENTITY,
                )


if __name__ == "__main__":
    unittest.main()
