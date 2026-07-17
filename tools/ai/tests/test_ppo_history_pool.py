import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.ai.ppo.history import (
    HistoryPolicy,
    HistoryPool,
    evaluated_history_policy,
    plan_rollouts,
)
from tools.ai.train_ppo import history_cross_play


def history_policy(policy_id, added_decisions, role="milestone", policy=None):
    return HistoryPolicy(
        policy_id=policy_id,
        checkpoint_id=f"{policy_id:064x}",
        policy_sha256=f"{policy_id + 1:064x}",
        relative_checkpoint=f"checkpoints/{policy_id}",
        added_decisions=added_decisions,
        role=role,
        policy=object() if policy is None else policy,
    )


class PpoHistoryPoolTest(unittest.TestCase):
    def test_reports_current_policy_history_cross_play(self):
        trajectories = (
            SimpleNamespace(returns=(1.0, -1.0)),
            SimpleNamespace(returns=(-1.0, 1.0)),
            SimpleNamespace(returns=(0.0, 0.0)),
        )
        games = (
            {"matchup": "self_play"},
            {"matchup": "history", "recorded_seats": [1], "opponent_policy_id": 11},
            {"matchup": "history", "recorded_seats": [0], "opponent_policy_id": 11},
        )

        report = history_cross_play(trajectories, games)

        self.assertEqual(report["games"], 2)
        self.assertEqual(report["mean_score"], 0.75)
        self.assertEqual(report["wins_draws_losses"], [1, 1, 0])
        self.assertEqual(report["by_opponent"]["11"]["games"], 2)

    def test_empty_pool_plans_only_current_policy_self_play(self):
        current = object()
        tasks, manifest = plan_rollouts(
            update=3,
            current_policy_id=100,
            current_policy=current,
            game_count=10,
            history_pool=HistoryPool(),
        )
        self.assertEqual(len(tasks), 10)
        self.assertEqual({game["matchup"] for game in manifest}, {"self_play"})
        for task in tasks:
            self.assertEqual([seat.policy_id for seat in task.seats], [100, 100])
            self.assertTrue(all(seat.policy is current for seat in task.seats))
            self.assertTrue(all(seat.record for seat in task.seats))

    def test_nonempty_pool_uses_strict_four_to_one_history_schedule(self):
        pool = HistoryPool()
        pool.add_milestone(history_policy(11, 1000))
        pool.add_milestone(history_policy(12, 2000))
        current = object()
        tasks, manifest = plan_rollouts(4, 100, current, 10, pool)

        history_games = [game for game in manifest if game["matchup"] == "history"]
        self.assertEqual([game["game_index"] for game in history_games], [4, 9])
        self.assertTrue(
            all(game["opponent_selection_probability"] == 0.5 for game in history_games)
        )
        for game in history_games:
            task = tasks[game["game_index"]]
            current_seat = game["game_index"] % 2
            self.assertEqual(task.seats[current_seat].policy_id, 100)
            self.assertTrue(task.seats[current_seat].record)
            self.assertFalse(task.seats[1 - current_seat].record)
        repeated = plan_rollouts(4, 100, current, 10, pool)[1]
        self.assertEqual(manifest, repeated)

    def test_pool_preserves_champion_and_seven_latest_milestones(self):
        pool = HistoryPool()
        pool.set_previous_champion(history_policy(1, 0, role="previous_champion"))
        for index in range(2, 12):
            pool.add_milestone(history_policy(index, index * 1000))

        self.assertEqual(len(pool.policies), 8)
        self.assertEqual(pool.previous_champion.policy_id, 1)
        self.assertEqual(
            [policy.policy_id for policy in pool.milestones],
            [5, 6, 7, 8, 9, 10, 11],
        )

    def test_manifest_round_trip_rejects_referenced_policy_hash_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoints/7"
            checkpoint.mkdir(parents=True)
            policy_path = checkpoint / "policy.ts"
            policy_path.write_bytes(b"policy")
            digest = hashlib.sha256(policy_path.read_bytes()).hexdigest()
            pool = HistoryPool()
            pool.add_milestone(
                HistoryPolicy(
                    policy_id=7,
                    checkpoint_id="7" * 64,
                    policy_sha256=digest,
                    relative_checkpoint="checkpoints/7",
                    added_decisions=1000000,
                    role="milestone",
                    policy=object(),
                )
            )
            manifest = pool.manifest()
            loaded = HistoryPool.from_manifest(
                manifest, root, policy_loader=lambda path: path.read_bytes()
            )
            self.assertEqual(loaded.manifest(), manifest)
            self.assertEqual(loaded.milestones[0].policy, b"policy")

            policy_path.write_bytes(b"drift")
            with self.assertRaisesRegex(RuntimeError, "content hash"):
                HistoryPool.from_manifest(
                    manifest, root, policy_loader=lambda path: path.read_bytes()
                )

    def test_only_fixed_validation_evaluated_checkpoint_enters_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoints/update-000004"
            checkpoint.mkdir(parents=True)
            policy_path = checkpoint / "policy.ts"
            policy_path.write_bytes(b"evaluated-policy")
            policy_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
            runtime = {
                "source": {"engine_source_sha256": "1" * 64},
                "schemas": {"chance_scope_registry_sha256": "2" * 64},
                "gates": {"stage2_sha256": "3" * 64},
            }
            checkpoint_id = "a" * 64
            (checkpoint / "manifest.json").write_text(
                json.dumps(
                    {
                        "checkpoint_id": checkpoint_id,
                        "current_policy_decisions": 1000000,
                        "files": {"policy.ts": policy_hash},
                        "runtime": runtime,
                    }
                )
            )
            report = {
                "report_version": 1,
                "evaluation_set": "Validation",
                "candidate": {
                    "checkpoint_id": checkpoint_id,
                    "policy_id": int(checkpoint_id[:16], 16),
                    "policy_sha256": policy_hash,
                    "current_policy_decisions": 1000000,
                },
                "source": runtime["source"],
                "schemas": runtime["schemas"],
                "gates": runtime["gates"],
                "runner": {
                    "chance_scope_registry_sha256": "2" * 64,
                },
                "validation_roots": [30000, 30255],
                "summary": {
                    "pair_count": 256,
                    "game_count": 512,
                    "canonical_result_sha256": "4" * 64,
                },
            }
            report_path = root / "baseline-validation.json"
            report_path.write_text(json.dumps(report))

            policy = evaluated_history_policy(
                checkpoint,
                report_path,
                root,
                policy_loader=lambda path: path.read_bytes(),
            )

            self.assertEqual(policy.checkpoint_id, checkpoint_id)
            self.assertEqual(policy.relative_checkpoint, "checkpoints/update-000004")
            self.assertEqual(policy.policy, b"evaluated-policy")
            report["validation_roots"] = [30000, 30000]
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(RuntimeError, "fixed Validation"):
                evaluated_history_policy(checkpoint, report_path, root)


if __name__ == "__main__":
    unittest.main()
