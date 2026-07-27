import copy
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.ppo.checkpoint import (
    CheckpointError,
    export_torchscript,
    load_checkpoint,
    save_checkpoint,
    validate_torchscript_parity,
)
from tools.ai.ppo.learner import PpoLearner
from tools.ai.ppo.model import ACTION_COUNT, INFORMATION_STATE_SIZE, MaskedPolicy, SharedActorCritic
from tools.ai.ppo.rollout import Decision, GameTrajectory
from tools.ai.train_ppo import run_training
from tools.ai.evaluate_ppo import run_parity, run_validation_report


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))


def runtime_contract():
    return {
        "contract_version": 1,
        "python": {"version": "3.11.2"},
        "platform": {"machine": "x86_64"},
        "torch": {"version": "2.9.0+cpu", "cuda_available": False},
        "toolchain": {
            "c_compiler": "clang-17",
            "cxx_compiler": "clang++-17",
            "build_type": "Release",
        },
        "pyspiel": {
            "game": "seven_wonders_duel",
            "module_path": "/tmp/build/open_spiel-build/python/pyspiel.so",
            "num_distinct_actions": 4512,
            "information_state_tensor_size": 18134,
            "max_game_length": 512,
            "max_history_length": 1024,
        },
        "schemas": {
            "valid": True,
            "schema_version": 1,
            "action_count": 4506,
            "action_sha256": "a" * 64,
            "material_sha256": "b" * 64,
            "wonder_contract_sha256": "c" * 64,
            "chance_scope_registry_sha256": "3" * 64,
        },
        "dependencies": {
            "lock_sha256": "d" * 64,
            "lock_matches_environment": True,
            "installed": ["torch==2.9.0+cpu"],
        },
        "source": {
            "engine_commit": "e" * 40,
            "engine_source_sha256": "1" * 64,
            "open_spiel_commit": "6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f",
            "training_source_sha256": "2" * 64,
        },
        "gates": {"stage2_sha256": "f" * 64, "stage3_sha256": "0" * 64},
    }


def trajectory(update, game_index):
    decisions = []
    for offset in range(2):
        state = torch.zeros(INFORMATION_STATE_SIZE, dtype=torch.int16)
        state[0] = update * 10 + offset
        player = offset
        decisions.append(
            Decision(
                information_state=state,
                legal_actions=(0, 1),
                action=offset,
                old_log_probability=math.log(0.5),
                old_value=0.0,
                acting_player=player,
                phase=6,
                age=1,
                policy_id=update,
                game_id=(update << 32) | game_index,
                decision_index=offset,
                target_return=1.0 if player == 0 else -1.0,
            )
        )
    return GameTrajectory(
        task_id=(update, game_index),
        game_id=(update << 32) | game_index,
        decisions=tuple(decisions),
        returns=(1.0, -1.0),
        terminal_reason="civilian",
        transcript=(("chance", 0), ("player0", 0), ("player1", 1)),
        chance_count=1,
        player_decision_count=2,
    )


class PpoCheckpointTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_torchscript_matches_python_masked_policy(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic().eval()
        states = torch.zeros(3, INFORMATION_STATE_SIZE)
        states[1, 0] = 7
        states[2, 1] = 11
        masks = torch.zeros(3, ACTION_COUNT, dtype=torch.bool)
        masks[0, [0, 1]] = True
        masks[1, [7, 4511]] = True
        masks[2, [3, 9, 100]] = True

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "policy.ts"
            export_torchscript(model, output)
            scripted = torch.jit.load(str(output))
            expected = MaskedPolicy(model)(states, masks)
            actual = scripted(states, masks)

        self.assertTrue(torch.equal(expected[1], actual[1]))
        self.assertLessEqual(torch.max(torch.abs(expected[0] - actual[0])).item(), 1e-6)
        self.assertTrue(torch.equal(torch.argsort(expected[0]), torch.argsort(actual[0])))

    def test_torchscript_parity_report_is_hashable_and_action_ordered(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic().eval()
        cases = []
        for index, legal_actions in enumerate(((0, 1), (7, 4511), (3, 9, 100))):
            state = torch.zeros(INFORMATION_STATE_SIZE, dtype=torch.int16)
            state[index] = index + 1
            cases.append((30000, index, state, legal_actions))
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.ts"
            export_torchscript(model, policy_path)
            report = validate_torchscript_parity(
                model, policy_path, cases, expected_count=3
            )

        self.assertEqual(report["state_count"], 3)
        self.assertLessEqual(report["max_probability_error"], 1e-6)
        self.assertLessEqual(report["max_value_error"], 1e-6)
        self.assertEqual(report["illegal_probability_mass"], 0.0)
        self.assertTrue(report["action_ordering_exact"])
        self.assertRegex(report["cases_sha256"], r"^[0-9a-f]{64}$")

    def test_checkpoint_is_atomic_complete_and_loadable(self):
        torch.manual_seed(20260714)
        learner = PpoLearner(SharedActorCritic(), torch_threads=2)
        learner.update((trajectory(0, 0),))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "checkpoint"
            history_pool = {
                "previous_champion": None,
                "milestones": [
                    {
                        "policy_id": 7,
                        "checkpoint_id": "7" * 64,
                        "policy_sha256": "8" * 64,
                        "relative_checkpoint": "checkpoints/7",
                        "added_decisions": 1000000,
                        "role": "milestone",
                    }
                ],
            }
            rollout_manifest = [
                {
                    "game_id": 0,
                    "game_index": 0,
                    "matchup": "self_play",
                    "seat_policy_ids": [0, 0],
                    "recorded_seats": [0, 1],
                    "opponent_selection_probability": None,
                }
            ]
            manifest = save_checkpoint(
                learner,
                target,
                runtime_contract(),
                history_pool=history_pool,
                rollout_manifest=rollout_manifest,
            )
            self.assertEqual(
                sorted(path.name for path in target.iterdir()),
                ["manifest.json", "policy.ts", "training.pt"],
            )
            self.assertEqual(json.loads((target / "manifest.json").read_text()), manifest)
            self.assertEqual(manifest["algorithm_id"], "masked_ppo")
            self.assertEqual(manifest["update"], 1)
            self.assertEqual(manifest["complete_games"], 1)
            self.assertEqual(manifest["current_policy_decisions"], 2)
            self.assertEqual(manifest["config"]["torch_threads"], 2)
            self.assertEqual(manifest["history_pool"], history_pool)
            self.assertEqual(manifest["last_rollout"], rollout_manifest)
            self.assertRegex(manifest["checkpoint_id"], r"^[0-9a-f]{64}$")

            restored = load_checkpoint(target, runtime_contract())
            self.assertEqual(restored.update_index, learner.update_index)
            self.assertEqual(restored.torch_threads, 2)
            self.assertEqual(restored.complete_games, learner.complete_games)
            self.assertEqual(
                restored.current_policy_decisions, learner.current_policy_decisions
            )
            self.assertEqual(restored.history_pool_manifest, history_pool)
            self.assertEqual(restored.last_rollout_manifest, rollout_manifest)
            for expected, actual in zip(
                learner.model.parameters(), restored.model.parameters()
            ):
                self.assertTrue(torch.equal(expected, actual))
            with self.assertRaisesRegex(CheckpointError, "already exists"):
                save_checkpoint(learner, target, runtime_contract())

    def test_corruption_and_runtime_drift_are_rejected(self):
        learner = PpoLearner(SharedActorCritic())
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "checkpoint"
            save_checkpoint(learner, target, runtime_contract())
            drifted = copy.deepcopy(runtime_contract())
            drifted["schemas"]["action_sha256"] = "1" * 64
            with self.assertRaisesRegex(CheckpointError, "runtime contract"):
                load_checkpoint(target, drifted)

            training_path = target / "training.pt"
            data = bytearray(training_path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            training_path.write_bytes(data)
            with self.assertRaisesRegex(CheckpointError, "content hash"):
                load_checkpoint(target, runtime_contract())

    def test_two_updates_match_save_resume_checkpoint_hash(self):
        torch.manual_seed(20260714)
        initial = SharedActorCritic().state_dict()

        continuous = PpoLearner(SharedActorCritic())
        continuous.model.load_state_dict(initial)
        continuous.update((trajectory(0, 0),))
        continuous.update((trajectory(1, 0),))

        interrupted = PpoLearner(SharedActorCritic())
        interrupted.model.load_state_dict(initial)
        interrupted.update((trajectory(0, 0),))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_checkpoint(interrupted, root / "mid", runtime_contract())
            resumed = load_checkpoint(root / "mid", runtime_contract())
            resumed.update((trajectory(1, 0),))
            continuous_manifest = save_checkpoint(
                continuous, root / "continuous", runtime_contract()
            )
            resumed_manifest = save_checkpoint(
                resumed, root / "resumed", runtime_contract()
            )

        self.assertEqual(
            continuous_manifest["checkpoint_id"], resumed_manifest["checkpoint_id"]
        )

    def test_training_entrypoint_checkpoints_then_resumes_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "training"
            with contextlib.redirect_stdout(io.StringIO()):
                first = run_training(
                    ROOT,
                    BUILD_DIR,
                    output,
                    target_decisions=1,
                    game_count=1,
                )
            first_checkpoint = output / "checkpoints/update-000001"
            self.assertTrue((first_checkpoint / "manifest.json").is_file())
            first_metrics = (output / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(first_metrics), 1)
            self.assertEqual(
                json.loads(first_metrics[0])["checkpoint_id"],
                json.loads((first_checkpoint / "manifest.json").read_text())[
                    "checkpoint_id"
                ],
            )
            first_manifest = json.loads(
                (first_checkpoint / "manifest.json").read_text()
            )
            evaluation = output / "baseline-validation.json"
            evaluation.write_text(
                json.dumps(
                    {
                        "report_version": 1,
                        "evaluation_set": "Validation",
                        "candidate": {
                            "checkpoint_id": first_manifest["checkpoint_id"],
                            "policy_id": int(first_manifest["checkpoint_id"][:16], 16),
                            "policy_sha256": first_manifest["files"]["policy.ts"],
                            "current_policy_decisions": first_manifest[
                                "current_policy_decisions"
                            ],
                        },
                        "source": first_manifest["runtime"]["source"],
                        "schemas": first_manifest["runtime"]["schemas"],
                        "gates": first_manifest["runtime"]["gates"],
                        "runner": {
                            "chance_scope_registry_sha256": first_manifest["runtime"][
                                "schemas"
                            ]["chance_scope_registry_sha256"]
                        },
                        "validation_roots": [31664, 31919],
                        "summary": {
                            "pair_count": 256,
                            "game_count": 512,
                            "canonical_result_sha256": "4" * 64,
                        },
                    }
                )
            )

            with contextlib.redirect_stdout(io.StringIO()):
                resumed = run_training(
                    ROOT,
                    BUILD_DIR,
                    output,
                    target_decisions=first.current_policy_decisions + 1,
                    resume=first_checkpoint,
                    game_count=1,
                    evaluated_milestones=((first_checkpoint, evaluation),),
                )
            self.assertEqual(resumed.update_index, 2)
            self.assertTrue(
                (output / "checkpoints/update-000002/manifest.json").is_file()
            )
            self.assertEqual(
                len((output / "metrics.jsonl").read_text().splitlines()), 2
            )
            second_manifest = json.loads(
                (output / "checkpoints/update-000002/manifest.json").read_text()
            )
            self.assertEqual(
                second_manifest["history_pool"]["milestones"][0]["checkpoint_id"],
                first_manifest["checkpoint_id"],
            )

    def test_parity_entrypoint_writes_a_checkpoint_bound_report(self):
        from tools.ai.ppo.contract import collect_runtime

        runtime = collect_runtime(ROOT, BUILD_DIR)
        learner = PpoLearner(SharedActorCritic())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            output = root / "parity.json"
            manifest = save_checkpoint(learner, checkpoint, runtime)
            report = run_parity(
                ROOT,
                BUILD_DIR,
                checkpoint,
                output,
                state_count=3,
            )

            self.assertEqual(json.loads(output.read_text()), report)
            self.assertEqual(report["checkpoint_id"], manifest["checkpoint_id"])
            self.assertEqual(report["state_count"], 3)
            self.assertEqual(report["validation_roots"], [30000, 30255])

    def test_validation_entrypoint_writes_a_checkpoint_bound_report(self):
        from tools.ai.ppo.contract import collect_runtime

        runtime = collect_runtime(ROOT, BUILD_DIR)
        learner = PpoLearner(SharedActorCritic())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            output = root / "validation.json"
            repeat_output = root / "validation-repeat.json"
            manifest = save_checkpoint(learner, checkpoint, runtime)
            report = run_validation_report(
                ROOT,
                BUILD_DIR,
                checkpoint,
                output,
                BUILD_DIR / "duel_evaluation_runner",
                opponent="uniform",
                root_count=1,
            )
            repeat = run_validation_report(
                ROOT,
                BUILD_DIR,
                checkpoint,
                repeat_output,
                BUILD_DIR / "duel_evaluation_runner",
                opponent="uniform",
                root_count=1,
            )

            self.assertEqual(json.loads(output.read_text()), report)
            self.assertEqual(report["candidate"]["checkpoint_id"], manifest["checkpoint_id"])
            self.assertEqual(report["candidate"]["policy_sha256"], manifest["files"]["policy.ts"])
            self.assertEqual(report["opponent"]["kind"], "uniform_random")
            self.assertEqual(report["validation_roots"], [31664, 31664])
            self.assertEqual(report["summary"]["pair_count"], 1)
            self.assertEqual(len(report["games"]), 2)
            self.assertGreater(report["runner"]["peak_rss_kb"], 0)
            self.assertEqual(
                report["summary"]["canonical_result_sha256"],
                repeat["summary"]["canonical_result_sha256"],
            )
            self.assertEqual(
                report["source"]["engine_source_sha256"],
                runtime["source"]["engine_source_sha256"],
            )

    def test_validation_entrypoint_runs_checkpoint_cross_play(self):
        from tools.ai.ppo.contract import collect_runtime

        runtime = collect_runtime(ROOT, BUILD_DIR)
        torch.manual_seed(1)
        candidate = PpoLearner(SharedActorCritic())
        torch.manual_seed(2)
        opponent = PpoLearner(SharedActorCritic())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_checkpoint = root / "candidate"
            opponent_checkpoint = root / "opponent"
            output = root / "cross-play.json"
            save_checkpoint(candidate, candidate_checkpoint, runtime)
            opponent_manifest = save_checkpoint(opponent, opponent_checkpoint, runtime)

            report = run_validation_report(
                ROOT,
                BUILD_DIR,
                candidate_checkpoint,
                output,
                BUILD_DIR / "duel_evaluation_runner",
                opponent=opponent_checkpoint,
                root_count=1,
            )

            self.assertEqual(report["opponent"]["kind"], "checkpoint")
            self.assertEqual(
                report["opponent"]["checkpoint_id"],
                opponent_manifest["checkpoint_id"],
            )
            self.assertEqual(report["summary"]["pair_count"], 1)


if __name__ == "__main__":
    unittest.main()
