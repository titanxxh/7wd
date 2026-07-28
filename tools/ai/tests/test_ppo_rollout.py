import json
import math
import os
import statistics
import sys
import tempfile
import unittest
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))
sys.path.insert(0, str(BUILD_DIR / "open_spiel-build/python"))

import pyspiel

import tools.ai.train_ppo as train_ppo_module
from tools.ai.ppo.rollout import (
    Decision,
    GameTrajectory,
    PolicyAssignment,
    RolloutError,
    RolloutTask,
    TorchPolicy,
    UniformPolicy,
    collect_game,
    current_policy_seat,
    iter_validation_cases,
    sample_categorical,
)
from tools.ai.ppo.model import SharedActorCritic
from tools.ai.train_ppo import run_self_play_value_probe


class PpoRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("seven_wonders_duel")

    def test_categorical_sampling_uses_sorted_ids_and_strict_cumulative_boundaries(self):
        actions = [7, 3]
        probabilities = [0.8, 0.2]
        self.assertEqual(sample_categorical(actions, probabilities, 0.0), 3)
        self.assertEqual(sample_categorical(actions, probabilities, 0.2), 7)
        self.assertEqual(sample_categorical(actions, probabilities, 0.999999), 7)

    def test_current_policy_seat_alternates_by_game_id(self):
        self.assertEqual([current_policy_seat(index) for index in range(6)], [0, 1, 0, 1, 0, 1])

    def test_uniform_self_play_collects_a_complete_deterministic_game(self):
        policy = UniformPolicy()
        task = RolloutTask(
            update=0,
            game_index=0,
            seats=(
                PolicyAssignment(100, policy, True),
                PolicyAssignment(100, policy, True),
            ),
        )

        first = collect_game(self.game, task, master_seed=20260714)
        second = collect_game(self.game, task, master_seed=20260714)

        self.assertEqual(first.transcript, second.transcript)
        self.assertEqual(first.returns, second.returns)
        self.assertIn(first.terminal_reason, {"military", "science", "political", "civilian", "draw"})
        self.assertGreater(len(first.decisions), 0)
        self.assertEqual({decision.acting_player for decision in first.decisions}, {0, 1})
        self.assertEqual(first.player_decision_count, len(first.decisions))
        self.assertLessEqual(first.player_decision_count, self.game.max_game_length())
        self.assertLessEqual(len(first.transcript), self.game.max_history_length())
        phases = {decision.phase for decision in first.decisions}
        self.assertIn(9, phases)
        self.assertIn(11, phases)
        self.assertTrue(phases.intersection(range(16, 22)))
        replay = self.game.new_initial_state()
        for _, action in first.transcript:
            replay.apply_action(action)
        terminal_code = json.loads(replay.observation_string(0))["terminal"][0]
        self.assertEqual(
            first.terminal_reason,
            {1: "military", 2: "science", 3: "political", 4: "civilian", 5: "draw"}[
                terminal_code
            ],
        )
        for decision in first.decisions:
            self.assertEqual(decision.information_state.shape, (18134,))
            self.assertEqual(str(decision.information_state.dtype), "torch.int16")
            self.assertIn(decision.action, decision.legal_actions)
            self.assertEqual(decision.target_return, first.returns[decision.acting_player])
            self.assertTrue(math.isfinite(decision.old_log_probability))
            self.assertGreaterEqual(decision.old_value, -1.0)
            self.assertLessEqual(decision.old_value, 1.0)

    def test_different_master_seed_changes_the_transcript(self):
        policy = UniformPolicy()
        task = RolloutTask(
            update=0,
            game_index=7,
            seats=(
                PolicyAssignment(100, policy, True),
                PolicyAssignment(100, policy, True),
            ),
        )
        first = collect_game(self.game, task, master_seed=20260714)
        second = collect_game(self.game, task, master_seed=20260715)
        self.assertNotEqual(first.transcript, second.transcript)

    def test_history_match_records_only_current_policy_decisions(self):
        current = UniformPolicy()
        history = UniformPolicy()
        seat = current_policy_seat(9)
        assignments = [
            PolicyAssignment(55, history, False),
            PolicyAssignment(55, history, False),
        ]
        assignments[seat] = PolicyAssignment(101, current, True)
        trajectory = collect_game(
            self.game,
            RolloutTask(update=3, game_index=9, seats=tuple(assignments)),
            master_seed=20260714,
        )

        self.assertGreater(len(trajectory.decisions), 0)
        self.assertEqual({decision.acting_player for decision in trajectory.decisions}, {seat})
        self.assertEqual({decision.policy_id for decision in trajectory.decisions}, {101})
        self.assertLess(len(trajectory.decisions), trajectory.player_decision_count)

    def test_torch_policy_is_a_frozen_snapshot_with_legal_probabilities(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        policy = TorchPolicy(model)
        information_state = torch.zeros(18134, dtype=torch.int16)
        legal_actions = (0, 7, 4511)

        before = policy.evaluate(information_state, legal_actions)
        with torch.no_grad():
            model.policy_head.bias[0] += 100.0
        after = policy.evaluate(information_state, legal_actions)

        self.assertEqual(before, after)
        self.assertEqual(len(before.probabilities), len(legal_actions))
        self.assertAlmostEqual(math.fsum(before.probabilities), 1.0, places=6)
        self.assertTrue(all(probability > 0.0 for probability in before.probabilities))
        self.assertGreaterEqual(before.value, -1.0)
        self.assertLessEqual(before.value, 1.0)

    def test_self_play_value_probe_writes_repeatable_frozen_policy_evidence(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "value-probe.json"

            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                output,
                game_count=2,
                torch_threads=1,
            )

            self.assertEqual(report, json.loads(output.read_text()))
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(report["parent_bc_checkpoint_id"], "a" * 64)
            self.assertEqual(report["train"]["games"], 2)
            self.assertEqual(report["eval"]["games"], 2)
            self.assertTrue(report["train_eval_task_ids_disjoint"])
            self.assertTrue(report["repeat_exact"])
            self.assertTrue(report["policy_weights_unchanged"])
            self.assertEqual(report["trainable_value_parameters"], 257)
            self.assertFalse(report["checkpoint_created"])

    def test_self_play_value_budget_ladder_exhausts_fixed_rungs_when_train_baseline_is_zero(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path(directory) / "value-budget-ladder.json",
                game_count=1,
                torch_threads=1,
                budget_ladder=True,
            )

        self.assertEqual(report["config"]["optimizer_epoch_ladder"], [4, 8, 16, 32])
        self.assertEqual(report["config"]["train_update_namespace"], 900000)
        self.assertEqual(report["config"]["eval_update_namespace"], 900002)
        self.assertEqual(
            [rung["optimizer_epochs"] for rung in report["rungs"]],
            [4, 8, 16, 32],
        )
        self.assertEqual(report["status"], "no_go")
        self.assertIsNone(report["selected_optimizer_epochs"])

    def test_self_play_independent_value_encoder_keeps_policy_exact_on_fresh_eval(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path(directory) / "independent-value-encoder.json",
                game_count=1,
                torch_threads=1,
                independent_value_encoder=True,
            )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-independent-value-encoder-diagnostic",
        )
        self.assertEqual(report["config"]["eval_update_namespace"], 900003)
        self.assertEqual(report["config"]["optimizer_epochs"], 4)
        self.assertEqual(report["trainable_value_parameters"], 4_708_609)
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertEqual(report["status"], "no_go")

    def test_self_play_independent_value_train_scale_uses_fourfold_train_and_fresh_eval(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path(directory) / "independent-value-train-scale.json",
                game_count=1,
                torch_threads=1,
                independent_value_train_scale=True,
            )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-independent-value-train-scale-diagnostic",
        )
        self.assertEqual(report["config"]["train_game_scale"], 4)
        self.assertEqual(report["config"]["train_games"], 4)
        self.assertEqual(report["config"]["eval_games"], 1)
        self.assertEqual(report["config"]["eval_update_namespace"], 900004)
        self.assertEqual(report["train"]["games"], 4)
        self.assertEqual(report["eval"]["games"], 1)
        self.assertEqual(report["trainable_value_parameters"], 4_708_609)
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertTrue(report["repeat_exact"])

    def test_self_play_bottleneck_value_head_uses_fixed_capacity_and_fresh_eval(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        rng_before = torch.get_rng_state().clone()
        bottleneck = train_ppo_module._BottleneckValueActorCritic(model)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        self.assertEqual(
            torch.count_nonzero(
                bottleneck(torch.zeros((1, 18134)))[1]
            ).item(),
            0,
        )
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path(directory) / "bottleneck-value-head.json",
                game_count=1,
                torch_threads=1,
                bottleneck_value_head=True,
            )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-bottleneck-value-head-diagnostic",
        )
        self.assertEqual(report["config"]["train_game_scale"], 4)
        self.assertEqual(report["config"]["train_games"], 4)
        self.assertEqual(report["config"]["eval_games"], 1)
        self.assertEqual(report["config"]["eval_update_namespace"], 900006)
        self.assertEqual(
            report["config"]["constant_baseline"],
            "split_local_by_seat",
        )
        self.assertEqual(
            report["config"]["value_head"]["hidden_layers"],
            [64],
        )
        self.assertEqual(report["trainable_value_parameters"], 16_513)
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertTrue(report["repeat_exact"])

    def test_self_play_value_shrinkage_calibration_reports_per_seat_affine_and_strata(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path(directory) / "value-shrinkage-calibration.json",
                game_count=1,
                torch_threads=1,
                shrinkage_calibration=True,
            )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-value-shrinkage-calibration-diagnostic",
        )
        self.assertEqual(report["config"]["eval_update_namespace"], 900008)
        self.assertEqual(report["config"]["train_game_scale"], 4)
        self.assertEqual(report["config"]["train_games"], 4)
        self.assertEqual(
            report["config"]["calibration"],
            "per_seat_affine_closed_form_train_only",
        )
        self.assertEqual(report["trainable_value_parameters"], 4_708_609)
        calibration = report["calibration"]
        for seat in ("0", "1"):
            self.assertTrue(math.isfinite(calibration["alpha"][seat]))
            self.assertTrue(math.isfinite(calibration["beta"][seat]))
        strata = report["eval_stratified"]
        self.assertEqual(
            sorted(strata["by_progress_quartile"]),
            ["q1", "q2", "q3", "q4"],
        )
        self.assertTrue(strata["by_age"])
        for values in strata["by_progress_quartile"].values():
            self.assertGreaterEqual(values["count"], 0)
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertTrue(report["repeat_exact"])

    def test_self_play_value_probe_rejects_combined_diagnostic_modes(self):
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with self.assertRaises(ValueError):
            run_self_play_value_probe(
                self.game,
                model,
                parent,
                Path("unused.json"),
                game_count=1,
                torch_threads=1,
                shrinkage_calibration=True,
                independent_value_train_scale=True,
            )

    def test_torch_policy_temperature_sharpens_distribution(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        information_state = torch.zeros(18134, dtype=torch.int16)
        legal_actions = (0, 7, 4511)
        default = TorchPolicy(model).evaluate(
            information_state, legal_actions
        )
        explicit = TorchPolicy(model, temperature=1.0).evaluate(
            information_state, legal_actions
        )
        cold = TorchPolicy(model, temperature=0.25).evaluate(
            information_state, legal_actions
        )

        self.assertEqual(default, explicit)
        self.assertGreater(
            max(cold.probabilities), max(default.probabilities)
        )
        self.assertAlmostEqual(math.fsum(cold.probabilities), 1.0, places=6)
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(RolloutError):
                TorchPolicy(model, temperature=invalid)

    def test_streaming_value_warmup_contract_constants_are_frozen(self):
        self.assertEqual(train_ppo_module.STREAMING_TRAIN_UPDATE_BASE, 910000)
        self.assertEqual(
            train_ppo_module.STREAMING_BUDGET_RUNGS, (8, 16, 32, 64)
        )
        self.assertEqual(
            train_ppo_module.STREAMING_EVAL_UPDATES,
            {
                8: (919910, 919911),
                16: (919920, 919921),
                32: (919930, 919931),
                64: (919940, 919941),
            },
        )

    def test_streaming_value_warmup_runs_rungs_with_paired_eval_and_fresh_curve(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = train_ppo_module.run_streaming_value_warmup_probe(
                self.game,
                model,
                parent,
                Path(directory) / "streaming-value-warmup.json",
                game_count=1,
                torch_threads=1,
                budget_rungs=(1, 2),
                eval_updates={1: (919910, 919911), 2: (919920, 919921)},
            )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-streaming-value-warmup-diagnostic",
        )
        self.assertEqual(report["config"]["train_update_base"], 910000)
        self.assertEqual(report["config"]["optimizer_epochs_per_batch"], 1)
        self.assertEqual(
            report["config"]["constant_baseline"], "split_local_by_seat"
        )
        self.assertEqual(report["trainable_value_parameters"], 4_708_609)
        self.assertEqual(len(report["fresh_curve"]), report["completed_updates"])
        for point in report["fresh_curve"]:
            self.assertTrue(math.isfinite(point["value_mse"]))
            self.assertTrue(
                math.isfinite(point["seat_constant_value_mse"])
            )
        for rung in report["rungs"]:
            self.assertEqual(len(rung["evaluations"]), 2)
            self.assertEqual(
                rung["gate_passed"],
                all(
                    evaluation["gate_passed"]
                    for evaluation in rung["evaluations"]
                ),
            )
        if report["status"] == "go":
            self.assertEqual(
                report["selected_rung"],
                report["rungs"][-1]["cumulative_updates"],
            )
        else:
            self.assertIsNone(report["selected_rung"])
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertTrue(report["train_eval_task_ids_disjoint"])
        self.assertTrue(report["repeat_exact"])
        self.assertFalse(report["checkpoint_created"])

    def test_replay_value_loader_reads_only_parent_train_split(self):
        train = (object(), object())
        games = {"train": object(), "holdout": object()}
        contract = {
            "dataset_sha256": "d" * 64,
            "holdout_game_ids": ("holdout",),
            "manifest_sha256": "m" * 64,
            "split_version": "v1",
            "train_counts": {"games": 1, "groups": 1, "samples": 2},
            "train_game_ids": ("train",),
        }
        parent = {
            "dataset": {
                "contracts": {"training_manifest_sha256": "m" * 64},
                "train_counts": contract["train_counts"],
                "train_game_ids": ["train"],
            }
        }
        with (
            patch.object(
                train_ppo_module,
                "_read_corpus_manifest",
                return_value=({}, games, contract),
            ),
            patch.object(
                train_ppo_module,
                "_load_split",
                return_value=train,
            ) as load_split,
            patch.object(
                train_ppo_module,
                "_replay_value_trajectories",
                return_value=("trajectory",),
            ),
        ):
            trajectories, loaded = (
                train_ppo_module._load_replay_value_train(
                    Path("corpus/manifest.json"),
                    parent,
                    7,
                )
            )

        self.assertEqual(trajectories, ("trajectory",))
        self.assertFalse(loaded["formal_heldout_samples_read"])
        self.assertEqual(load_split.call_count, 1)
        self.assertEqual(load_split.call_args.args[1], ("train",))

    def test_replay_independent_value_pretraining_uses_fresh_self_play_gate(self):
        torch.manual_seed(20260714)
        model = SharedActorCritic()
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.zero_()
        parent = {
            "algorithm_id": "behavior_cloning_policy_only_v1",
            "checkpoint_id": "a" * 64,
        }
        state = torch.zeros(18134, dtype=torch.int16)
        replay = (
            GameTrajectory(
                task_id=("replay", 0),
                game_id=0,
                decisions=tuple(
                    Decision(
                        information_state=state.clone(),
                        legal_actions=(0, 1),
                        action=seat,
                        old_log_probability=0.0,
                        old_value=0.0,
                        acting_player=seat,
                        phase=2,
                        age=0,
                        policy_id=0,
                        game_id=0,
                        decision_index=seat,
                        target_return=1.0 if seat == 0 else -1.0,
                    )
                    for seat in (0, 1)
                ),
                returns=(1.0, -1.0),
                terminal_reason="civilian",
                transcript=(),
                chance_count=0,
                player_decision_count=2,
            ),
        )
        corpus = {
            "dataset_sha256": "d" * 64,
            "formal_heldout_samples_read": False,
            "games": 1,
            "groups": 1,
            "manifest_sha256": "m" * 64,
            "samples": 2,
            "split_version": "v1",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "replay-value.json"
            with patch.object(
                train_ppo_module,
                "_load_replay_value_train",
                return_value=(replay, corpus),
            ):
                report = train_ppo_module.run_replay_value_probe(
                    self.game,
                    model,
                    parent,
                    Path("corpus/manifest.json"),
                    output,
                    game_count=1,
                    torch_threads=1,
                )

        self.assertEqual(
            report["kind"],
            "frozen-bc-policy-replay-independent-value-pretrain-diagnostic",
        )
        self.assertEqual(report["config"]["eval_update_namespace"], 900005)
        self.assertEqual(
            report["config"]["constant_baseline"],
            "split_local_by_seat",
        )
        self.assertEqual(report["replay_train"]["games"], 1)
        self.assertEqual(report["eval"]["games"], 1)
        self.assertFalse(report["formal_replay_heldout_samples_read"])
        self.assertEqual(report["trainable_value_parameters"], 4_708_609)
        self.assertTrue(report["policy_weights_unchanged"])
        self.assertTrue(report["repeat_exact"])

    def test_fresh_torch_policy_is_not_saturated_on_fixed_full_game_states(self):
        uniform = UniformPolicy()
        trajectory = collect_game(
            self.game,
            RolloutTask(
                0,
                0,
                (
                    PolicyAssignment(0, uniform, True),
                    PolicyAssignment(0, uniform, True),
                ),
            ),
        )
        torch.manual_seed(20260714)
        policy = TorchPolicy(SharedActorCritic())
        outputs = [
            policy.evaluate(decision.information_state, decision.legal_actions)
            for decision in trajectory.decisions
        ]
        entropies = [
            -math.fsum(
                probability * math.log(probability)
                for probability in output.probabilities
                if probability > 0.0
            )
            for output in outputs
        ]
        self.assertGreater(statistics.median(entropies), 0.5)
        self.assertLess(
            statistics.median(max(output.probabilities) for output in outputs), 0.9
        )
        self.assertLess(statistics.median(abs(output.value) for output in outputs), 0.9)

    def test_validation_cases_use_only_reserved_roots_and_sorted_action_ids(self):
        cases = list(islice(iter_validation_cases(self.game, 3), 3))
        self.assertEqual(len(cases), 3)
        for root_seed, decision_index, state, legal_actions in cases:
            self.assertEqual(root_seed, 30000)
            self.assertGreaterEqual(decision_index, 0)
            self.assertEqual(state.shape, (18134,))
            self.assertEqual(legal_actions, tuple(sorted(legal_actions)))


if __name__ == "__main__":
    unittest.main()
