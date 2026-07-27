import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

import tools.ai.train_bc as train_bc_module
from tools.ai.ppo.checkpoint import (
    _canonical_hash,
    _logical_hash,
    load_checkpoint,
    save_checkpoint,
)
from tools.ai.ppo.learner import LEARNING_RATE, PpoLearner
from tools.ai.ppo.model import SharedActorCritic
from tools.ai.train_bc import (
    BcError,
    evaluate,
    load_bc_checkpoint,
    load_corpus,
    save_bc_checkpoint,
    train_epoch,
    training_config,
)


def _write_corpus(root, conflicting_masks=False):
    games = []
    rows = []
    for index, split in enumerate(("bc_train", "bc_holdout")):
        game_id = f"{index + 1:064x}"
        group_id = f"{index + 3:064x}"
        state = [0] * 18134
        state[0] = 1 if index == 0 or conflicting_masks else 2
        legal = [0, 1] if index == 0 or not conflicting_masks else [0, 2]
        row = {
            "action_family": "actionSelectWonder",
            "actor": index,
            "age": 0,
            "decision_index": 0,
            "expert_action_id": legal[-1],
            "game_id": game_id,
            "information_state": state,
            "legal_action_ids": legal,
            "phase": 2,
            "target_return": 1 if index == 0 else -1,
            "terminal": "civilian",
        }
        payload = (
            json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            + "\n"
        ).encode()
        relative = f"games/{game_id}.jsonl"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        game = {
            "dataset_bytes": len(payload),
            "dataset_file": relative,
            "dataset_sha256": hashlib.sha256(payload).hexdigest(),
            "game_id": game_id,
            "group_id": group_id,
            "samples": 1,
            "split": split,
            "terminal": "civilian",
        }
        games.append(game)
        rows.append((game_id, group_id))
    dataset_files = [
        {
            "game_id": game["game_id"],
            "dataset_file": game["dataset_file"],
            "dataset_sha256": game["dataset_sha256"],
        }
        for game in games
    ]
    counts = {"games": 1, "groups": 1, "samples": 1}
    manifest = {
        "contracts": {
            "action_count": 4506,
            "action_registry_sha256": "a" * 64,
            "schema_version": 1,
        },
        "corpus_schema_version": 1,
        "dataset": {
            "counts": {"games": 2, "groups": 2, "samples": 2},
            "dataset_bytes": sum(game["dataset_bytes"] for game in games),
            "dataset_sha256": _canonical_hash(dataset_files),
            "format": "per-game-jsonl-v1",
            "games": games,
            "schema": {
                "expert_action_id": "int32",
                "information_state": {"dtype": "int16", "shape": [18134]},
                "legal_action_ids": "sorted-unique-int32",
                "target_return": [-1, 0, 1],
                "weight": "one-per-real-expert-decision",
            },
        },
        "split": {
            "bc_holdout": {
                "counts": counts,
                "game_ids": [rows[1][0]],
                "group_ids": [rows[1][1]],
            },
            "bc_train": {
                "counts": counts,
                "game_ids": [rows[0][0]],
                "group_ids": [rows[0][1]],
            },
            "subsets": {
                "32": {
                    "counts": counts,
                    "game_ids": [rows[0][0]],
                    "group_ids": [rows[0][1]],
                    "target_games": 32,
                }
            },
            "version": "unordered-matchup-hmac-prefix-90-10-v1",
        },
    }
    manifest["manifest_sha256"] = _canonical_hash(manifest)
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class BcTrainingTest(unittest.TestCase):
    def test_fixed_policy_only_recovery_delays_holdout_until_repeat(self):
        diagnostic = training_config(1, policy_only=True)
        fixed = training_config(1, policy_only=True, fixed_epochs=2)
        expected = json.loads(json.dumps(diagnostic))
        expected["budget"] = {
            "max_epochs": 2,
            "early_stopping_patience": 0,
            "selection": "fixed_epoch_from_diagnostic",
            "tie_break": "not_applicable",
            "train_only_repeats_before_heldout": 2,
        }
        self.assertEqual(fixed, expected)
        for arguments in (
            {"fixed_epochs": 2},
            {"policy_only": True, "fixed_epochs": 0},
            {"policy_only": True, "fixed_epochs": True},
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(BcError, "fixed epochs"):
                    training_config(1, **arguments)

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus_path = _write_corpus(root / "corpus")
            corpus = json.loads(corpus_path.read_text())
            corpus["recovery_contract"] = {
                "fixed_epochs": 2,
                "heldout_content_policy": (
                    "load_once_after_two_exact_train_only_runs"
                ),
                "kind": "policy_only_fixed_epoch_recovery",
            }
            corpus.pop("manifest_sha256")
            corpus["manifest_sha256"] = _canonical_hash(corpus)
            corpus_path.write_text(json.dumps(corpus))
            mismatch_events = []
            mismatch_calls = 0
            events = []
            original_load = train_bc_module._load_split
            original_train = train_bc_module._train_fixed_policy_only
            original_evaluate = train_bc_module.evaluate

            def mismatch_load(root, game_ids, games_by_id, observed_masks):
                mismatch_events.append(
                    f"load_{games_by_id[game_ids[0]]['split']}"
                )
                return original_load(
                    root, game_ids, games_by_id, observed_masks
                )

            def mismatching_train(*arguments, **keywords):
                nonlocal mismatch_calls
                mismatch_calls += 1
                model, history = original_train(*arguments, **keywords)
                if mismatch_calls == 2:
                    with torch.no_grad():
                        next(model.parameters()).view(-1)[0] += 1
                return model, history

            with (
                patch.object(
                    train_bc_module, "_load_split", side_effect=mismatch_load
                ),
                patch.object(
                    train_bc_module,
                    "_train_fixed_policy_only",
                    side_effect=mismatching_train,
                ),
            ):
                with self.assertRaisesRegex(
                    BcError, "pre-heldout repeat mismatch"
                ):
                    train_bc_module.run_fixed_policy_only_recovery(
                        corpus_path,
                        "32",
                        root / "mismatch-checkpoint",
                        1,
                        2,
                    )
            self.assertEqual(mismatch_events, ["load_bc_train"])

            def recording_load(root, game_ids, games_by_id, observed_masks):
                events.append(f"load_{games_by_id[game_ids[0]]['split']}")
                return original_load(
                    root, game_ids, games_by_id, observed_masks
                )

            def recording_train(*arguments, **keywords):
                events.append("train")
                return original_train(*arguments, **keywords)

            def recording_evaluate(*arguments, **keywords):
                events.append("evaluate")
                metrics = original_evaluate(*arguments, **keywords)
                metrics["decision_micro"]["masked_nll"] = 0.0
                return metrics

            with (
                patch.object(
                    train_bc_module, "_load_split", side_effect=recording_load
                ),
                patch.object(
                    train_bc_module,
                    "_train_fixed_policy_only",
                    side_effect=recording_train,
                ),
                patch.object(
                    train_bc_module,
                    "evaluate",
                    side_effect=recording_evaluate,
                ),
            ):
                manifest = train_bc_module.run_fixed_policy_only_recovery(
                    corpus_path,
                    "32",
                    root / "checkpoint",
                    1,
                    2,
                )
            self.assertEqual(
                events,
                [
                    "load_bc_train",
                    "train",
                    "train",
                    "load_bc_holdout",
                    "evaluate",
                ],
            )
            self.assertTrue(
                manifest["heldout_metrics"]["recovery_gate"][
                    "preheldout_repeat_exact"
                ]
            )
            restored, restored_manifest = load_bc_checkpoint(
                root / "checkpoint"
            )
            self.assertEqual(
                restored_manifest["config"]["budget"], expected["budget"]
            )
            for value in restored.value_head.state_dict().values():
                self.assertEqual(torch.count_nonzero(value).item(), 0)

    def test_policy_only_contract_and_zero_value_handoff(self):
        baseline = training_config(24)
        policy_only = training_config(24, policy_only=True)
        expected = json.loads(json.dumps(baseline))
        expected["objective"]["value"] = "not_trained_zeroed_for_fresh_ppo"
        expected["objective"]["value_coefficient"] = 0.0
        self.assertEqual(policy_only, expected)

        torch.set_num_threads(1)
        torch.manual_seed(20260714)
        with tempfile.TemporaryDirectory() as directory:
            corpus_path = _write_corpus(Path(directory))
            train, _, _ = load_corpus(corpus_path, "32")
            model = SharedActorCritic()
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            before = {
                name: value.detach().clone()
                for name, value in model.value_head.state_dict().items()
            }
            train_epoch(model, optimizer, train, 1, policy_only=True)
            for name, value in model.value_head.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]))
            train_bc_module._zero_value_head(model)
            for value in model.value_head.state_dict().values():
                self.assertEqual(torch.count_nonzero(value).item(), 0)

    def test_frozen_policy_value_head_probe_repeats_exactly(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus_path = _write_corpus(root / "corpus")
            corpus = json.loads(corpus_path.read_text())
            corpus["diagnostic_contract"] = {
                "candidate_use": "forbidden",
                "kind": "bc_train_only_value_repro",
                "source_domain": "v1_bc_train_only",
            }
            corpus.pop("manifest_sha256")
            corpus["manifest_sha256"] = _canonical_hash(corpus)
            corpus_path.write_text(json.dumps(corpus))
            output = root / "value-head-probe.json"

            report = train_bc_module.run_value_head_probe(
                corpus_path,
                "32",
                output,
                1,
            )

            self.assertEqual(report, json.loads(output.read_text()))
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(report["candidate_use"], "forbidden_diagnostic_only")
            self.assertFalse(report["checkpoint_created"])
            self.assertTrue(report["repeat_exact"])
            self.assertTrue(report["policy_weights_unchanged"])
            self.assertEqual(report["trainable_value_parameters"], 257)
            self.assertEqual(report["status"], "go")
            self.assertLess(
                report["selected"]["heldout_value_mse"],
                report["constant_value_baseline"]["heldout_value_mse"],
            )

    def test_weight_decay_contract_is_additive_and_validated(self):
        baseline = training_config(24)
        self.assertEqual(
            _canonical_hash(baseline),
            "e02f06d843c1e5b6766cece9298ccd500d53b4882804c14efca3ee91a8effea7",
        )
        regularized = training_config(24, 0.0001)
        expected = json.loads(json.dumps(baseline))
        expected["optimizer"]["weight_decay"] = 0.0001
        self.assertEqual(regularized, expected)
        for invalid in (-1.0, float("nan"), float("inf"), True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(BcError, "weight decay"):
                    training_config(24, invalid)

    def test_corpus_training_checkpoint_and_fresh_ppo_handoff(self):
        torch.set_num_threads(1)
        torch.manual_seed(20260714)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus_path = _write_corpus(root / "corpus")
            train, holdout, contract = load_corpus(corpus_path, "32")
            model = SharedActorCritic()
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            train_metrics = train_epoch(model, optimizer, train, 1)
            heldout_metrics = evaluate(model, holdout)
            self.assertEqual(train_metrics["illegal_probability_mass"], 0.0)
            self.assertEqual(heldout_metrics["illegal_probability_mass"], 0.0)

            invalid = replace(
                train,
                expert_actions=torch.tensor([2], dtype=torch.int64),
            )
            model_hash = _logical_hash(model.state_dict())
            optimizer_hash = _logical_hash(optimizer.state_dict())
            with self.assertRaises(BcError):
                train_epoch(model, optimizer, invalid, 2)
            self.assertEqual(_logical_hash(model.state_dict()), model_hash)
            self.assertEqual(_logical_hash(optimizer.state_dict()), optimizer_hash)

            metrics = {
                **heldout_metrics,
                "constant_value_baseline": {
                    "train_mean_return": 1.0,
                    "heldout_value_mse": 4.0,
                    "selected_model_value_mse": heldout_metrics["decision_micro"][
                        "value_mse"
                    ],
                    "strictly_better": True,
                },
            }
            first = save_bc_checkpoint(
                model,
                root / "bc-first",
                contract,
                1,
                metrics,
                [{"epoch": 1, "train": train_metrics}],
                1,
            )
            second = save_bc_checkpoint(
                model,
                root / "bc-second",
                contract,
                1,
                metrics,
                [{"epoch": 1, "train": train_metrics}],
                1,
            )
            self.assertEqual(first["checkpoint_id"], second["checkpoint_id"])
            restored, restored_manifest = load_bc_checkpoint(root / "bc-first")
            self.assertEqual(restored_manifest["checkpoint_id"], first["checkpoint_id"])
            for expected, actual in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(expected, actual))

            learner = PpoLearner(
                restored,
                torch_threads=1,
                parent_bc_checkpoint_id=first["checkpoint_id"],
            )
            self.assertEqual(learner.optimizer.state, {})
            self.assertEqual(learner.update_index, 0)
            self.assertEqual(learner.complete_games, 0)
            self.assertEqual(learner.current_policy_decisions, 0)
            with patch(
                "tools.ai.ppo.checkpoint._runtime_fingerprint", return_value={}
            ):
                ppo_manifest = save_checkpoint(learner, root / "ppo", {})
                resumed = load_checkpoint(root / "ppo", {})
            self.assertEqual(
                ppo_manifest["initialization"],
                {
                    "kind": "behavior_cloning",
                    "parent_checkpoint_id": first["checkpoint_id"],
                },
            )
            self.assertEqual(
                ppo_manifest["history_pool"],
                {"previous_champion": None, "milestones": []},
            )
            self.assertEqual(resumed.parent_bc_checkpoint_id, first["checkpoint_id"])

            policy_model = SharedActorCritic()
            train_bc_module._zero_value_head(policy_model)
            policy_metrics = evaluate(policy_model, holdout)
            selected_nll = policy_metrics["decision_micro"]["masked_nll"]
            policy_metrics["uniform_policy_baseline"] = {
                "heldout_masked_nll": selected_nll + 1.0,
                "selected_model_masked_nll": selected_nll,
                "strictly_better": True,
            }
            policy_manifest = save_bc_checkpoint(
                policy_model,
                root / "bc-policy-only",
                contract,
                1,
                policy_metrics,
                [{"epoch": 1, "train": train_metrics}],
                1,
                policy_only=True,
            )
            policy_restored, policy_restored_manifest = load_bc_checkpoint(
                root / "bc-policy-only"
            )
            self.assertEqual(
                policy_restored_manifest["checkpoint_id"],
                policy_manifest["checkpoint_id"],
            )
            self.assertEqual(
                policy_restored_manifest["algorithm_id"],
                "behavior_cloning_policy_only_v1",
            )
            self.assertEqual(
                policy_restored_manifest["fresh_value_head"],
                {
                    "maximum_absolute_parameter": 0.0,
                    "maximum_absolute_torchscript_output": 0.0,
                },
            )
            for value in policy_restored.value_head.state_dict().values():
                self.assertEqual(torch.count_nonzero(value).item(), 0)

            with tempfile.TemporaryDirectory() as conflict_directory:
                conflict_path = _write_corpus(
                    Path(conflict_directory), conflicting_masks=True
                )
                with self.assertRaisesRegex(
                    BcError, "different legal masks"
                ):
                    load_corpus(conflict_path, "32")


if __name__ == "__main__":
    unittest.main()
