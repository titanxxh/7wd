import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.bundle import ACTION_COUNT
from tools.ai.neural_search.preference_distillation import (
    BREAKDOWN_FIELDS,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_SELF_PLAY_ROWS,
    EXPECTED_SELF_PLAY_SHA256,
    EXPECTED_SOURCE_BUNDLES,
    PREFERENCE_POLICY_HASH,
    PreferenceDistillationError,
    create_preference_bga_split,
    create_preference_pair_split,
    control_gates,
    audit_gates,
    preference_pairwise_objective,
    select_endpoint,
    validate_preference_sidecar,
)


def generation_manifest(generation):
    games = []
    shard_games = []
    row_start = 0
    for pair_index in range(128):
        root_seed = generation * 1_000_000 + pair_index
        for seat_swap in (0, 1):
            decisions = 10 + seat_swap
            games.append(
                {
                    "pair_index": pair_index,
                    "root_seed": root_seed,
                    "seat_swap": seat_swap,
                    "file": f"games/pair-{pair_index:06d}-seat-{seat_swap}.jsonl",
                    "bytes": 100 + seat_swap,
                    "sha256": f"{generation * 1000 + pair_index * 2 + seat_swap:064x}",
                    "decisions": decisions,
                    "transcript_hash": f"{generation * 1000 + pair_index * 2 + seat_swap:016x}",
                }
            )
            shard_games.append(
                {
                    "pair_index": pair_index,
                    "root_seed": root_seed,
                    "seat_swap": seat_swap,
                    "row_start": row_start,
                    "decisions": decisions,
                }
            )
            row_start += decisions
    return {
        "manifest_sha256": EXPECTED_SELF_PLAY_SHA256[generation],
        "collection_generation": generation,
        "source_bundle_sha256": EXPECTED_SOURCE_BUNDLES[generation],
        "admission": {"games": 256, "decisions": EXPECTED_SELF_PLAY_ROWS[generation]},
        "games": games,
        "training_shard": {"games": shard_games},
    }


def breakdown(total):
    value = {key: 0.0 for key in BREAKDOWN_FIELDS}
    value["total"] = total
    return value


class PreferenceSplitTest(unittest.TestCase):
    def test_four_generation_split_is_balanced_paired_and_deterministic(self):
        manifests = {
            generation: generation_manifest(generation) for generation in range(1, 5)
        }
        first = create_preference_pair_split(manifests)
        second = create_preference_pair_split(manifests)
        self.assertEqual(first, second)
        self.assertEqual(
            {name: len(first[name]) for name in ("update", "control", "audit")},
            {"update": 320, "control": 96, "audit": 96},
        )
        for generation in range(1, 5):
            layers = []
            for name, count in (("update", 80), ("control", 24), ("audit", 24)):
                pairs = [
                    pair for pair in first[name] if pair["generation"] == generation
                ]
                self.assertEqual(len(pairs), count)
                self.assertTrue(
                    all(
                        [game["seat_swap"] for game in pair["games"]] == [0, 1]
                        for pair in pairs
                    )
                )
                layers.append({pair["pair_index"] for pair in pairs})
            self.assertFalse(layers[0] & layers[1])
            self.assertFalse(layers[0] & layers[2])
            self.assertFalse(layers[1] & layers[2])
            self.assertEqual(len(set().union(*layers)), 128)

    def test_bga_split_is_group_disjoint(self):
        manifest = {
            "manifest_sha256": EXPECTED_CORPUS_SHA256,
            "partition": {"groups": 457, "games": 1_375, "samples": 165_297},
            "games": [{"group_id": f"group-{index:04d}"} for index in range(457)],
        }
        split = create_preference_bga_split(manifest)
        self.assertEqual(
            {name: len(split[name]) for name in ("update", "control", "audit")},
            {"update": 329, "control": 64, "audit": 64},
        )
        layers = [set(split[name]) for name in ("update", "control", "audit")]
        self.assertEqual(sum(map(len, layers)), len(set().union(*layers)))


class PreferenceSidecarTest(unittest.TestCase):
    def test_validates_full_order_and_rejects_wrong_argmax(self):
        source_game = {
            "root_seed": 7,
            "seat_swap": 1,
            "source_policy_hash": "a" * 64,
            "decisions": 1,
            "transcript_hash": "0123456789abcdef",
        }
        preferences = [
            {
                "action_id": 3,
                "tactical_rank": "safe",
                "tactical_rank_ordinal": 2,
                "breakdown": breakdown(1.0),
                "opponent_response": 8,
            },
            {
                "action_id": 4,
                "tactical_rank": "immediate_win",
                "tactical_rank_ordinal": 4,
                "breakdown": breakdown(-100.0),
                "opponent_response": None,
            },
        ]
        rows = [
            {
                "kind": "header",
                "contract_id": "one-step-preference-sidecar-v1",
                "root_seed": 7,
                "seat_swap": 1,
                "source_policy_hash": "a" * 64,
                "teacher_policy": "one_step:v1",
                "teacher_policy_hash": PREFERENCE_POLICY_HASH,
            },
            {
                "kind": "label",
                "decision_index": 0,
                "actor": 0,
                "source_action_id": 3,
                "teacher_action_id": 4,
                "teacher_verbose": {
                    "action": 4,
                    "policy_hash": PREFERENCE_POLICY_HASH,
                    "breakdown": breakdown(-100.0),
                    "tactical_rank": "immediate_win",
                    "opponent_response": None,
                },
                "action_preferences": preferences,
            },
            {
                "kind": "terminal",
                "root_seed": 7,
                "seat_swap": 1,
                "labels": 1,
                "source_transcript_hash": "0123456789abcdef",
                "teacher_trace_hash": "fedcba9876543210",
                "source_verified": True,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sidecar.jsonl"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                for row in rows:
                    target.write(json.dumps(row) + "\n")
            result = validate_preference_sidecar(path, source_game=source_game)
            self.assertEqual(result["preference_entries"], 2)
            rows[1]["teacher_action_id"] = 3
            rows[1]["teacher_verbose"]["action"] = 3
            wrong = Path(directory) / "wrong.jsonl"
            descriptor = os.open(wrong, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                for row in rows:
                    target.write(json.dumps(row) + "\n")
            with self.assertRaises(PreferenceDistillationError):
                validate_preference_sidecar(wrong, source_game=source_game)


class PairwiseObjectiveTest(unittest.TestCase):
    def tensors(self, logits):
        full_logits = torch.zeros((2, ACTION_COUNT), dtype=torch.float64)
        full_logits[:, :3] = torch.tensor(logits, dtype=torch.float64)
        actions = torch.tensor([[0, 1, 2], [0, 1, 0]], dtype=torch.int64)
        ranks = torch.tensor([[2, 2, 4], [2, 2, -1]], dtype=torch.int64)
        totals = torch.tensor(
            [[10.0, 0.0, -1000.0], [2.0, 1.0, 0.0]], dtype=torch.float64
        )
        mask = torch.tensor([[True, True, True], [True, True, False]])
        return full_logits, actions, ranks, totals, mask

    def test_correct_teacher_order_reduces_loss_and_improves_accuracy(self):
        wrong = self.tensors([[3.0, 2.0, 1.0], [0.0, 1.0, 0.0]])
        right = self.tensors([[2.0, 1.0, 3.0], [1.0, 0.0, 0.0]])
        wrong_loss, wrong_accuracy = preference_pairwise_objective(*wrong)
        right_loss, right_accuracy = preference_pairwise_objective(*right)
        self.assertLess(right_loss, wrong_loss)
        self.assertGreater(right_accuracy, wrong_accuracy)
        self.assertEqual(float(right_accuracy), 1.0)

    def test_same_rank_margin_weight_is_scale_invariant(self):
        values = self.tensors([[2.0, 1.0, 3.0], [1.0, 0.0, 0.0]])
        first = preference_pairwise_objective(*values)
        scaled = list(values)
        scaled[3] = values[3] * 1000
        second = preference_pairwise_objective(*scaled)
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(first[1], second[1]))

    def test_rejects_batch_without_a_comparison(self):
        logits = torch.zeros((1, ACTION_COUNT))
        actions = torch.zeros((1, 1), dtype=torch.int64)
        ranks = torch.zeros((1, 1), dtype=torch.int64)
        totals = torch.zeros((1, 1))
        mask = torch.ones((1, 1), dtype=torch.bool)
        with self.assertRaises(PreferenceDistillationError):
            preference_pairwise_objective(logits, actions, ranks, totals, mask)


def endpoint_metric(
    *,
    pair_loss=0.98,
    pair_accuracy=0.505,
    top1=0.2525,
    bga_nll=1.005,
    bga_accuracy=0.5975,
    kl=0.02,
    changed=0.05,
):
    return {
        "teacher": {
            "pairwise_loss": pair_loss,
            "pairwise_accuracy": pair_accuracy,
            "top1_accuracy": top1,
            "reference_kl": kl,
            "argmax_changed": changed,
        },
        "bga": {
            "nll": bga_nll,
            "accuracy": bga_accuracy,
            "reference_kl": kl,
            "argmax_changed": changed,
        },
        "value_state_sha256": (
            "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
        ),
    }


class EndpointGateTest(unittest.TestCase):
    def baseline(self):
        return endpoint_metric(
            pair_loss=1.0,
            pair_accuracy=0.5,
            top1=0.25,
            bga_nll=1.0,
            bga_accuracy=0.6,
            kl=0.0,
            changed=0.0,
        )

    def test_control_and_audit_frozen_boundaries(self):
        control = endpoint_metric(
            pair_loss=0.98,
            pair_accuracy=0.505,
            top1=0.25,
            bga_nll=1.002,
            bga_accuracy=0.5975,
            kl=0.02,
            changed=0.08,
        )
        self.assertTrue(control_gates(self.baseline(), control)["passed"])
        audit = endpoint_metric()
        self.assertTrue(audit_gates(self.baseline(), audit)["passed"])
        audit["teacher"]["top1_accuracy"] -= 1e-9
        self.assertFalse(audit_gates(self.baseline(), audit)["passed"])

    def test_selection_is_mechanical_and_returns_none_without_eligible(self):
        candidates = [
            {
                "update": 2,
                "alpha": 0.5,
                "candidate": endpoint_metric(pair_loss=0.97),
                "gates": {"passed": True},
            },
            {
                "update": 4,
                "alpha": 0.125,
                "candidate": endpoint_metric(pair_loss=0.96),
                "gates": {"passed": True},
            },
        ]
        self.assertEqual(select_endpoint(candidates)["update"], 4)
        candidates[0]["gates"]["passed"] = False
        candidates[1]["gates"]["passed"] = False
        self.assertIsNone(select_endpoint(candidates))


if __name__ == "__main__":
    unittest.main()
