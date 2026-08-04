import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.teacher_distillation import (
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    TEACHER_POLICY_HASH,
    create_pair_split,
    qualification_gates,
    validate_sidecar,
)


def generation_manifest():
    games = []
    for pair_index in range(128):
        root_seed = 10_000 + pair_index
        for seat_swap in (0, 1):
            games.append(
                {
                    "pair_index": pair_index,
                    "root_seed": root_seed,
                    "seat_swap": seat_swap,
                    "file": f"games/pair-{pair_index:06d}-seat-{seat_swap}.jsonl",
                    "bytes": 100 + seat_swap,
                    "sha256": f"{pair_index * 2 + seat_swap:064x}",
                    "decisions": 10 + seat_swap,
                    "transcript_hash": f"{pair_index * 2 + seat_swap:016x}",
                }
            )
    return {
        "manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
        "source_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
        "collection_generation": 1,
        "admission": {"games": 256, "decisions": 32_035},
        "games": games,
    }


def metric(nll, accuracy, kl=0.0, changed=0.0):
    return {
        "nll": nll,
        "accuracy": accuracy,
        "g0_legal_kl": kl,
        "argmax_changed": changed,
        "samples": 4096,
    }


class PairSplitTest(unittest.TestCase):
    def test_split_is_paired_deterministic_and_disjoint(self):
        first = create_pair_split(generation_manifest())
        second = create_pair_split(generation_manifest())
        self.assertEqual(first, second)
        self.assertEqual(len(first["collection"]), 64)
        self.assertEqual(len(first["update"]), 48)
        self.assertEqual(len(first["diagnostic"]), 16)
        update = {pair["pair_index"] for pair in first["update"]}
        diagnostic = {pair["pair_index"] for pair in first["diagnostic"]}
        self.assertFalse(update & diagnostic)
        self.assertEqual(
            update | diagnostic,
            {pair["pair_index"] for pair in first["collection"]},
        )
        for pair in first["collection"]:
            self.assertEqual([game["seat_swap"] for game in pair["games"]], [0, 1])


class SidecarTest(unittest.TestCase):
    def test_validates_policy_action_and_terminal_identity(self):
        source_game = {
            "root_seed": 7,
            "seat_swap": 1,
            "decisions": 2,
            "transcript_hash": "0123456789abcdef",
        }
        rows = [
            {
                "kind": "header",
                "contract_id": "one-step-relabel-sidecar-v1",
                "root_seed": 7,
                "seat_swap": 1,
                "source_policy_hash": EXPECTED_G0_BUNDLE_SHA256,
                "teacher_policy": "one_step:v1",
                "teacher_policy_hash": TEACHER_POLICY_HASH,
            },
            {
                "kind": "label",
                "decision_index": 0,
                "actor": 0,
                "source_action_id": 3,
                "teacher_action_id": 4,
                "teacher_verbose": {
                    "action": 4,
                    "policy_hash": TEACHER_POLICY_HASH,
                },
            },
            {
                "kind": "label",
                "decision_index": 1,
                "actor": 1,
                "source_action_id": 5,
                "teacher_action_id": 5,
                "teacher_verbose": {
                    "action": 5,
                    "policy_hash": TEACHER_POLICY_HASH,
                },
            },
            {
                "kind": "terminal",
                "root_seed": 7,
                "seat_swap": 1,
                "labels": 2,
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
            result = validate_sidecar(path, source_game=source_game)
        self.assertEqual(result["labels"], 2)
        self.assertEqual(result["teacher_trace_hash"], "fedcba9876543210")


class QualificationTest(unittest.TestCase):
    def training(self):
        return {
            "baseline": {
                "teacher": metric(1.0, 0.50),
                "bga": metric(1.1, 0.60),
            },
            "candidate": {
                "teacher": metric(0.97, 0.52, 0.01, 0.05),
                "bga": metric(1.104, 0.598, 0.01, 0.02),
            },
            "value_state_before_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
            "value_state_after_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        }

    def test_all_gates_pass_at_frozen_boundaries(self):
        gates = qualification_gates(self.training())
        self.assertTrue(gates["passed"])
        self.assertTrue(all(gates.values()))

    def test_any_diagnostic_regression_stops_candidate(self):
        training = self.training()
        training["candidate"]["bga"]["nll"] = 1.106
        gates = qualification_gates(training)
        self.assertFalse(gates["bga_nll"])
        self.assertFalse(gates["passed"])


if __name__ == "__main__":
    unittest.main()
