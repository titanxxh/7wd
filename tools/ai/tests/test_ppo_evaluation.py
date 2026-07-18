import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.ai.ppo.contract import STREAM_TAGS
from tools.ai.ppo.evaluation import (
    EvaluationError,
    policy_id_from_checkpoint,
    run_validation,
    summarize_runner_output,
)


def game(root_seed, seat, score, terminal):
    return {
        "root_seed": root_seed,
        "candidate_seat": seat,
        "candidate_score": score,
        "returns": [score * 2 - 1, 1 - score * 2]
        if seat == 0
        else [1 - score * 2, score * 2 - 1],
        "terminal_reason": terminal,
        "winner": -3 if score == 0.5 else (seat if score == 1 else 1 - seat),
        "chance_count": 1,
        "player_decision_count": 2,
        "candidate_decision_count": 1,
        "opponent_decision_count": 1,
        "transcript": [
            [-1, root_seed % 4512],
            [seat, (root_seed + seat + 1) % 4512],
            [1 - seat, (root_seed + seat + 2) % 4512],
        ],
        "information_state_ns": [10 + seat],
        "inference_ns": [20 + seat],
        "decision_ns": [30 + seat],
        "opponent_information_state_ns": [40 + seat],
        "opponent_inference_ns": [50 + seat],
        "opponent_decision_ns": [60 + seat],
        "game_ns": 100 + seat,
    }


def payload():
    return {
        "protocol_version": 1,
        "chance_split_id": STREAM_TAGS["chance"],
        "policy_split_id": STREAM_TAGS["policy"],
        "chance_scope_registry_sha256": "a" * 64,
        "candidate_id": 11,
        "candidate_token": "candidate",
        "candidate_policy_hash": "000000000000000b",
        "opponent_id": 22,
        "opponent_token": "opponent",
        "opponent_policy_hash": "0000000000000016",
        "root_start": 30000,
        "root_count": 3,
        "peak_rss_kb": 1234,
        "games": [
            game(30000, 0, 1.0, "military"),
            game(30000, 1, 0.0, "science"),
            game(30001, 0, 1.0, "political"),
            game(30001, 1, 0.0, "civilian"),
            game(30002, 0, 0.5, "draw"),
            game(30002, 1, 0.0, "military"),
        ],
    }


class PpoEvaluationTest(unittest.TestCase):
    def test_derives_stable_policy_id_from_checkpoint(self):
        checkpoint_id = "0123456789abcdef" + "a" * 48
        self.assertEqual(policy_id_from_checkpoint(checkpoint_id), 0x0123456789ABCDEF)

    def test_runs_validation_binary_and_keeps_games(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            candidate = root / "policy.ts"
            candidate.write_bytes(b"policy")
            runner_payload = payload()
            runner_payload["candidate_token"] = str(candidate)
            runner_payload["opponent_token"] = "uniform"
            runner.write_text(
                "#!/usr/bin/env python3\nprint("
                + repr(json.dumps(runner_payload))
                + ")\n"
            )
            os.chmod(runner, 0o755)

            report = run_validation(
                runner,
                candidate,
                11,
                "uniform",
                22,
                root_start=30000,
                root_count=3,
            )

            self.assertEqual(report["summary"]["pair_count"], 3)
            self.assertEqual(report["games"], runner_payload["games"])
            self.assertEqual(len(report["runner_sha256"]), 64)
            self.assertEqual(report["peak_rss_kb"], 1234)
            with self.assertRaisesRegex(EvaluationError, "scope registry"):
                run_validation(
                    runner,
                    candidate,
                    11,
                    "uniform",
                    22,
                    root_start=30000,
                    root_count=3,
                    expected_scope_registry_sha256="b" * 64,
                )

    def test_summarizes_fixed_double_seat_validation_pairs(self):
        summary = summarize_runner_output(payload())

        self.assertEqual(summary["game_count"], 6)
        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["wins_draws_losses"], [2, 1, 3])
        self.assertAlmostEqual(summary["paired_mean_score"], 5 / 12)
        self.assertEqual(summary["paired_confidence_interval_95"], [0.25, 0.5])
        self.assertEqual(summary["paired_advantage_interval_95"], [-0.25, 0.0])
        self.assertEqual(
            summary["terminal_counts"],
            {"military": 2, "science": 1, "political": 1, "civilian": 1, "draw": 1},
        )
        self.assertEqual(summary["by_seat"]["0"]["games"], 3)
        self.assertEqual(summary["by_seat"]["1"]["games"], 3)
        self.assertEqual(summary["timings_ns"]["game"]["max"], 101)

    def test_result_hash_ignores_timing_measurements(self):
        changed = copy.deepcopy(payload())
        changed["games"][0]["information_state_ns"] = [999]
        changed["games"][0]["inference_ns"] = [999]
        changed["games"][0]["decision_ns"] = [999]
        changed["games"][0]["opponent_information_state_ns"] = [999]
        changed["games"][0]["opponent_inference_ns"] = [999]
        changed["games"][0]["opponent_decision_ns"] = [999]
        changed["games"][0]["game_ns"] = 999

        self.assertEqual(
            summarize_runner_output(payload())["canonical_result_sha256"],
            summarize_runner_output(changed)["canonical_result_sha256"],
        )

    def test_rejects_test_roots_and_incomplete_pairs(self):
        test_payload = payload()
        test_payload["root_start"] = 40000
        for item in test_payload["games"]:
            item["root_seed"] += 10000
        with self.assertRaisesRegex(EvaluationError, "Validation roots"):
            summarize_runner_output(test_payload)

        incomplete = payload()
        incomplete["games"].pop()
        with self.assertRaisesRegex(EvaluationError, "double-seat pair"):
            summarize_runner_output(incomplete)

    def test_rejects_protocol_drift(self):
        drifted = payload()
        drifted["policy_split_id"] += 1
        with self.assertRaisesRegex(EvaluationError, "policy split"):
            summarize_runner_output(drifted)


if __name__ == "__main__":
    unittest.main()
