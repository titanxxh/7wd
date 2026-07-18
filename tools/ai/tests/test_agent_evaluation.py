import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from tools.ai.evaluate_agent import _print_progress, evaluate_agent
from tools.ai.ppo.contract import STREAM_TAGS
from tools.ai.ppo.evaluation import (
    EvaluationError,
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


def payload(candidate="greedy:v1", opponent="uniform"):
    return {
        "protocol_version": 1,
        "chance_split_id": STREAM_TAGS["chance"],
        "policy_split_id": STREAM_TAGS["policy"],
        "chance_scope_registry_sha256": "a" * 64,
        "candidate_id": 0x1BC6B011D7C98DF7,
        "candidate_token": candidate,
        "candidate_policy_hash": "1bc6b011d7c98df7",
        "opponent_id": 0x554E49464F524D01,
        "opponent_token": opponent,
        "opponent_policy_hash": "554e49464f524d01",
        "root_start": 30000,
        "root_count": 1,
        "peak_rss_kb": 1234,
        "games": [
            game(30000, 0, 1.0, "military"),
            game(30000, 1, 0.0, "science"),
        ],
    }


def write_runner(path, value):
    path.write_text(
        "#!/usr/bin/env python3\nprint(" + repr(json.dumps(value)) + ")\n"
    )
    os.chmod(path, 0o755)


def write_batched_runner(path, value):
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import sys\n"
        f"value = json.loads({json.dumps(json.dumps(value))})\n"
        "arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "root_start = int(arguments['--root-start'])\n"
        "root_count = int(arguments['--root-count'])\n"
        "value['root_start'] = root_start\n"
        "value['root_count'] = root_count\n"
        "if 'peak_rss_by_root' in value:\n"
        "    value['peak_rss_kb'] = value['peak_rss_by_root'][str(root_start)]\n"
        "value['games'] = [item for item in value['games'] "
        "if root_start <= item['root_seed'] < root_start + root_count]\n"
        "print(json.dumps(value))\n"
    )
    os.chmod(path, 0o755)


class AgentEvaluationTest(unittest.TestCase):
    def test_builtin_tokens_do_not_require_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / "runner"
            write_runner(runner, payload())
            report = run_validation(
                runner,
                "greedy:v1",
                None,
                "uniform",
                None,
                root_count=1,
            )
        self.assertEqual(report["candidate_token"], "greedy:v1")
        self.assertEqual(report["opponent_token"], "uniform")
        self.assertEqual(
            report["summary"]["timings_ns"]["opponent"]["decision"]["max"],
            61,
        )

    def test_torchscript_paths_require_file_and_uint64_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            policy = root / "policy.ts"
            policy.write_bytes(b"policy")
            value = payload(str(policy), "uniform")
            value["candidate_id"] = 7
            value["candidate_policy_hash"] = "0000000000000007"
            write_runner(runner, value)
            report = run_validation(
                runner, policy, 7, "uniform", None, root_count=1
            )
            self.assertEqual(report["candidate_id"], 7)
            with self.assertRaisesRegex(EvaluationError, "candidate ID"):
                run_validation(
                    runner, policy, None, "uniform", None, root_count=1
                )
            with self.assertRaisesRegex(EvaluationError, "policy"):
                run_validation(
                    runner,
                    root / "missing.ts",
                    7,
                    "uniform",
                    None,
                    root_count=1,
                )

    def test_rejects_unknown_same_policy_and_invalid_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / "runner"
            write_runner(runner, payload())
            with self.assertRaisesRegex(EvaluationError, "unknown"):
                run_validation(
                    runner, "greedy:v2", None, "uniform", None, root_count=1
                )
            with self.assertRaisesRegex(EvaluationError, "must differ"):
                run_validation(
                    runner,
                    "greedy:v1",
                    None,
                    "greedy:v1",
                    None,
                    root_count=1,
                )
            with self.assertRaisesRegex(EvaluationError, "Validation roots"):
                run_validation(
                    runner,
                    "greedy:v1",
                    None,
                    "uniform",
                    None,
                    root_start=30255,
                    root_count=2,
                )

    def test_policy_metadata_is_validated_and_timing_is_not_canonical(self):
        value = payload()
        changed = copy.deepcopy(value)
        changed["games"][0]["opponent_decision_ns"] = [999]
        self.assertEqual(
            summarize_runner_output(value)["canonical_result_sha256"],
            summarize_runner_output(changed)["canonical_result_sha256"],
        )
        value["candidate_policy_hash"] = "bad"
        with self.assertRaisesRegex(EvaluationError, "policy hash"):
            summarize_runner_output(value)

    def test_generic_entrypoint_writes_atomic_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            output = root / "reports" / "result.json"
            write_runner(runner, payload())
            report = evaluate_agent(
                runner,
                "greedy:v1",
                "uniform",
                output,
                root_count=1,
            )
            self.assertEqual(json.loads(output.read_text()), report)
            self.assertEqual(report["validation_roots"], [30000, 30000])
            self.assertEqual(report["candidate"]["token"], "greedy:v1")

    def test_batched_validation_preserves_canonical_result_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / "runner"
            value = payload()
            value["root_count"] = 3
            value["peak_rss_kb"] = 8765
            value["peak_rss_by_root"] = {
                "30000": 8765,
                "30002": 4321,
            }
            value["games"] = [
                game(30000, 0, 1.0, "military"),
                game(30000, 1, 0.0, "science"),
                game(30001, 0, 1.0, "political"),
                game(30001, 1, 0.0, "civilian"),
                game(30002, 0, 0.5, "draw"),
                game(30002, 1, 0.0, "military"),
            ]
            write_batched_runner(runner, value)
            progress = []
            report = run_validation(
                runner,
                "greedy:v1",
                None,
                "uniform",
                None,
                root_count=3,
                root_batch_size=2,
                progress=lambda completed, total, elapsed: progress.append(
                    (completed, total)
                ),
            )
        self.assertEqual(report["games"], value["games"])
        self.assertEqual(
            report["summary"]["canonical_result_sha256"],
            summarize_runner_output(value)["canonical_result_sha256"],
        )
        self.assertEqual(report["peak_rss_kb"], 8765)
        self.assertEqual(progress, [(2, 3), (3, 3)])

    def test_progress_line_reports_roots_games_elapsed_and_eta(self):
        output = io.StringIO()
        with redirect_stderr(output):
            _print_progress(2, 4, 10.0)
        self.assertEqual(
            output.getvalue(),
            "progress roots=2/4 games=4/8 elapsed=10.0s eta=10.0s\n",
        )


if __name__ == "__main__":
    unittest.main()
