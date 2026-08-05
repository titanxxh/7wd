from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.ai import probe_onestep_terminal_reanalysis as probe
from tools.ai.neural_search import onestep_terminal_reanalysis as contract


class _World:
    def __init__(self, value: str) -> None:
        self.value = value

    def serialize(self) -> str:
        return self.value


def _context() -> SimpleNamespace:
    return SimpleNamespace(
        descriptor=SimpleNamespace(generation=1, pair_index=7),
        actor=0,
        actions=(10, 20),
        sampled_worlds=tuple(_World(f"world-{index}") for index in range(4)),
    )


def _runner_output(*, policy_hash: str = contract.TEACHER_POLICY_HASH) -> str:
    returns = [[[-1, 0, 1, 1], [1, 1, 0, -1]]]
    reasons = [
        [
            ["military", "science", "political", "civilian"],
            ["draw", "civilian", "military", "science"],
        ]
    ]
    return json.dumps(
        {
            "contract_id": contract.RUNNER_OUTPUT_CONTRACT_ID,
            "schema_version": contract.SCHEMA_VERSION,
            "terminal_returns": returns,
            "terminal_reasons": reasons,
            "metrics": {
                "trajectories": 8,
                "worker_threads": contract.WORKER_THREADS,
                "onestep_decision_limit": contract.ONESTEP_DECISION_LIMIT,
                "onestep_decisions": 32,
                "parent_policy_decisions": 40,
                "parent_inference_batches": 2,
                "parent_inference_rows": 40,
                "parent_fixed_batch_size": 256,
                "parent_illegal_mask_exact": True,
                "parent_policy_parity_exact": True,
                "chance_actions": 3,
                "maximum_history": 120,
                "teacher_policy_id": contract.TEACHER_POLICY_ID,
                "teacher_policy_hash": policy_hash,
                "teacher_trace_hash": "0123456789abcdef",
                "actor_value_read": False,
                "cuda_used": True,
                "elapsed_seconds": 0.25,
                "peak_cuda_bytes": 4096,
                "peak_rss_kib": 1024,
            },
        }
    )


class OneStepTerminalReanalysisProbeTest(unittest.TestCase):
    def test_runner_contract_freezes_parent_bundle_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "input.json"

            def run(arguments, **kwargs):
                self.assertIn("--policy-bundle", arguments)
                payload = json.loads(
                    Path(arguments[arguments.index("--input") + 1]).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(payload["contract_id"], contract.RUNNER_INPUT_CONTRACT_ID)
                self.assertEqual(payload["worker_threads"], 20)
                self.assertEqual(payload["onestep_decision_limit"], 4)
                self.assertEqual(payload["roots"][0]["worlds"], [
                    "world-0", "world-1", "world-2", "world-3"
                ])
                return subprocess.CompletedProcess(
                    arguments, 0, stdout=_runner_output(), stderr=""
                )

            with patch.object(probe.subprocess, "run", side_effect=run):
                results, metrics = probe._runner_rollout(
                    contexts=(_context(),),
                    scratch_path=scratch,
                    build_root=Path("/unused/build"),
                )
        self.assertFalse(scratch.exists())
        self.assertEqual(results[(0, 0, 0)], (-1, "military"))
        self.assertEqual(results[(0, 1, 3)], (-1, "science"))
        self.assertEqual(metrics["teacher_trace_hash"], "0123456789abcdef")
        self.assertIn("input_sha256", metrics)

    def test_runner_rejects_a_different_teacher_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "input.json"
            completed = subprocess.CompletedProcess(
                [], 0, stdout=_runner_output(policy_hash="wrong"), stderr=""
            )
            with patch.object(probe.subprocess, "run", return_value=completed):
                with self.assertRaises(probe.OneStepTerminalReanalysisProbeError):
                    probe._runner_rollout(
                        contexts=(_context(),),
                        scratch_path=scratch,
                        build_root=Path("/unused/build"),
                    )


if __name__ == "__main__":
    unittest.main()
