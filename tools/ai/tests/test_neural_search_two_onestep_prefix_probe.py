from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.ai import probe_two_onestep_prefix_reanalysis as probe
from tools.ai.neural_search import two_onestep_prefix_reanalysis as contract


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


def _metrics(*, roots: int = 1) -> dict[str, object]:
    trajectories = roots * 8
    return {
        "trajectories": trajectories,
        "worker_threads": contract.WORKER_THREADS,
        "onestep_decision_limit": contract.ONESTEP_DECISION_LIMIT,
        "onestep_decisions": trajectories * 2,
        "parent_policy_decisions": trajectories * 5,
        "parent_inference_batches": 2,
        "parent_inference_rows": trajectories * 5,
        "parent_fixed_batch_size": 256,
        "parent_illegal_mask_exact": True,
        "parent_policy_parity_exact": True,
        "chance_actions": trajectories,
        "maximum_history": 120,
        "teacher_policy_id": contract.TEACHER_POLICY_ID,
        "teacher_policy_hash": contract.TEACHER_POLICY_HASH,
        "teacher_trace_hash": "0123456789abcdef",
        "actor_value_read": False,
        "cuda_used": True,
        "elapsed_seconds": 0.25,
        "peak_cuda_bytes": 4096,
        "peak_rss_kib": 1024,
    }


def _runner_output() -> str:
    return json.dumps(
        {
            "contract_id": contract.RUNNER_OUTPUT_CONTRACT_ID,
            "schema_version": contract.SCHEMA_VERSION,
            "terminal_returns": [[[-1, 0, 1, 1], [1, 1, 0, -1]]],
            "terminal_reasons": [[
                ["military", "science", "political", "civilian"],
                ["draw", "civilian", "military", "science"],
            ]],
            "metrics": _metrics(),
        }
    )


class TwoOneStepPrefixProbeTest(unittest.TestCase):
    def test_runner_freezes_prefix_chunk_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "input.json"

            def run(arguments, **kwargs):
                self.assertEqual(kwargs["timeout"], 123)
                self.assertIn(contract.RUNNER_MODE, arguments)
                payload = json.loads(
                    Path(arguments[arguments.index("--input") + 1]).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(payload["onestep_decision_limit"], 2)
                self.assertEqual(payload["worker_threads"], 20)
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
                    timeout_seconds=123,
                )
        self.assertFalse(scratch.exists())
        self.assertEqual(results[(0, 0, 0)], (-1, "military"))
        self.assertEqual(metrics["root_count"], 1)

    def test_timeout_is_fail_closed_and_deletes_input(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "input.json"
            with patch.object(
                probe.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["runner"], 3),
            ):
                with self.assertRaises(probe.TwoOneStepPrefixProbeError):
                    probe._runner_rollout(
                        contexts=(_context(),),
                        scratch_path=scratch,
                        build_root=Path("/unused/build"),
                        timeout_seconds=3,
                    )
            self.assertFalse(scratch.exists())

    def test_merge_preserves_chunk_boundaries_and_semantic_trace(self):
        chunks = []
        for roots in (1, 32, 31):
            metrics = _metrics(roots=roots)
            metrics["root_count"] = roots
            metrics["input_sha256"] = f"input-{roots}"
            chunks.append(metrics)
        merged = probe._merge_rollout_metrics(chunks)
        self.assertEqual(merged["chunk_root_counts"], [1, 32, 31])
        self.assertEqual(merged["trajectories"], 64 * 8)
        self.assertEqual(
            merged["parent_inference_rows"], merged["parent_policy_decisions"]
        )
        self.assertEqual(len(merged["teacher_trace_sha256"]), 64)

    def test_invalid_semantics_fail_closed_instead_of_becoming_no_go(self):
        for reproducible, integrity in ((False, True), (True, False)):
            with self.subTest(
                reproducible=reproducible, integrity=integrity
            ):
                with self.assertRaises(probe.TwoOneStepPrefixProbeError):
                    probe._require_valid_formal_semantics(
                        reproducible=reproducible, integrity=integrity
                    )
        probe._require_valid_formal_semantics(
            reproducible=True, integrity=True
        )


if __name__ == "__main__":
    unittest.main()
