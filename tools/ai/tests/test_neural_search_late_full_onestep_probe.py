from __future__ import annotations

import unittest

from tools.ai import probe_information_set_terminal_reanalysis as v34
from tools.ai import probe_late_full_onestep_improvement as probe
from tools.ai.neural_search import late_full_onestep_improvement as contract


class LateFullOneStepProbeTest(unittest.TestCase):
    @staticmethod
    def _context() -> probe.RootContext:
        return probe.RootContext(
            descriptor=v34.PairDescriptor(
                partition="update",
                generation=1,
                pair_index=90,
                root_seed=123,
                source_game={},
            ),
            actor=0,
            age=3,
            decision_index=40,
            branching_index=18,
            actions=(7, 9),
            information_string_sha256="a" * 64,
            information_tensor_sha256="b" * 64,
            legal_actions_sha256="c" * 64,
            conditional_root="update:generation-1:pair-90:seat-1:decision-40",
            worlds=tuple(f"world-{index}" for index in range(16)),
            world_sha256=tuple(f"{index:064x}" for index in range(16)),
            world_support_sha256="d" * 64,
        )

    @staticmethod
    def _output() -> dict[str, object]:
        returns = [[[-1] * 16, [1] * 16]]
        reasons = [[["civilian"] * 16, ["military"] * 16]]
        return {
            "contract_id": contract.RUNNER_OUTPUT_CONTRACT_ID,
            "schema_version": contract.SCHEMA_VERSION,
            "root_onestep_actions": [7],
            "root_onestep_trace_hashes": ["0123456789abcdef"],
            "terminal_returns": returns,
            "terminal_reasons": reasons,
            "metrics": {
                "trajectories": 32,
                "worker_threads": 20,
                "world_support": 16,
                "root_onestep_decisions": 16,
                "continuation_onestep_decisions": 64,
                "chance_actions": 8,
                "maximum_history": 180,
                "teacher_policy_id": 1,
                "teacher_policy_hash": probe.EXPECTED_ONESTEP_POLICY_HASH,
                "root_teacher_trace_hash": "1111111111111111",
                "teacher_trace_hash": "2222222222222222",
                "actor_value_read": False,
                "cuda_used": False,
                "elapsed_seconds": 0.25,
                "peak_rss_kib": 1000,
            },
        }

    def test_validates_complete_runner_lattice(self) -> None:
        result = probe._validate_runner_output(
            self._output(), context=self._context(), input_sha256="e" * 64
        )
        self.assertEqual(result["best_action"], 9)
        self.assertEqual(result["onestep_action"], 7)
        self.assertEqual(result["improvement"], 2.0)
        self.assertEqual(
            result["terminal_reason_counts"], {"civilian": 16, "military": 16}
        )
        self.assertFalse(result["runner"]["cuda_used"])

    def test_rejects_cuda_or_actor_value(self) -> None:
        output = self._output()
        output["metrics"]["cuda_used"] = True
        with self.assertRaisesRegex(
            probe.LateFullOneStepImprovementProbeError, "metrics"
        ):
            probe._validate_runner_output(
                output, context=self._context(), input_sha256="e" * 64
            )

    def test_rejects_incomplete_world_support(self) -> None:
        output = self._output()
        output["terminal_returns"][0][0].pop()
        with self.assertRaisesRegex(
            probe.LateFullOneStepImprovementProbeError, "lattice"
        ):
            probe._validate_runner_output(
                output, context=self._context(), input_sha256="e" * 64
            )

    def test_policy_source_excludes_counts_and_terminal(self) -> None:
        self.assertEqual(
            probe.PolicySourceGeneration.ALLOWED_FILES,
            ("information_state", "actor", "visit_offsets", "visit_actions"),
        )


if __name__ == "__main__":
    unittest.main()
