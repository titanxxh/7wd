from __future__ import annotations

import unittest

from tools.ai.neural_search import information_set_terminal_reanalysis as v34
from tools.ai.neural_search import onestep_terminal_reanalysis as v36


class OneStepTerminalReanalysisTest(unittest.TestCase):
    def test_contract_freezes_only_the_new_continuation(self):
        self.assertEqual(v36.RUN_SEED, v34.RUN_SEED)
        self.assertEqual(v36.BELIEF_QUANTILES, v34.BELIEF_QUANTILES)
        self.assertEqual(v36.CHANCE_SCHEDULE_ID, v34.TERMINAL_CHANCE_DOMAIN)
        self.assertEqual(v36.EXPECTED_PARTITION_ROOTS, v34.EXPECTED_PARTITION_ROOTS)
        self.assertEqual(v36.WORKER_THREADS, 20)
        self.assertEqual(v36.ONESTEP_DECISION_LIMIT, 4)
        self.assertEqual(v36.TEACHER_POLICY_HASH, "770259415840d80e")
        self.assertEqual(v36.TEACHER_POLICY_ID, 0x770259415840D80E)
        self.assertEqual(v36.TOTAL_DEADLINE_SECONDS, 1_800)

    def test_development_gates_are_exactly_v34_gates(self):
        partition = {
            "macro_gain": 0.002,
            "macro_kl": 0.002,
            "supported_q_range_positive_fraction": 0.75,
            "teacher_argmax_family_max_fraction": 0.5,
            "actors": {"0": {"macro_gain": 0.002}, "1": {"macro_gain": 0.002}},
            "generations": {
                str(generation): {"macro_gain": 0.002}
                for generation in v34.GENERATIONS
            },
        }
        combined = {
            "macro_gain": 0.002,
            "bootstrap_95": [0.001, 0.003],
            "improvement_over_v33": 0.0003,
            "discordant_roots": 88,
            "positive_discordant_fraction": 0.60,
            "maximum_concordant_absolute_gain": 0.0,
            "argmax_changed_fraction": 0.05,
        }
        arguments = dict(
            update=partition,
            control=partition,
            audit=partition,
            combined=combined,
            update_kl=v34.TARGET_KL,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertEqual(
            v36.development_gates(**arguments),
            v34.development_gates(**arguments),
        )
        self.assertTrue(v36.development_gates(**arguments)["passed"])

    def test_reproducible_view_keeps_teacher_semantics_only(self):
        report = {
            "repetition": 1,
            "elapsed_seconds": 3.0,
            "first_progress_seconds": 1.0,
            "runner_elapsed_seconds": [0.5, 2.0],
            "runner_peak_rss_kib": 100,
            "runner_peak_cuda_bytes": 300,
            "peak_rss_kib": 200,
            "progress_events": [{"elapsed_seconds": 1.0}],
            "teacher_trace_sha256": "kept",
        }
        self.assertEqual(
            v36.reproducible_view(report),
            {"teacher_trace_sha256": "kept"},
        )


if __name__ == "__main__":
    unittest.main()
