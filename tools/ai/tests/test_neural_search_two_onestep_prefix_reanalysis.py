from __future__ import annotations

import unittest
from collections import Counter
from types import SimpleNamespace

from tools.ai.neural_search import information_set_terminal_reanalysis as terminal
from tools.ai.neural_search import two_onestep_prefix_reanalysis as v37


def _descriptors():
    result = []
    for partition, per_generation in (("update", 80), ("control", 24), ("audit", 24)):
        for generation in v37.GENERATIONS:
            for pair_index in range(per_generation):
                result.append(
                    SimpleNamespace(
                        partition=partition,
                        generation=generation,
                        pair_index=pair_index,
                    )
                )
    return tuple(result)


class TwoOneStepPrefixReanalysisTest(unittest.TestCase):
    def test_contract_is_runtime_bounded_without_weakening_effect_partitions(self):
        self.assertEqual(v37.ONESTEP_DECISION_LIMIT, 2)
        self.assertEqual(v37.CHUNK_ROOTS, 32)
        self.assertEqual(v37.WORKER_THREADS, 20)
        self.assertEqual(v37.TOTAL_DEADLINE_SECONDS, 1_800)
        self.assertEqual(v37.EXPECTED_PARTITION_ROOTS, {
            "update": 64, "control": 96, "audit": 96
        })
        self.assertEqual(v37.BELIEF_QUANTILES, terminal.BELIEF_QUANTILES)
        self.assertEqual(v37.CHANCE_SCHEDULE_ID, terminal.TERMINAL_CHANCE_DOMAIN)

    def test_update_selector_is_deterministic_and_generation_stratified(self):
        first = v37.select_pair_descriptors(_descriptors())
        second = v37.select_pair_descriptors(tuple(reversed(_descriptors())))
        first_ids = tuple(
            (item.partition, item.generation, item.pair_index) for item in first
        )
        second_ids = tuple(
            (item.partition, item.generation, item.pair_index) for item in second
        )
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(Counter(item.partition for item in first), Counter({
            "update": 64, "control": 96, "audit": 96
        }))
        self.assertEqual(
            Counter(
                item.generation for item in first if item.partition == "update"
            ),
            Counter({1: 16, 2: 16, 3: 16, 4: 16}),
        )
        self.assertEqual(
            [
                item.pair_index
                for item in first
                if item.partition == "update" and item.generation == 1
            ],
            sorted(
                item.pair_index
                for item in first
                if item.partition == "update" and item.generation == 1
            ),
        )

    def test_selector_rejects_a_partial_source_domain(self):
        with self.assertRaises(v37.TwoOneStepPrefixReanalysisError):
            v37.select_pair_descriptors(_descriptors()[:-1])

    def test_development_gates_remain_exactly_v34(self):
        partition = {
            "macro_gain": 0.002,
            "macro_kl": 0.002,
            "supported_q_range_positive_fraction": 0.75,
            "teacher_argmax_family_max_fraction": 0.5,
            "actors": {"0": {"macro_gain": 0.002}, "1": {"macro_gain": 0.002}},
            "generations": {
                str(generation): {"macro_gain": 0.002}
                for generation in terminal.GENERATIONS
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
            update_kl=terminal.TARGET_KL,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertEqual(
            v37.development_gates(**arguments),
            terminal.development_gates(**arguments),
        )

    def test_reproducible_view_excludes_resource_measurements(self):
        first = {
            "semantic_hash": "same",
            "peak_rss_kib": 100,
            "runner_peak_rss_kib": 200,
        }
        second = {
            "semantic_hash": "same",
            "peak_rss_kib": 300,
            "runner_peak_rss_kib": 400,
        }
        self.assertEqual(
            v37.reproducible_view(first), v37.reproducible_view(second)
        )

    def test_outcome_isolation_contract_preserves_negative_read_flags(self):
        value = dict(v37.OUTCOME_ISOLATION_CONTRACT)
        self.assertTrue(v37.outcome_isolation_exact(value))
        value["v36_effect_payload_read"] = True
        self.assertFalse(v37.outcome_isolation_exact(value))


if __name__ == "__main__":
    unittest.main()
