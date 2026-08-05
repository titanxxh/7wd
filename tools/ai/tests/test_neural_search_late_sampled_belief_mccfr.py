from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from tools.ai.neural_search import late_sampled_belief_mccfr as v38
from tools.ai.neural_search.split import semantic_sha256


def _source_descriptors() -> tuple[SimpleNamespace, ...]:
    result = []
    for partition in v38.PARTITIONS:
        for generation in v38.GENERATIONS:
            for pair_index in range(v38.SOURCE_CELL_ROOTS[partition]):
                result.append(
                    SimpleNamespace(
                        partition=partition,
                        generation=generation,
                        pair_index=pair_index,
                    )
                )
    return tuple(result)


def _gate_roots() -> list[dict[str, object]]:
    return [
        {
            "partition": partition,
            "generation": generation,
            "checkpoint_tv": 0.10,
            "seed_tv": 0.12,
            "teacher_behavior_js": 0.01,
            "top1_different": index < 3,
        }
        for index, (partition, generation, _) in enumerate(
            v38.EXPECTED_SELECTED_IDENTITIES
        )
    ]


class LateSampledBeliefMCCFRTest(unittest.TestCase):
    def test_preregistered_contract_is_exact(self):
        self.assertEqual(v38.WORLD_SUPPORT, 16)
        self.assertEqual(v38.SOLVER_SEEDS, (11, 23, 37))
        self.assertEqual(v38.CHECKPOINTS, (25_000, 50_000))
        self.assertEqual(v38.SEED_WORKERS, 3)
        self.assertEqual(v38.ROOT_WORKERS, 4)
        self.assertEqual(v38.TOTAL_DEADLINE_SECONDS, 600)
        self.assertEqual(v38.FIRST_PROGRESS_DEADLINE_SECONDS, 60)
        self.assertEqual(len(v38.EXPECTED_SELECTED_IDENTITIES), 12)
        self.assertEqual(
            semantic_sha256(
                [
                    {
                        "partition": partition,
                        "generation": generation,
                        "pair_index": pair_index,
                    }
                    for partition, generation, pair_index in (
                        v38.EXPECTED_SELECTED_IDENTITIES
                    )
                ]
            ),
            v38.ROOT_IDENTITY_SHA256,
        )

    def test_selector_is_order_independent_and_cell_stratified(self):
        source = _source_descriptors()
        first = v38.select_pair_descriptors(source, enforce_frozen=False)
        second = v38.select_pair_descriptors(
            tuple(reversed(source)), enforce_frozen=False
        )
        self.assertEqual(v38.root_identities(first), v38.root_identities(second))
        self.assertEqual(len(first), 12)
        self.assertEqual(
            {(item.partition, item.generation) for item in first},
            {
                (partition, generation)
                for partition in v38.PARTITIONS
                for generation in v38.GENERATIONS
            },
        )

    def test_selector_rejects_partial_source_domain(self):
        with self.assertRaises(v38.LateSampledBeliefMCCFRError):
            v38.select_pair_descriptors(
                _source_descriptors()[:-1], enforce_frozen=False
            )

    def test_distribution_metrics_and_top1_tie_break(self):
        self.assertAlmostEqual(v38.total_variation((0.75, 0.25), (0.5, 0.5)), 0.25)
        self.assertEqual(v38.js_divergence((0.5, 0.5), (0.5, 0.5)), 0.0)
        self.assertAlmostEqual(v38.js_divergence((1.0, 0.0), (0.0, 1.0)), math.log(2.0))
        self.assertEqual(v38.mean_policy(((0.5, 0.5), (1.0, 0.0))), (0.75, 0.25))
        self.assertEqual(v38.top_action((20, 10), (0.5, 0.5)), 10)

    def test_qualification_gate_boundaries_pass_exactly(self):
        gates = v38.qualification_gates(
            roots=_gate_roots(),
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertTrue(gates["passed"])
        self.assertEqual(gates["metrics"]["checkpoint_root_count"], 12)
        self.assertEqual(gates["metrics"]["seed_root_count"], 12)
        self.assertEqual(gates["metrics"]["top1_differences"], 3)

    def test_gate_fails_stability_information_and_coverage_independently(self):
        roots = _gate_roots()
        for root in roots:
            if root["partition"] == "audit":
                root["checkpoint_tv"] = 0.151
        roots[0]["teacher_behavior_js"] = 0.0
        roots[1]["teacher_behavior_js"] = 0.0
        roots[2]["teacher_behavior_js"] = 0.0
        roots[0]["top1_different"] = False
        gates = v38.qualification_gates(
            roots=roots,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertFalse(gates["passed"])
        self.assertFalse(gates["checks"]["partition_coverage"])
        self.assertFalse(gates["checks"]["top1_differences"])

    def test_reproducible_view_recursively_excludes_runtime_only(self):
        first = {
            "roots": [{"policy": [0.5, 0.5], "elapsed_seconds": 1.0}],
            "peak_rss_kib": 100,
        }
        second = {
            "roots": [{"policy": [0.5, 0.5], "elapsed_seconds": 9.0}],
            "peak_rss_kib": 200,
        }
        self.assertEqual(v38.reproducible_view(first), v38.reproducible_view(second))
        second["roots"][0]["policy"] = [0.6, 0.4]
        self.assertNotEqual(v38.reproducible_view(first), v38.reproducible_view(second))

    def test_outcome_isolation_preserves_negative_read_flags(self):
        value = dict(v38.OUTCOME_ISOLATION_CONTRACT)
        self.assertTrue(v38.outcome_isolation_exact(value))
        value["source_terminal_return_read"] = True
        self.assertFalse(v38.outcome_isolation_exact(value))


if __name__ == "__main__":
    unittest.main()
