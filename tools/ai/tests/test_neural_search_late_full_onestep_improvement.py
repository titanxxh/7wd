from __future__ import annotations

import dataclasses
import unittest

from tools.ai.neural_search import late_full_onestep_improvement as v39


@dataclasses.dataclass(frozen=True)
class Descriptor:
    partition: str
    generation: int
    pair_index: int


class LateFullOneStepImprovementTest(unittest.TestCase):
    def test_selector_is_deterministic_and_excludes_v38(self) -> None:
        descriptors = []
        for partition in v39.PARTITIONS:
            per_cell = v39.SOURCE_CELL_ROOTS[partition]
            for generation in v39.GENERATIONS:
                excluded = next(
                    pair_index
                    for value_partition, value_generation, pair_index in v39.EXCLUDED_V38_IDENTITIES
                    if value_partition == partition and value_generation == generation
                )
                pair_indexes = list(range(per_cell))
                if excluded not in pair_indexes:
                    pair_indexes[-1] = excluded
                for pair_index in pair_indexes:
                    descriptors.append(
                        Descriptor(
                            partition=partition,
                            generation=generation,
                            pair_index=pair_index,
                        )
                    )
        selected = v39.select_pair_descriptors(descriptors, enforce_frozen=False)
        self.assertEqual(len(selected), v39.EXPECTED_ROOTS)
        self.assertEqual(
            selected, v39.select_pair_descriptors(descriptors, enforce_frozen=False)
        )
        self.assertFalse(
            set(v39.root_identities(selected)) & v39.EXCLUDED_V38_IDENTITIES
        )

    def test_selector_rejects_wrong_partition_counts(self) -> None:
        with self.assertRaisesRegex(v39.LateFullOneStepImprovementError, "partition"):
            v39.select_pair_descriptors([], enforce_frozen=False)

    def test_action_q_values_and_tie_break(self) -> None:
        values = ([1] * 16, [1] * 8 + [0] * 8, [1] * 16)
        q_values = v39.action_q_values(values)
        self.assertEqual(q_values, (1.0, 0.5, 1.0))
        self.assertEqual(v39.top_action((9, 11, 13), q_values), 9)

    def test_action_q_values_reject_bad_lattice(self) -> None:
        with self.assertRaisesRegex(v39.LateFullOneStepImprovementError, "lattice"):
            v39.action_q_values(([1] * 15, [0] * 16))
        with self.assertRaisesRegex(v39.LateFullOneStepImprovementError, "return"):
            v39.action_q_values(([2] * 16, [0] * 16))

    def test_root_metrics_measure_onestep_policy_improvement(self) -> None:
        metrics = v39.root_metrics(
            actions=(7, 9, 11),
            terminal_returns=([-1] * 16, [0] * 16, [1] * 16),
            onestep_action=9,
        )
        self.assertEqual(metrics["best_action"], 11)
        self.assertEqual(metrics["improvement"], 1.0)
        self.assertTrue(metrics["best_differs"])

    @staticmethod
    def _passing_roots() -> list[dict[str, object]]:
        roots = []
        for generation in v39.GENERATIONS:
            for local in range(3):
                roots.append(
                    {
                        "actor": (generation + local) % 2,
                        "generation": generation,
                        "improvement": 0.125,
                        "q_range": 0.25,
                        "best_differs": True,
                    }
                )
        return roots

    def test_qualification_gates_accept_frozen_thresholds(self) -> None:
        result = v39.qualification_gates(
            roots=self._passing_roots(),
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertTrue(result["go"])
        self.assertTrue(all(result["gates"].values()))

    def test_qualification_gates_reject_weak_signal(self) -> None:
        roots = self._passing_roots()
        for root in roots[:7]:
            root["improvement"] = 0.0
            root["best_differs"] = False
        result = v39.qualification_gates(
            roots=roots,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertFalse(result["go"])
        self.assertFalse(result["gates"]["positive_roots"])
        self.assertFalse(result["gates"]["median_improvement"])

    def test_reproducible_view_removes_only_runtime_fields(self) -> None:
        value = {
            "timing": {"elapsed": 1.0},
            "resource": {"rss": 1},
            "roots": [
                {
                    "improvement": 0.125,
                    "runner": {
                        "elapsed_seconds": 1.0,
                        "peak_rss_kib": 2,
                        "teacher_trace_hash": "abc",
                    },
                }
            ],
        }
        self.assertEqual(
            v39.reproducible_view(value),
            {
                "roots": [
                    {
                        "improvement": 0.125,
                        "runner": {"teacher_trace_hash": "abc"},
                    }
                ]
            },
        )


if __name__ == "__main__":
    unittest.main()
