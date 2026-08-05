import unittest

from tools.ai.neural_search.frozen_export import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    FrozenExportError,
    benchmark_passes,
    latency_metrics,
    resource_passes,
)


class FrozenExportTest(unittest.TestCase):
    def test_freezes_new_strength_domains(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-anchored-frozen-v1-screen", 54_784, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-anchored-frozen-v1-confirmation", 54_912, 32),
        )
        self.assertEqual(
            (
                REPLICATION_EVALUATION_SET,
                REPLICATION_ROOT_START,
                REPLICATION_ROOT_COUNT,
            ),
            ("learner-anchored-frozen-v1-replication", 55_040, 64),
        )

    def test_latency_metrics_use_the_frozen_nearest_rank_index(self):
        metrics = latency_metrics(list(range(1, 257)))
        self.assertEqual(metrics["samples"], 256)
        self.assertEqual(metrics["p50_ns"], 128.5)
        self.assertEqual(metrics["p95_ns"], 243)
        self.assertEqual(metrics["max_ns"], 256)

    def test_latency_metrics_reject_wrong_cardinality(self):
        with self.assertRaisesRegex(FrozenExportError, "samples"):
            latency_metrics([1] * 255)

    def test_benchmark_requires_latency_and_speedup(self):
        report = {
            "original": {"p95_ns": 16_000_000},
            "frozen": {"p95_ns": 4_000_000},
            "p95_speedup": 4.0,
        }
        self.assertTrue(benchmark_passes(report))
        report["frozen"]["p95_ns"] = 4_000_001
        self.assertFalse(benchmark_passes(report))
        report["frozen"]["p95_ns"] = 3_999_999
        report["p95_speedup"] = 3.99
        self.assertFalse(benchmark_passes(report))

    def test_resource_gate_is_strictly_below_eight_gibibytes(self):
        self.assertTrue(resource_passes({"process_peak_rss_kb": 8_388_607}))
        self.assertFalse(resource_passes({"process_peak_rss_kb": 8_388_608}))
        with self.assertRaisesRegex(FrozenExportError, "snapshot"):
            resource_passes({"process_peak_rss_kb": True})


if __name__ == "__main__":
    unittest.main()
