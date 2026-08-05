import copy
import unittest

from tools.ai.neural_search.frozen_strength import (
    EXPECTED_BENCHMARK_REPORT_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_CANDIDATE_POLICY_SHA256,
    EXPECTED_EXPORT_LOCK_SHA256,
    EXPECTED_EXPORT_REPORT_SHA256,
    EXPECTED_EXPORT_SOURCE_COMMIT,
    EXPECTED_ORIGINAL_BUNDLE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARITY_REPORT_SHA256,
    EXPECTED_RUNNER_REPORT_SHA256,
    EXPECTED_RUNNER_SHA256,
    FrozenStrengthError,
    performance_passes,
    screen_passes,
    validate_export_evidence,
)
from tools.ai.neural_search.frozen_export import STRENGTH_ROOT_DOMAINS


def summary(overall, seat_zero, seat_one):
    return {
        "peak_rss_kb": 1_000_000,
        "summary": {
            "paired_mean_score": overall,
            "by_seat": {
                "0": {"mean_score": seat_zero},
                "1": {"mean_score": seat_one},
            },
            "timings_ns": {
                "candidate": {"decision": {"p95": 500_000_000}},
                "opponent": {"decision": {"p95": 500_000_000}},
            },
        },
    }


class FrozenStrengthTest(unittest.TestCase):
    def _evidence(self):
        parity = {
            "report_sha256": EXPECTED_PARITY_REPORT_SHA256,
            "states": 8192,
            "logits_bit_exact": True,
            "value_bit_exact": True,
            "argmax_exact": True,
            "illegal_mask_exact": True,
            "maximum_absolute_error": 0.0,
        }
        benchmark = {
            "report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
            "passed": True,
            "original": {"p95_ns": 16_000_000},
            "frozen": {"p95_ns": 4_000_000},
            "p95_speedup": 4.0,
            "samples_ns": {
                "original": [16_000_000] * 256,
                "frozen": [4_000_000] * 256,
            },
        }
        domains = {
            evaluation_set: {
                "root_start": root_start,
                "root_count": root_count,
                "zero_count_rejected": True,
            }
            for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
        }
        runner = {
            "report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
            "runner_sha256": EXPECTED_RUNNER_SHA256,
            "checks": {
                "bundle-contract": {"ok": True},
                "bundle-search-contract": {"ok": True},
                "bundle-route-parity": {"ok": True},
            },
            "root_domains": {"ok": True, "domains": domains},
        }
        export_lock = {
            "lock_sha256": EXPECTED_EXPORT_LOCK_SHA256,
            "checkpoint_sha256": "checkpoint",
            "frozen_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "frozen_policy_sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
            "frozen_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "parity_report_sha256": EXPECTED_PARITY_REPORT_SHA256,
            "benchmark_report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
            "runner_report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
            "strength_status": "unread",
        }
        parent = {"bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256}
        candidate = {
            "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
            "model": {
                "sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
                "architecture": "anchored-structured-residual-v1",
            },
            "training": {
                "checkpoint_sha256": "checkpoint",
                "run_seed": 20260805,
            },
            "search": {"id": "release-search-v1"},
        }
        isolation = {
            "new_logical_games_generated": False,
            "replay_refetched": False,
            "selection_read": False,
            "strength_roots_read": False,
            "test_read": False,
            "training_run": False,
            "v18_game_payload_read": False,
            "validation_read": False,
        }
        report = {
            "contract_id": "rapid-v19-bit-exact-frozen-export-report-v1",
            "run_contract_id": "rapid-v19-bit-exact-frozen-export-v1",
            "report_sha256": EXPECTED_EXPORT_REPORT_SHA256,
            "source_commit": EXPECTED_EXPORT_SOURCE_COMMIT,
            "clean_worktree": True,
            "verdict": "GO",
            "bundle": candidate,
            "export_lock": export_lock,
            "parity": parity,
            "benchmark": benchmark,
            "runner": runner,
            "isolation": isolation,
            "inputs": {
                "candidate_bundle_sha256": EXPECTED_ORIGINAL_BUNDLE_SHA256,
                "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                "runner_sha256": EXPECTED_RUNNER_SHA256,
            },
            "runtime": {
                "deadline_passed": True,
                "peak_rss_passed": True,
            },
        }
        return {
            "report": report,
            "export_lock": export_lock,
            "parity": parity,
            "benchmark": benchmark,
            "runner_report": runner,
            "parent_bundle": parent,
            "candidate_bundle": candidate,
        }

    def test_screen_requires_overall_and_both_seats(self):
        self.assertTrue(screen_passes(summary(0.5625, 0.5, 0.5)))
        self.assertFalse(screen_passes(summary(0.546875, 0.5, 0.59375)))
        self.assertFalse(screen_passes(summary(0.5625, 0.4375, 0.6875)))

    def test_performance_gate_includes_both_sides_and_rss(self):
        report = summary(0.5625, 0.5, 0.5)
        self.assertTrue(performance_passes(report))
        report["summary"]["timings_ns"]["candidate"]["decision"]["p95"] += 1
        self.assertFalse(performance_passes(report))
        report = summary(0.5625, 0.5, 0.5)
        report["peak_rss_kb"] = 4 * 1024 * 1024
        self.assertFalse(performance_passes(report))

    def test_accepts_exact_export_evidence(self):
        evidence = self._evidence()
        result = validate_export_evidence(**evidence)
        self.assertEqual(
            result["candidate_bundle_sha256"],
            EXPECTED_CANDIDATE_BUNDLE_SHA256,
        )
        self.assertEqual(
            result["export_report_sha256"], EXPECTED_EXPORT_REPORT_SHA256
        )

    def test_rejects_any_export_identity_drift(self):
        evidence = copy.deepcopy(self._evidence())
        evidence["runner_report"]["checks"]["bundle-route-parity"]["ok"] = False
        evidence["report"]["runner"] = evidence["runner_report"]
        with self.assertRaisesRegex(FrozenStrengthError, "identity"):
            validate_export_evidence(**evidence)


if __name__ == "__main__":
    unittest.main()
