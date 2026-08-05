from __future__ import annotations

from collections.abc import Mapping

from .frozen_export import (
    BENCHMARK_P95_LIMIT_NS,
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    STRENGTH_ROOT_DOMAINS,
)


SCREEN_RUN_CONTRACT_ID = "rapid-v19-frozen-screen-v1"
SCREEN_REPORT_CONTRACT_ID = "rapid-v19-frozen-screen-report-v1"
EXPECTED_EXPORT_SOURCE_COMMIT = (
    "2dd7841af0ef39ca3714a2494128efa49ecc3edb"
)
EXPECTED_EXPORT_REPORT_SHA256 = (
    "2d7b9c51435802de5f9fede22e45a055d7136d6815a9e1fe81aefcd5b2080a25"
)
EXPECTED_EXPORT_LOCK_SHA256 = (
    "284135694b0bd1b749f2a7fb877c6c03fd62e4b6adcadf29920316293a4c6c7e"
)
EXPECTED_PARITY_REPORT_SHA256 = (
    "e706edd2187a1c157bb48d3240cc0fa0e024779f55ed593d4a9ecf407b34fc56"
)
EXPECTED_BENCHMARK_REPORT_SHA256 = (
    "6d02aac283b994e3374538fc270d1e788dd209f6fe8506ce6a1c1ed12e8f6b65"
)
EXPECTED_RUNNER_REPORT_SHA256 = (
    "f7c5d770816eae2a150e86eb3545468a3c3b908a6a0ba9e7b96a2a6cd269699c"
)
EXPECTED_RUNNER_SHA256 = (
    "1aedba5dcd0af68fbec32c375e826e6f980d890390a8ce0bfe2828705e2077c8"
)
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_ORIGINAL_BUNDLE_SHA256 = (
    "575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "b3cebb60e14af064efa7bcf858e6c02df81f1e816c209b470f2cf3ed2e1cacea"
)
EXPECTED_CANDIDATE_POLICY_SHA256 = (
    "c05fd46ec5c21d7023df7f19cf4c514be3b026b5da46f04bc0297bc50f3c2159"
)
EXPECTED_CANDIDATE_POLICY_ID = "12956499202762535012"
MAXIMUM_SCREEN_SECONDS = 45 * 60


class FrozenStrengthError(RuntimeError):
    pass


def _summary(report: Mapping[str, object]) -> tuple[float, float, float]:
    try:
        summary = report["summary"]
        return (
            float(summary["paired_mean_score"]),
            float(summary["by_seat"]["0"]["mean_score"]),
            float(summary["by_seat"]["1"]["mean_score"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise FrozenStrengthError("Rapid v19 strength summary is invalid") from error


def screen_passes(report: Mapping[str, object]) -> bool:
    overall, seat_zero, seat_one = _summary(report)
    return overall >= 0.5625 and seat_zero >= 0.5 and seat_one >= 0.5


def performance_passes(report: Mapping[str, object]) -> bool:
    try:
        peak_rss_kb = report["peak_rss_kb"]
        timings = report["summary"]["timings_ns"]
        candidate_p95 = timings["candidate"]["decision"]["p95"]
        opponent_p95 = timings["opponent"]["decision"]["p95"]
    except (KeyError, TypeError) as error:
        raise FrozenStrengthError(
            "Rapid v19 strength performance evidence is invalid"
        ) from error
    values = (peak_rss_kb, candidate_p95, opponent_p95)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in values
    ):
        raise FrozenStrengthError(
            "Rapid v19 strength performance evidence is invalid"
        )
    return (
        peak_rss_kb < 4 * 1024 * 1024
        and candidate_p95 <= 500_000_000
        and opponent_p95 <= 500_000_000
    )


def validate_export_evidence(
    *,
    report: Mapping[str, object],
    export_lock: Mapping[str, object],
    parity: Mapping[str, object],
    benchmark: Mapping[str, object],
    runner_report: Mapping[str, object],
    parent_bundle: Mapping[str, object],
    candidate_bundle: Mapping[str, object],
) -> dict[str, object]:
    isolation = report.get("isolation", {})
    inputs = report.get("inputs", {})
    runtime = report.get("runtime", {})
    checks = runner_report.get("checks", {})
    root_domains = runner_report.get("root_domains", {})
    model = candidate_bundle.get("model", {})
    training = candidate_bundle.get("training", {})
    search = candidate_bundle.get("search", {})
    if not all(
        isinstance(value, Mapping)
        for value in (
            isolation,
            inputs,
            runtime,
            checks,
            root_domains,
            model,
            training,
            search,
        )
    ):
        raise FrozenStrengthError("Rapid v19 export evidence identity differs")
    expected_domains = {
        evaluation_set: {
            "root_start": root_start,
            "root_count": root_count,
            "zero_count_rejected": True,
        }
        for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
    }
    try:
        original_p95 = int(benchmark["original"]["p95_ns"])
        frozen_p95 = int(benchmark["frozen"]["p95_ns"])
        speedup = float(benchmark["p95_speedup"])
        original_samples = benchmark["samples_ns"]["original"]
        frozen_samples = benchmark["samples_ns"]["frozen"]
    except (KeyError, TypeError, ValueError) as error:
        raise FrozenStrengthError(
            "Rapid v19 export evidence identity differs"
        ) from error
    if (
        report.get("contract_id")
        != "rapid-v19-bit-exact-frozen-export-report-v1"
        or report.get("run_contract_id")
        != "rapid-v19-bit-exact-frozen-export-v1"
        or report.get("report_sha256") != EXPECTED_EXPORT_REPORT_SHA256
        or report.get("source_commit") != EXPECTED_EXPORT_SOURCE_COMMIT
        or report.get("clean_worktree") is not True
        or report.get("verdict") != "GO"
        or report.get("bundle") != candidate_bundle
        or report.get("export_lock") != export_lock
        or report.get("parity") != parity
        or report.get("benchmark") != benchmark
        or report.get("runner") != runner_report
        or any(value is not False for value in isolation.values())
        or set(isolation)
        != {
            "new_logical_games_generated",
            "replay_refetched",
            "selection_read",
            "strength_roots_read",
            "test_read",
            "training_run",
            "v18_game_payload_read",
            "validation_read",
        }
        or inputs.get("candidate_bundle_sha256")
        != EXPECTED_ORIGINAL_BUNDLE_SHA256
        or inputs.get("parent_bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or inputs.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or runtime.get("deadline_passed") is not True
        or runtime.get("peak_rss_passed") is not True
        or export_lock.get("lock_sha256") != EXPECTED_EXPORT_LOCK_SHA256
        or export_lock.get("frozen_bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or export_lock.get("frozen_policy_sha256")
        != EXPECTED_CANDIDATE_POLICY_SHA256
        or export_lock.get("frozen_policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or export_lock.get("parity_report_sha256")
        != EXPECTED_PARITY_REPORT_SHA256
        or export_lock.get("benchmark_report_sha256")
        != EXPECTED_BENCHMARK_REPORT_SHA256
        or export_lock.get("runner_report_sha256")
        != EXPECTED_RUNNER_REPORT_SHA256
        or export_lock.get("strength_status") != "unread"
        or parity.get("report_sha256") != EXPECTED_PARITY_REPORT_SHA256
        or parity.get("states") != 8192
        or parity.get("logits_bit_exact") is not True
        or parity.get("value_bit_exact") is not True
        or parity.get("argmax_exact") is not True
        or parity.get("illegal_mask_exact") is not True
        or parity.get("maximum_absolute_error") != 0.0
        or benchmark.get("report_sha256") != EXPECTED_BENCHMARK_REPORT_SHA256
        or benchmark.get("passed") is not True
        or len(original_samples) != 256
        or len(frozen_samples) != 256
        or original_p95 <= frozen_p95
        or frozen_p95 > BENCHMARK_P95_LIMIT_NS
        or speedup < 4.0
        or runner_report.get("report_sha256")
        != EXPECTED_RUNNER_REPORT_SHA256
        or runner_report.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or set(checks)
        != {"bundle-contract", "bundle-search-contract", "bundle-route-parity"}
        or any(check.get("ok") is not True for check in checks.values())
        or root_domains.get("ok") is not True
        or root_domains.get("domains") != expected_domains
        or parent_bundle.get("bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or candidate_bundle.get("bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate_bundle.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or model.get("sha256") != EXPECTED_CANDIDATE_POLICY_SHA256
        or model.get("architecture") != "anchored-structured-residual-v1"
        or training.get("checkpoint_sha256")
        != export_lock.get("checkpoint_sha256")
        or training.get("run_seed") != 20260805
        or search.get("id") != "release-search-v1"
    ):
        raise FrozenStrengthError("Rapid v19 export evidence identity differs")
    return {
        "export_source_commit": EXPECTED_EXPORT_SOURCE_COMMIT,
        "export_report_sha256": EXPECTED_EXPORT_REPORT_SHA256,
        "export_lock_sha256": EXPECTED_EXPORT_LOCK_SHA256,
        "parity_report_sha256": EXPECTED_PARITY_REPORT_SHA256,
        "benchmark_report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
        "runner_report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
        "candidate_policy_sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
        "candidate_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
    }
