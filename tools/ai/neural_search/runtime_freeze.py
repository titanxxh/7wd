from __future__ import annotations

from collections.abc import Mapping


RUN_CONTRACT_ID = "rapid-v20-identity-preserving-runtime-freeze-v1"
REPORT_CONTRACT_ID = (
    "rapid-v20-identity-preserving-runtime-freeze-report-v1"
)
LOCK_CONTRACT_ID = "rapid-v20-identity-preserving-runtime-freeze-lock-v1"
SCREEN_EVALUATION_SET = "learner-anchored-runtime-frozen-v1-screen"
SCREEN_ROOT_START = 55_168
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = (
    "learner-anchored-runtime-frozen-v1-confirmation"
)
CONFIRMATION_ROOT_START = 55_296
CONFIRMATION_ROOT_COUNT = 32
REPLICATION_EVALUATION_SET = (
    "learner-anchored-runtime-frozen-v1-replication"
)
REPLICATION_ROOT_START = 55_424
REPLICATION_ROOT_COUNT = 64
STRENGTH_ROOT_DOMAINS = (
    (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
    (
        CONFIRMATION_EVALUATION_SET,
        CONFIRMATION_ROOT_START,
        CONFIRMATION_ROOT_COUNT,
    ),
    (REPLICATION_EVALUATION_SET, REPLICATION_ROOT_START, REPLICATION_ROOT_COUNT),
)
EXPECTED_V19_SCREEN_REPORT_SHA256 = (
    "68a4974da000abc5de6cb99e037c3b5398721a67554edaf5fbfe78dc60292015"
)
EXPECTED_V19_SCREEN_EVALUATION_SHA256 = (
    "db1a4e684b31b8b0b5e5ee2c35dbd24383700f9d88fe4a155e954d495c6ab01f"
)
EXPECTED_FORMAL_SOURCE_COMMIT = "0ae46cc42f2282ef79f4fdddd319c9f522893c2e"
EXPECTED_FORMAL_REPORT_SHA256 = (
    "7d5611840cf3f176707d37a7b0bcee2400f2a956a061fdaa62a44a8c0f55d340"
)
EXPECTED_RUNTIME_LOCK_SHA256 = (
    "474603322dbac54c690525293ca0f582abec54566c730b9e00e2ba0b315641f7"
)
EXPECTED_PARITY_REPORT_SHA256 = (
    "cd34dfe2da0c6f90f9fc14c65a547da76de071a4b67ff15b3c9d25a9c2d69c58"
)
EXPECTED_BENCHMARK_REPORT_SHA256 = (
    "c051dcce9b264fe1d086fba7ca0f17c505e942e9cd03361e5dd5a958f29ede62"
)
EXPECTED_RUNNER_REPORT_SHA256 = (
    "4a44bbd8f99b66669299c1b1cffd5218f4dceb00803434d7c3b4ea172b2827a0"
)
EXPECTED_RUNNER_SHA256 = (
    "35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1"
)
EXPECTED_CANDIDATE_POLICY_SHA256 = (
    "8daf54b72d2de6ba60e7393a95ab085e95eb5614281390a7ab9567f7c9fbb418"
)
EXPECTED_CANDIDATE_POLICY_ID = "6294786706653159703"
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_POLICY_ID = "11908397134659862977"
MAXIMUM_SECONDS = 120
MAXIMUM_PEAK_RSS_KB = 8 * 1024 * 1024


class RuntimeFreezeError(RuntimeError):
    pass


def validate_v19_screen_boundary(report: Mapping[str, object]) -> str:
    evidence = report.get("evidence", {})
    if (
        not isinstance(evidence, Mapping)
        or report.get("contract_id") != "rapid-v19-frozen-screen-report-v1"
        or report.get("report_sha256") != EXPECTED_V19_SCREEN_REPORT_SHA256
        or report.get("verdict") != "NO-GO"
        or evidence.get("screen_report_sha256")
        != EXPECTED_V19_SCREEN_EVALUATION_SHA256
        or evidence.get("outcome_gate") is not False
        or evidence.get("performance_and_resources") is not True
        or evidence.get("confirmation_read") is not False
        or evidence.get("replication_read") is not False
    ):
        raise RuntimeFreezeError("Rapid v19 Screen boundary identity differs")
    return EXPECTED_V19_SCREEN_REPORT_SHA256


def validate_runtime_contracts(
    *,
    candidate: Mapping[str, object],
    parent: Mapping[str, object],
    candidate_bundle_sha256: str,
    candidate_policy_id: str,
    parent_bundle_sha256: str,
    parent_policy_id: str,
) -> None:
    if candidate != {
        "ok": True,
        "policy_hash": candidate_bundle_sha256,
        "policy_id": candidate_policy_id,
        "runtime_model_transform": "torch-jit-freeze-v1",
    } or parent != {
        "ok": True,
        "policy_hash": parent_bundle_sha256,
        "policy_id": parent_policy_id,
        "runtime_model_transform": "none-v1",
    }:
        raise RuntimeFreezeError("runtime freeze contract identity differs")


def validate_formal_evidence(
    *,
    report: Mapping[str, object],
    runtime_lock: Mapping[str, object],
    parity: Mapping[str, object],
    benchmark: Mapping[str, object],
    runner_report: Mapping[str, object],
    parent_bundle: Mapping[str, object],
    candidate_bundle: Mapping[str, object],
) -> dict[str, object]:
    inputs = report.get("inputs", {})
    isolation = report.get("isolation", {})
    runtime = report.get("runtime", {})
    runtime_contracts = runner_report.get("runtime_contracts", {})
    checks = runner_report.get("checks", {})
    root_domains = runner_report.get("root_domains", {})
    model = candidate_bundle.get("model", {})
    search = candidate_bundle.get("search", {})
    if not all(
        isinstance(value, Mapping)
        for value in (
            inputs,
            isolation,
            runtime,
            runtime_contracts,
            checks,
            root_domains,
            model,
            search,
        )
    ):
        raise RuntimeFreezeError("Rapid v20 formal evidence identity differs")
    expected_domains = {
        evaluation_set: {
            "root_start": root_start,
            "root_count": root_count,
            "zero_count_rejected": True,
        }
        for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
    }
    try:
        raw_p95 = int(benchmark["raw"]["p95_ns"])
        frozen_p95 = int(benchmark["runtime_frozen"]["p95_ns"])
        speedup = float(benchmark["p95_speedup"])
        raw_samples = benchmark["samples_ns"]["raw"]
        frozen_samples = benchmark["samples_ns"]["runtime_frozen"]
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeFreezeError(
            "Rapid v20 formal evidence identity differs"
        ) from error
    expected_candidate_runtime = {
        "ok": True,
        "policy_hash": EXPECTED_CANDIDATE_BUNDLE_SHA256,
        "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
        "runtime_model_transform": "torch-jit-freeze-v1",
    }
    expected_parent_runtime = {
        "ok": True,
        "policy_hash": EXPECTED_PARENT_BUNDLE_SHA256,
        "policy_id": EXPECTED_PARENT_POLICY_ID,
        "runtime_model_transform": "none-v1",
    }
    if (
        report.get("contract_id") != REPORT_CONTRACT_ID
        or report.get("run_contract_id") != RUN_CONTRACT_ID
        or report.get("report_sha256") != EXPECTED_FORMAL_REPORT_SHA256
        or report.get("source_commit") != EXPECTED_FORMAL_SOURCE_COMMIT
        or report.get("clean_worktree") is not True
        or report.get("verdict") != "GO"
        or report.get("runtime_lock") != runtime_lock
        or report.get("parity") != parity
        or report.get("benchmark") != benchmark
        or report.get("runner") != runner_report
        or any(value is not False for value in isolation.values())
        or set(isolation)
        != {
            "new_logical_games_generated",
            "new_policy_saved",
            "replay_refetched",
            "selection_read",
            "strength_roots_read",
            "test_read",
            "training_run",
            "v18_game_payload_read",
            "v19_game_payload_read",
            "validation_read",
        }
        or inputs.get("candidate_bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or inputs.get("candidate_policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or inputs.get("parent_bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or inputs.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or inputs.get("v19_screen_report_sha256")
        != EXPECTED_V19_SCREEN_REPORT_SHA256
        or runtime.get("deadline_passed") is not True
        or runtime.get("peak_rss_passed") is not True
        or runtime_lock.get("lock_sha256") != EXPECTED_RUNTIME_LOCK_SHA256
        or runtime_lock.get("candidate_bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or runtime_lock.get("candidate_policy_sha256")
        != EXPECTED_CANDIDATE_POLICY_SHA256
        or runtime_lock.get("candidate_policy_id")
        != EXPECTED_CANDIDATE_POLICY_ID
        or runtime_lock.get("parent_bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or runtime_lock.get("runtime_model_transform")
        != "torch-jit-freeze-v1"
        or runtime_lock.get("parity_report_sha256")
        != EXPECTED_PARITY_REPORT_SHA256
        or runtime_lock.get("benchmark_report_sha256")
        != EXPECTED_BENCHMARK_REPORT_SHA256
        or runtime_lock.get("runner_report_sha256")
        != EXPECTED_RUNNER_REPORT_SHA256
        or runtime_lock.get("strength_status") != "unread"
        or parity.get("report_sha256") != EXPECTED_PARITY_REPORT_SHA256
        or parity.get("runtime_model_transform") != "torch-jit-freeze-v1"
        or parity.get("states") != 8192
        or parity.get("logits_bit_exact") is not True
        or parity.get("value_bit_exact") is not True
        or parity.get("argmax_exact") is not True
        or parity.get("illegal_mask_exact") is not True
        or parity.get("maximum_absolute_error") != 0.0
        or benchmark.get("report_sha256")
        != EXPECTED_BENCHMARK_REPORT_SHA256
        or benchmark.get("passed") is not True
        or len(raw_samples) != 256
        or len(frozen_samples) != 256
        or raw_p95 <= frozen_p95
        or frozen_p95 > 4_000_000
        or speedup < 4.0
        or runner_report.get("report_sha256")
        != EXPECTED_RUNNER_REPORT_SHA256
        or runner_report.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or runtime_contracts.get("candidate") != expected_candidate_runtime
        or runtime_contracts.get("parent") != expected_parent_runtime
        or set(checks)
        != {"bundle-contract", "bundle-search-contract", "bundle-route-parity"}
        or any(check.get("ok") is not True for check in checks.values())
        or root_domains.get("ok") is not True
        or root_domains.get("domains") != expected_domains
        or parent_bundle.get("bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or parent_bundle.get("policy_id") != EXPECTED_PARENT_POLICY_ID
        or candidate_bundle.get("bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate_bundle.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or model.get("sha256") != EXPECTED_CANDIDATE_POLICY_SHA256
        or model.get("architecture") != "anchored-structured-residual-v1"
        or search.get("id") != "release-search-v1"
    ):
        raise RuntimeFreezeError("Rapid v20 formal evidence identity differs")
    return {
        "formal_source_commit": EXPECTED_FORMAL_SOURCE_COMMIT,
        "formal_report_sha256": EXPECTED_FORMAL_REPORT_SHA256,
        "runtime_lock_sha256": EXPECTED_RUNTIME_LOCK_SHA256,
        "parity_report_sha256": EXPECTED_PARITY_REPORT_SHA256,
        "benchmark_report_sha256": EXPECTED_BENCHMARK_REPORT_SHA256,
        "runner_report_sha256": EXPECTED_RUNNER_REPORT_SHA256,
        "runner_sha256": EXPECTED_RUNNER_SHA256,
        "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
        "candidate_policy_sha256": EXPECTED_CANDIDATE_POLICY_SHA256,
        "candidate_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "parent_policy_id": EXPECTED_PARENT_POLICY_ID,
    }
