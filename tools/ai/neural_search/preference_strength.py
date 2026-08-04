from __future__ import annotations

from collections.abc import Mapping


RUN_CONTRACT_ID = "rapid-v15-one-step-preference-strength-v1"
REPORT_CONTRACT_ID = "rapid-v15-one-step-preference-strength-report-v1"
EXPECTED_OFFLINE_SOURCE_COMMIT = "1c24dd38dd8d27d6e59fe38ffff51a7898cf4d05"
EXPECTED_OFFLINE_RUN_MANIFEST_SHA256 = (
    "58b2768ffa8efbe834c0410dc4e8fee508d7b04109cd002009c9f646a5945e1c"
)
EXPECTED_OFFLINE_REPORT_SHA256 = (
    "ad1e9deba013d1d4cefc81c9c6e77b8df46ed30240a9ccaa371e86a4b2345fb0"
)
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "0024b0229845f73fc968d31d7dc375c7a2b9943d56a62be1fabd9b5509f0149d"
)
EXPECTED_CANDIDATE_POLICY_ID = "10326761791682367"
EXPECTED_CANDIDATE_LOCK_SHA256 = (
    "40c661621ef848143e5f8419d3cfab4f819694cfb5ffc66da526aee6c41228a4"
)
EXPECTED_AUDIT_REPORT_SHA256 = (
    "61f6cd90520e5139ac41b74076f8952ddbba0c70a9d906ea4e96732332fa1b27"
)
EXPECTED_SELECTION_REPORT_SHA256 = (
    "135f965afe71d19f1032c887b902882001606276be34b4537961ab7079f40623"
)
EXPECTED_TRAINING_REPORT_SHA256 = (
    "34117b3882d94f9624a46dd76c23065729b3130b982616e69544c960dd50f6d9"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "cf855e6adb3e38949a798000c39abb4b9d29e548a055518e600b5defc203af6f"
)
EXPECTED_MODEL_STATE_SHA256 = (
    "3b7b38abb4d22915aa9bb7e7e8081724df08a79d1acc125e45c837c5506745d1"
)
EXPECTED_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_RUNNER_SHA256 = (
    "5cb86b29ab210c2500f17bcc69da9540e8e09948c30292b128be48cb47683686"
)

SCREEN_EVALUATION_SET = "learner-one-step-preference-v1-screen"
SCREEN_ROOT_START = 53_632
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-one-step-preference-v1-confirmation"
CONFIRMATION_ROOT_START = 53_760
CONFIRMATION_ROOT_COUNT = 32
REPLICATION_EVALUATION_SET = "learner-one-step-preference-v1-replication"
REPLICATION_ROOT_START = 53_888
REPLICATION_ROOT_COUNT = 64
MAXIMUM_SECONDS = 45 * 60


class PreferenceStrengthError(RuntimeError):
    pass


def screen_passes(report: Mapping[str, object]) -> bool:
    try:
        summary = report["summary"]
        overall = float(summary["paired_mean_score"])
        seat_zero = float(summary["by_seat"]["0"]["mean_score"])
        seat_one = float(summary["by_seat"]["1"]["mean_score"])
    except (KeyError, TypeError, ValueError) as error:
        raise PreferenceStrengthError("Rapid v15 screen summary is invalid") from error
    return overall >= 0.5625 and seat_zero >= 0.5 and seat_one >= 0.5


def validate_offline_evidence(
    *,
    run_manifest: Mapping[str, object],
    report: Mapping[str, object],
    candidate_lock: Mapping[str, object],
    audit_report: Mapping[str, object],
    checkpoint: Mapping[str, object],
    parent_bundle: Mapping[str, object],
    candidate_bundle: Mapping[str, object],
) -> dict[str, object]:
    evidence = report.get("evidence", {})
    isolation = run_manifest.get("isolation", {})
    if (
        run_manifest.get("manifest_sha256")
        != EXPECTED_OFFLINE_RUN_MANIFEST_SHA256
        or run_manifest.get("source_commit") != EXPECTED_OFFLINE_SOURCE_COMMIT
        or run_manifest.get("clean_worktree") is not True
        or isolation.get("strength_roots_read") is not False
        or isolation.get("selection_read") is not False
        or isolation.get("validation_read") is not False
        or isolation.get("test_v1_read") is not False
        or report.get("report_sha256") != EXPECTED_OFFLINE_REPORT_SHA256
        or report.get("verdict") != "GO"
        or report.get("run_manifest_sha256")
        != EXPECTED_OFFLINE_RUN_MANIFEST_SHA256
        or evidence.get("strength_roots_read") is not False
        or evidence.get("candidate_bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or evidence.get("candidate_lock_sha256")
        != EXPECTED_CANDIDATE_LOCK_SHA256
        or evidence.get("audit_report_sha256")
        != EXPECTED_AUDIT_REPORT_SHA256
        or evidence.get("selection_report_sha256")
        != EXPECTED_SELECTION_REPORT_SHA256
        or evidence.get("training_report_sha256")
        != EXPECTED_TRAINING_REPORT_SHA256
        or evidence.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or candidate_lock.get("lock_sha256")
        != EXPECTED_CANDIDATE_LOCK_SHA256
        or candidate_lock.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or candidate_lock.get("model_state_sha256")
        != EXPECTED_MODEL_STATE_SHA256
        or candidate_lock.get("value_state_sha256")
        != EXPECTED_VALUE_STATE_SHA256
        or candidate_lock.get("audit_status") != "unread"
        or candidate_lock.get("strength_status") != "unread"
        or audit_report.get("report_sha256") != EXPECTED_AUDIT_REPORT_SHA256
        or audit_report.get("candidate_lock_sha256")
        != EXPECTED_CANDIDATE_LOCK_SHA256
        or audit_report.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or audit_report.get("qualification_gates", {}).get("passed") is not True
        or audit_report.get("reproducibility")
        != {"audit_repetitions": 2, "identical": True}
        or checkpoint.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or checkpoint.get("model_state_sha256") != EXPECTED_MODEL_STATE_SHA256
        or checkpoint.get("value_state_sha256") != EXPECTED_VALUE_STATE_SHA256
        or checkpoint.get("selected_update") != 16
        or checkpoint.get("selected_alpha") != 0.5
        or parent_bundle.get("bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or candidate_bundle.get("bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate_bundle.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or candidate_bundle.get("training", {}).get("checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
        or candidate_bundle.get("search", {}).get("id") != "release-search-v1"
    ):
        raise PreferenceStrengthError("Rapid v15 offline evidence identity differs")
    return {
        "offline_run_manifest_sha256": EXPECTED_OFFLINE_RUN_MANIFEST_SHA256,
        "offline_report_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
        "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
        "audit_report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
    }
