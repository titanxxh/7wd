from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .rapid import RapidError, ScoreDelta, paired_score_delta


RUN_CONTRACT_ID = "rapid-v18-anchored-strength-v1"
REPORT_CONTRACT_ID = "rapid-v18-anchored-strength-report-v1"
EXPECTED_OFFLINE_SOURCE_COMMIT = "2325219469ee8d3073588de8f1a9dcb7952eead9"
EXPECTED_OFFLINE_REPORT_SHA256 = (
    "5ff5d3fdbed1aa2663ca5231f0c01e05101c43d683e340e650084cfc638d9b9a"
)
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "a0b86780b440c9d4b55dfbd847606d0ea2d2a03a7f7e29e7c3f381bf8d38d633"
)
EXPECTED_CANDIDATE_POLICY_ID = "11581120244260850132"
EXPECTED_CANDIDATE_LOCK_SHA256 = (
    "b5f0e2e1fbd853c458dc081d3c5d00217157997718a257fa474122d7f92a5100"
)
EXPECTED_AUDIT_REPORT_SHA256 = (
    "a63ccfba6cc4876817383102d282988bbd9de9bcf9582e50b51d349220c0f547"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "54752cdbd863b3e494638be55127c070ebbf0040fa5f878bd57a5219bbf7fe45"
)
EXPECTED_MODEL_STATE_SHA256 = (
    "1402fc7fc1907fd3c49e9d828ba2283afb6d3d50d1721280654f14de45fc7cb7"
)
EXPECTED_PARENT_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_PROTOTYPE_REPORT_SHA256 = (
    "f7c6fc4bf8599338539c056c08a7bd60a13c1ea0f79dcea2bdbae349c2d51e3f"
)
EXPECTED_AUDIT_PREFERENCE_SHA256 = (
    "91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c"
)
EXPECTED_RUNNER_SHA256 = (
    "e7c36344c43db8f1423f5bbe49abf541f3c69b55e1f174f6b72f8e6212d7ee8c"
)

SCREEN_EVALUATION_SET = "learner-anchored-structured-v1-screen"
SCREEN_ROOT_START = 54_400
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-anchored-structured-v1-confirmation"
CONFIRMATION_ROOT_START = 54_528
CONFIRMATION_ROOT_COUNT = 32
REPLICATION_EVALUATION_SET = "learner-anchored-structured-v1-replication"
REPLICATION_ROOT_START = 54_656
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
MAXIMUM_SECONDS = 45 * 60


class AnchoredStrengthError(RuntimeError):
    pass


@dataclass(frozen=True)
class AnchoredStrengthVerdict:
    verdict: str
    direct_gate: bool
    one_step_gate: bool
    one_step_delta: ScoreDelta


def _summary(report: Mapping[str, object]) -> tuple[float, float, float]:
    try:
        summary = report["summary"]
        return (
            float(summary["paired_mean_score"]),
            float(summary["by_seat"]["0"]["mean_score"]),
            float(summary["by_seat"]["1"]["mean_score"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise AnchoredStrengthError("Rapid v18 strength summary is invalid") from error


def screen_passes(report: Mapping[str, object]) -> bool:
    overall, seat_zero, seat_one = _summary(report)
    return overall >= 0.5625 and seat_zero >= 0.5 and seat_one >= 0.5


def qualification_verdict(
    *,
    direct: dict[str, object],
    parent_vs_one_step: dict[str, object],
    candidate_vs_one_step: dict[str, object],
) -> AnchoredStrengthVerdict:
    overall, seat_zero, seat_one = _summary(direct)
    direct_gate = (
        overall >= 0.515625 and seat_zero >= 0.46875 and seat_one >= 0.46875
    )
    try:
        delta = paired_score_delta(candidate_vs_one_step, parent_vs_one_step)
    except (KeyError, RapidError, TypeError, ValueError) as error:
        raise AnchoredStrengthError(
            "Rapid v18 OneStep reports cannot be paired"
        ) from error
    one_step_gate = delta.overall >= 0 and all(
        value >= -0.03125 for value in delta.by_seat
    )
    return AnchoredStrengthVerdict(
        verdict="GO" if direct_gate and one_step_gate else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        one_step_delta=delta,
    )


def validate_offline_evidence(
    *,
    report: Mapping[str, object],
    candidate_lock: Mapping[str, object],
    audit_report: Mapping[str, object],
    checkpoint: Mapping[str, object],
    parent_bundle: Mapping[str, object],
    candidate_bundle: Mapping[str, object],
) -> dict[str, object]:
    isolation = report.get("isolation", {})
    inputs = report.get("inputs", {})
    verification = report.get("verification", {})
    if not all(
        isinstance(value, Mapping)
        for value in (isolation, inputs, verification)
    ):
        raise AnchoredStrengthError("Rapid v18 offline evidence identity differs")
    parity = verification.get("parity", {})
    runner_checks = verification.get("runner_checks", {})
    root_domains = verification.get("root_domains", {})
    audit_gates = audit_report.get("gates", [])
    candidate_model = candidate_bundle.get("model", {})
    candidate_training = candidate_bundle.get("training", {})
    candidate_search = candidate_bundle.get("search", {})
    if (
        not isinstance(parity, Mapping)
        or not isinstance(runner_checks, Mapping)
        or not isinstance(root_domains, Mapping)
        or not isinstance(audit_gates, list)
        or not all(isinstance(gate, Mapping) for gate in audit_gates)
        or not all(
            isinstance(value, Mapping)
            for value in (candidate_model, candidate_training, candidate_search)
        )
    ):
        raise AnchoredStrengthError("Rapid v18 offline evidence identity differs")
    if (
        report.get("contract_id")
        != "rapid-v18-anchored-formal-offline-report-v1"
        or report.get("report_sha256") != EXPECTED_OFFLINE_REPORT_SHA256
        or report.get("source_commit") != EXPECTED_OFFLINE_SOURCE_COMMIT
        or report.get("clean_worktree") is not True
        or report.get("verdict") != "GO"
        or isolation.get("replay_refetched") is not False
        or isolation.get("new_logical_games_generated") is not False
        or isolation.get("strength_roots_read") is not False
        or isolation.get("selection_read") is not False
        or isolation.get("validation_read") is not False
        or isolation.get("test_read") is not False
        or inputs.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or inputs.get("prototype_report_sha256")
        != EXPECTED_PROTOTYPE_REPORT_SHA256
        or report.get("candidate_lock") != candidate_lock
        or report.get("audit") != audit_report
        or report.get("bundle") != candidate_bundle
        or candidate_lock.get("lock_sha256")
        != EXPECTED_CANDIDATE_LOCK_SHA256
        or candidate_lock.get("candidate_model_state_sha256")
        != EXPECTED_MODEL_STATE_SHA256
        or candidate_lock.get("prototype_report_sha256")
        != EXPECTED_PROTOTYPE_REPORT_SHA256
        or candidate_lock.get("source_commit") != EXPECTED_OFFLINE_SOURCE_COMMIT
        or candidate_lock.get("selected_update") != 64
        or audit_report.get("report_sha256") != EXPECTED_AUDIT_REPORT_SHA256
        or audit_report.get("preference_manifest_sha256")
        != EXPECTED_AUDIT_PREFERENCE_SHA256
        or audit_report.get("reproducible") is not True
        or audit_report.get("samples") != {"bga": 2048, "preference": 2048}
        or len(audit_gates) != 2
        or any(gate.get("passed") is not True for gate in audit_gates)
        or checkpoint.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or checkpoint.get("candidate_lock_sha256")
        != EXPECTED_CANDIDATE_LOCK_SHA256
        or checkpoint.get("audit_report_sha256")
        != EXPECTED_AUDIT_REPORT_SHA256
        or checkpoint.get("model_state_sha256") != EXPECTED_MODEL_STATE_SHA256
        or checkpoint.get("parent_state_sha256") != EXPECTED_PARENT_STATE_SHA256
        or parent_bundle.get("bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or candidate_bundle.get("bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate_bundle.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or candidate_model.get("architecture") != "anchored-structured-residual-v1"
        or candidate_training.get("checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
        or candidate_training.get("run_seed") != 20260805
        or candidate_search.get("id") != "release-search-v1"
        or parity.get("states") != 8192
        or parity.get("logits_bit_exact") is not True
        or parity.get("value_bit_exact") is not True
        or parity.get("argmax_exact") is not True
        or parity.get("illegal_mask_exact") is not True
        or parity.get("maximum_absolute_error") != 0.0
        or set(runner_checks)
        != {"bundle-contract", "bundle-search-contract", "bundle-route-parity"}
        or any(check.get("ok") is not True for check in runner_checks.values())
        or root_domains.get("ok") is not True
        or root_domains.get("domains")
        != {
            evaluation_set: {
                "root_start": root_start,
                "root_count": root_count,
                "zero_count_rejected": True,
            }
            for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
        }
    ):
        raise AnchoredStrengthError("Rapid v18 offline evidence identity differs")
    return {
        "offline_source_commit": EXPECTED_OFFLINE_SOURCE_COMMIT,
        "offline_report_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
        "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
        "audit_report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
        "candidate_policy_id": EXPECTED_CANDIDATE_POLICY_ID,
        "candidate_model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
    }
