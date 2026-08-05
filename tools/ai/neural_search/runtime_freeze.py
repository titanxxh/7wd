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
