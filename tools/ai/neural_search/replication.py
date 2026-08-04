from __future__ import annotations

import math
from dataclasses import dataclass

from .rapid import RapidError, ScoreDelta, paired_score_delta


REPLICATION_CONTRACT_ID = "rapid-v4-demo-heavy-replication-v1"
REPLICATION_REPORT_CONTRACT_ID = "rapid-v4-demo-heavy-replication-report-v1"
REPLICATION_EVALUATION_SET = "learner-replication-v1"
REPLICATION_ROOT_START = 50_800
REPLICATION_ROOT_COUNT = 64
MAXIMUM_SECONDS = 65 * 60

EXPECTED_V3_REPORT_SHA256 = (
    "0d23797127c05c301476a84ab686cceb69fdb5a5a22c0a402ef51a4ae607577a"
)
EXPECTED_V3_RUN_MANIFEST_SHA256 = (
    "23118f9adaf4cdd9cccef6bd6a9274c1889f927b188f402eed2800cbb8eeb8e9"
)
EXPECTED_V3_SCREEN_SHA256 = (
    "1b37bc70b18b6842685ffb4961116562250d46562a9ded941ed600bb78e75422"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "3ad732c8cf99d34b718767719be15c86987c67f9e97e364a6fe8b694d88098e6"
)
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_V3_DIRECT_REPORT_SHA256 = (
    "48c6a775026ac8a780b3f667849e0e44d9b56e30077a61440a4f8acce7f759b2"
)
EXPECTED_V3_G0_ONE_STEP_REPORT_SHA256 = (
    "6aa1ade4b973734fe8b61d64bcdddecf6f3fee269159e551a7d2cb834047243d"
)
EXPECTED_V3_CANDIDATE_ONE_STEP_REPORT_SHA256 = (
    "bf13e99418f0685f47e6995feae20ae1a1ecb4ea90e2af865eea7221a9b0f648"
)


class ReplicationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReplicationVerdict:
    verdict: str
    direct_gate: bool
    one_step_gate: bool
    one_step_delta: ScoreDelta
    reason: str


def _summary(report: dict[str, object]) -> tuple[float, float, float]:
    try:
        summary = report["summary"]
        overall = float(summary["paired_mean_score"])
        seat_zero = float(summary["by_seat"]["0"]["mean_score"])
        seat_one = float(summary["by_seat"]["1"]["mean_score"])
    except (KeyError, TypeError, ValueError) as error:
        raise ReplicationError("replication report summary is invalid") from error
    if not all(
        math.isfinite(value) and 0 <= value <= 1
        for value in (overall, seat_zero, seat_one)
    ):
        raise ReplicationError("replication report score is invalid")
    return overall, seat_zero, seat_one


def replication_verdict(
    *,
    direct: dict[str, object],
    g0_vs_one_step: dict[str, object],
    candidate_vs_one_step: dict[str, object],
) -> ReplicationVerdict:
    overall, seat_zero, seat_one = _summary(direct)
    direct_gate = overall >= 0.55 and seat_zero > 0.50 and seat_one > 0.50
    try:
        delta = paired_score_delta(candidate_vs_one_step, g0_vs_one_step)
    except (KeyError, RapidError, TypeError, ValueError) as error:
        raise ReplicationError("replication OneStep reports cannot be paired") from error
    one_step_gate = delta.overall >= 0 and all(
        value >= -0.03125 for value in delta.by_seat
    )
    passed = direct_gate and one_step_gate
    return ReplicationVerdict(
        verdict="GO" if passed else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        one_step_delta=delta,
        reason=(
            "demo-heavy independently replicated direct and OneStep gates"
            if passed
            else "valid demo-heavy replication failed at least one strength gate"
        ),
    )
