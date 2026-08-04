from __future__ import annotations

import math
from dataclasses import dataclass

from .rapid import RapidError, ScoreDelta, paired_score_delta


REPLICATION_CONTRACT_ID = "rapid-v7-multigeneration-replication-v1"
REPLICATION_REPORT_CONTRACT_ID = "rapid-v7-multigeneration-replication-report-v1"
REPLICATION_EVALUATION_SET = "learner-multigeneration-replication-v1"
REPLICATION_ROOT_START = 51_712
REPLICATION_ROOT_COUNT = 64
MAXIMUM_SECONDS = 65 * 60

EXPECTED_V6_REPORT_SHA256 = (
    "85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f"
)
EXPECTED_V6_RUN_MANIFEST_SHA256 = (
    "4574d6e9a8f7bbebcbb0aae20c74926f4c8837fcdcb807650a4052657c6f8378"
)
EXPECTED_V6_ARMED_SHA256 = (
    "30268d0df9eb6ac99644f766d395eb415887a417997ad6124d9ad58e05e42f2d"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_V6_DIRECT_REPORT_SHA256 = (
    "54ecae775f49e2f981f2aa6e3001c935f6519e20142031a791739900833dbe6c"
)
EXPECTED_V6_G0_ONE_STEP_REPORT_SHA256 = (
    "899a554cee85c5379d7e0489dddd0e514edf1ce84c2e1ed7c1ef716b096a8abb"
)
EXPECTED_V6_CANDIDATE_ONE_STEP_REPORT_SHA256 = (
    "f9cf18999b01ee4ca8d32de3e0eb5f1fd547f30704f7f6bc87e504ef4ef2e14a"
)


class MultigenerationReplicationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MultigenerationReplicationVerdict:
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
        raise MultigenerationReplicationError(
            "multigeneration replication report summary is invalid"
        ) from error
    if not all(
        math.isfinite(value) and 0 <= value <= 1
        for value in (overall, seat_zero, seat_one)
    ):
        raise MultigenerationReplicationError(
            "multigeneration replication report score is invalid"
        )
    return overall, seat_zero, seat_one


def replication_verdict(
    *,
    direct: dict[str, object],
    g0_vs_one_step: dict[str, object],
    candidate_vs_one_step: dict[str, object],
) -> MultigenerationReplicationVerdict:
    overall, seat_zero, seat_one = _summary(direct)
    direct_gate = overall >= 0.55 and seat_zero > 0.50 and seat_one > 0.50
    try:
        delta = paired_score_delta(candidate_vs_one_step, g0_vs_one_step)
    except (KeyError, RapidError, TypeError, ValueError) as error:
        raise MultigenerationReplicationError(
            "multigeneration replication OneStep reports cannot be paired"
        ) from error
    one_step_gate = delta.overall >= 0 and all(
        value >= -0.03125 for value in delta.by_seat
    )
    passed = direct_gate and one_step_gate
    return MultigenerationReplicationVerdict(
        verdict="GO" if passed else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        one_step_delta=delta,
        reason=(
            "multigeneration candidate independently replicated both strength gates"
            if passed
            else "valid multigeneration replication failed at least one strength gate"
        ),
    )
