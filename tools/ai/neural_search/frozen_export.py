from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


RUN_CONTRACT_ID = "rapid-v19-bit-exact-frozen-export-v1"
REPORT_CONTRACT_ID = "rapid-v19-bit-exact-frozen-export-report-v1"
EXPORT_LOCK_CONTRACT_ID = "rapid-v19-bit-exact-frozen-export-lock-v1"
SCREEN_EVALUATION_SET = "learner-anchored-frozen-v1-screen"
SCREEN_ROOT_START = 54_784
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-anchored-frozen-v1-confirmation"
CONFIRMATION_ROOT_START = 54_912
CONFIRMATION_ROOT_COUNT = 32
REPLICATION_EVALUATION_SET = "learner-anchored-frozen-v1-replication"
REPLICATION_ROOT_START = 55_040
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
BENCHMARK_SAMPLES = 256
BENCHMARK_WARMUP = 8
BENCHMARK_P95_LIMIT_NS = 4_000_000
BENCHMARK_MINIMUM_SPEEDUP = 4.0
MAXIMUM_SECONDS = 120
MAXIMUM_PEAK_RSS_KB = 8 * 1024 * 1024


class FrozenExportError(RuntimeError):
    pass


def latency_metrics(samples_ns: Sequence[int]) -> dict[str, float | int]:
    if (
        len(samples_ns) != BENCHMARK_SAMPLES
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in samples_ns
        )
    ):
        raise FrozenExportError("frozen export benchmark samples are invalid")
    ordered = sorted(samples_ns)
    return {
        "samples": len(ordered),
        "mean_ns": math.fsum(ordered) / len(ordered),
        "p50_ns": statistics.median(ordered),
        "p95_ns": ordered[int(0.95 * (len(ordered) - 1))],
        "max_ns": ordered[-1],
    }


def benchmark_passes(report: dict[str, object]) -> bool:
    try:
        original_p95 = float(report["original"]["p95_ns"])
        frozen_p95 = float(report["frozen"]["p95_ns"])
        speedup = float(report["p95_speedup"])
    except (KeyError, TypeError, ValueError) as error:
        raise FrozenExportError("frozen export benchmark report is invalid") from error
    return (
        original_p95 > frozen_p95
        and frozen_p95 <= BENCHMARK_P95_LIMIT_NS
        and speedup >= BENCHMARK_MINIMUM_SPEEDUP
    )


def resource_passes(snapshot: dict[str, object]) -> bool:
    peak_rss_kb = snapshot.get("process_peak_rss_kb")
    if (
        not isinstance(peak_rss_kb, int)
        or isinstance(peak_rss_kb, bool)
        or peak_rss_kb < 0
    ):
        raise FrozenExportError("frozen export runtime snapshot is invalid")
    return peak_rss_kb < MAXIMUM_PEAK_RSS_KB
